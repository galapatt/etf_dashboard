"""Offline, deterministic matched replays. Run with python -m validation.compare."""
import argparse
from collections import Counter, defaultdict
from itertools import combinations, combinations_with_replacement
from math import fsum, isclose
from pathlib import Path

import numpy as np
import pandas as pd

from data.analytics import (compute_etf_score, _quality_summary, compute_quality_metrics,
                            prepare_scoring_holdings)
from data.etf_flows import flow_metrics
from data.measurements import return_metrics, horizon_sessions, last_session
from data.scoring import ScoreConfig, classification, composite, V2
from data.snapshots import save_snapshot
from validation.records import examples, real_inputs, stress


MODELS = {"original_v1":"Original v1", "v1":"Measured v1", "v2":"v2", "v3":"v3"}
ATTRIBUTES = ["Age years","AUM USD","Holdings","Top ten","Fundamental coverage","Expense ratio","Daily USD"]
GROUPS = ["Sample","Report Date"]
KEY = [*GROUPS, "ETF"]
BASE = ScoreConfig(version="v2")
LABELS = ["Constructive","Mixed / Positive","Neutral / Watch","Caution","Unavailable"]


def correlation(x,y):
    pair = pd.concat([x,y],axis=1).astype(float).dropna()
    a,b = pair.iloc[:,0],pair.iloc[:,1]
    if len(a)<2 or min(a.max()-a.min(),b.max()-b.min()) < 1e-12:
        return {"Matched":len(a),"Pearson":None,"Spearman":None}
    return {"Matched":len(a),"Pearson":a.corr(b),"Spearman":a.rank().corr(b.rank())}


def fraction(mask):
    return mask.mean() if len(mask) else None


def summary(values):
    x = values.dropna().astype(float)
    return {"N":len(x),"Mean":x.mean(),"Median":x.median(),"SD":x.std(),"Min":x.min(),
            **{f"P{i}":x.quantile(i/100) for i in [10,25,75,90]}, "Max":x.max(),
            "At zero":fraction(x.eq(0)),"At ten":fraction(x.eq(10)),"Distinct":x.round(10).nunique()}


def change(x,y):
    a,b = pd.concat([x,y],axis=1).dropna().astype(float).to_numpy().T
    delta = np.abs(a-b)
    ranks = (pd.Series(a).rank()-pd.Series(b).rank()).abs()
    return {"Matched":len(a),"Mean abs":delta.mean() if len(a) else None,"Max abs":max(delta,default=None),
            "Spearman":correlation(x,y)["Spearman"], "Class changes":sum(classification(i)!=classification(j) for i,j in zip(a,b)),
            "SD change":pd.Series(b).std()-pd.Series(a).std(), "Ranks moved":int(ranks.ne(0).sum()),
            "Max move":ranks.max()}


def rebuild(model, replacements):
    frame = model["components"].set_index("Component")
    raw = frame["Observed score"].to_dict()
    rel = frame["Reliability"].to_dict()
    for name, (value, reliability) in replacements.items():
        raw[name],rel[name] = value,reliability
    return composite(raw,rel,config=BASE)


def isolate(record, result, tables, keys):
    v2,v3 = (result["versions"][key] for key in ("v2","v3"))
    h,meta = prepare_scoring_holdings(record["holdings_df"])

    def quality(oriented, scale, fixed, trace=None):
        return _quality_summary(compute_quality_metrics(h,record["factor_df"],record.get("financial_growth_loader"),
                                meta,oriented=oriented,multiplier=scale,fixed=fixed,trace=trace))

    v3data = result["v3"]
    frame = v3["components"].set_index("Component")
    trace12 = []
    raw12,rel12 = quality(True,12,True,trace12)
    for scale,trace in [(12,trace12),(5,v3data["factors"])]:
        for point in trace:
            tables["Signals"].append({**keys,"Scale":scale,**point})
    # A changes only the legacy sign, leaving the exact old input eligibility in place.
    old = result["metrics"].iloc[:8].to_dict("records")
    flipped = [dict(row) for row in old]
    for row in flipped:
        if row["Metric"] in ("Leverage (D/E)","3Y Share Change") and row["Adjusted score"] is not None:
            row["Observed score"] = 10-row["Observed score"]
    fixed = [{**row,"Effective allocation":row["Base allocation"]} for row in old]
    for label, pair in [("A  Correct signs",_quality_summary(flipped)),("B  Fix metric weights",_quality_summary(fixed)),
                        ("C  Scale to 5",quality(False,5,False))]:
        model = rebuild(v2,{"Holdings Quality":pair})
        run(tables,keys,"Isolation",label,model)
    for label, name in [("D  Market trades","Insider Flow"),("E  One-year trend","Return Trend"),
                        ("F  Same-path risk","Risk-Adj. Return"),("G  Partial liquidity","Liquidity")]:
        row = frame.loc[name]
        model = rebuild(v2,{name:(row["Observed score"],row["Reliability"])})
        run(tables,keys,"Isolation",label,model)
    run(tables,keys,"Isolation","H  All v3 changes",v3)
    for label, pair in [("Scale 12",(raw12,rel12)), ("Scale 5",(frame.at["Holdings Quality","Observed score"],rel12))]:
        run(tables,keys,"Factors",label,rebuild(v3,{"Holdings Quality":pair}),pair[0])
    history = result["history"]
    cagr = v3data["selected_cagr"]
    for label, value, rel in [("One year",frame.at["Return Trend","Observed score"],frame.at["Return Trend","Reliability"]),
                              ("Selected cumulative",history["trend_score"],history["reliability"]),
                              ("Complete CAGR",np.clip(5+12.5*cagr,0,10) if cagr is not None else None,1.)]:
        run(tables,keys,"Trend",label,rebuild(v3,{"Return Trend":(value,rel)}),value)
    if record.get("adjusted_close") is not None:
        end = last_session(record["as_of"])
        prices = record["adjusted_close"].reindex(horizon_sessions("1Y",end))
        zero = return_metrics(prices.pct_change(fill_method=None).iloc[1:],end, period="1Y",candidate=BASE)
        pair = (zero["risk_score"],zero["reliability"])
        run(tables,keys,"Rates","One year at zero",rebuild(v3,{"Risk-Adj. Return":pair}),pair[0])
        run(tables,keys,"Rates","One year as supplied",v3,frame.at["Risk-Adj. Return","Observed score"])


def run(tables,keys,group,label,model,value=None,**details):
    tables["Trials"].append({**keys,"Test":group,"Variant":label,"Input score":value,
                             "Composite":model["composite"],"Coverage":model["effective_coverage"],**details})


def flow_trials(tables,keys,record,model,flows,group):
    base = flow_metrics(flows,record["as_of"])
    for label, key, options in [("40 35 25","score",{}),("30 50 20","score",{"weights":(.3,.5,.2)}),
                                ("Levels only","levels_score",{}),("Disjoint","disjoint_score",{}),
                                ("Nested","nested_score",{}),("Half scales","score",{"scales":(1,2,1)}),
                                ("Double scales","score",{"scales":(4,8,4)})]:
        value = flow_metrics(flows,record["as_of"],**options)[key] if options else base[key]
        params = options.get("scales",(2,4,2))
        legs = [base["r1_pct"],base["r3_pct"],base["accel_pp"]]
        if value is not None:
            if key=="disjoint_score":
                legs[1] = 3*base["prior_pct"]
            elif key=="levels_score":
                legs.pop()
            elif key=="nested_score":
                one,three = flows["windows"][1], flows["windows"][3]
                legs[-1] = legs[0]-50*(three["flow"]-one["flow"])/three["aum"]
        clipped = np.mean([abs(x)>=5*s for x,s in zip(legs,params)]) if value is not None else None
        changed = rebuild(model,{"Net Flows":(value,1.)})
        run(tables,keys,group,label,changed,value,**{"Clipped legs":clipped, "1M pct":base["r1_pct"],
            "3M pct":base["r3_pct"],"Prior pct":base["prior_pct"],"Acceleration pp":base["accel_pp"],
            "Beginning USD":flows["windows"][1].get("aum") if flows else None})


def one_fund(tables,record,meta):
    res = compute_etf_score(**record)
    keys = {"Sample":meta["Sample"],"ETF":record["etf"],"Report Date":res["report_date"]}
    models = res["versions"]
    candidate = res["v3"]
    history,liq = candidate["history"],candidate["liquidity"]
    alt = meta.pop("alternate",None)
    counts = Counter()
    for info in candidate["insiders"].values():
        counts.update(info["counts"])
    flags = sorted({info["reason"] for info in candidate["insiders"].values() if info["reason"]})
    stats = {**keys,**meta,"Top ten":res["coverage"]["top_ten_weight"],
             "Fundamental coverage":candidate["quality"]["metric_weighted_coverage"],
             "Expense ratio":res["fees"]["total"], "Daily USD":liq["volume_median"],
             "Held weight":candidate["quality"]["constituent_weight"],
             "Available metrics":candidate["quality"]["available_metric_weight"],
             "Start":history["start"],"Through":history["through"],"Sessions":history["observations"],
             "Return":history["total_return"],"Selected return":res["history"]["total_return"],
             "CAGR":candidate["selected_cagr"], "Drawdown":history["drawdown"],
             "Peak":history["peak"],"Trough":history["trough"],"Sharpe":history["sharpe"],
             "Rate days":history["rate_observations"],"Fallback days":history["rate_fallbacks"],
             "Price basis":history["basis"], "Volume percentile":liq["volume_percentile"],
             "Reference N":liq["volume_reference_n"], "Unverified trades":counts["unverified"],
             "Market trades":counts["purchases"]+counts["sales"],"Awards":counts["awards"],
             "Other compensation":counts["compensation"],"Insider checks":", ".join(flags),
             "History checks":", ".join(history["flags"]), "Flow checks":", ".join(res["flow"]["flags"]),
             "Liquidity checks":", ".join(liq["flags"])}
    tables["Evidence"].append(stats)
    for metric in candidate["metrics"].iloc[:8].to_dict("records"):
        tables["Fundamentals"].append({**keys,**{k:metric[k] for k in ("Metric","Observed score","Base allocation",
                                                  "Portfolio coverage","Adjusted score","Status")}})
    fund = {**keys, **{f"{name} Score":models[k]["composite"] for k,name in MODELS.items()},
            "v3 Observed Composite":models["v3"]["observed_composite"],
            "v3 Effective Coverage":models["v3"]["effective_coverage"]}
    by_model = {k:model["components"].set_index("Component").to_dict("index") for k,model in models.items()}
    drivers = {}
    for name in V2:
        row = {**keys,"Component":name}
        for code, label in MODELS.items():
            values = by_model[code].get(name,{})
            for field in ("Coefficient","Reliability","Observed score","Score","Contribution","Notes"):
                suffix = "Adjusted or fallback" if field=="Score" else field
                row[f"{label} {suffix}"] = values.get(field,0. if field in ("Coefficient","Reliability","Contribution") else None)
        for label in ("Original v1","Measured v1","v2"):
            row[f"Delta vs {label}"] = row["v3 Contribution"]-row[f"{label} Contribution"]
        drivers[name] = row
        tables["Components"].append(row)

    for label,field in [("Measured v1","Primary Reason for Score Change"),("v2","Largest driver vs v2")]:
        delta = fund["v3 Score"]-fund[f"{label} Score"]
        fund[f"v3 minus {label}"] = delta
        changes = {k:d[f"Delta vs {label}"] for k,d in drivers.items()}
        assert isclose(fsum(changes.values()),delta,abs_tol=1e-12)
        driver = max(changes,key=lambda k:abs(changes[k]))
        reason = {"Holdings Quality":"factor orientation, scale and metric coverage",
                  "Return Trend":"12-month return and session coverage", "Risk-Adj. Return":"matched 12-month path and rates",
                  "Insider Flow":"eligible trades and window weights", "Liquidity":"independent reference",
                  "Net Flows":"verified flow levels and acceleration", "Expense Ratio":"fixed coefficient",
                  "ETF Activity":"removed from score"}[driver]
        fund[field] = f"{driver} {changes[driver]:+.4f} ({reason})" if abs(changes[driver])>1e-12 else "Unchanged"
    for code, label in MODELS.items():
        fund[f"{label} coverage"] = models[code]["effective_coverage"]
        fund[f"{label} class"] = classification(models[code]["composite"])
    tables["Comparison"].append(fund)
    isolate(record,res,tables,keys)
    flow_trials(tables,keys,record,models["v3"],record["flows"],"Flows")
    if alt is not None:
        flow_trials(tables,keys,record,models["v3"],alt,"Holiday test")
    return res


def comparisons(frame,threshold=BASE.review_threshold):
    for label in MODELS.values():
        frame[f"{label} Rank"] = frame.groupby(GROUPS)[f"{label} Score"].rank(ascending=False)
    for base,field in [("Measured v1","Rank Change"),("v2","Rank change vs v2")]:
        cols=[base+" Score","v3 Score"]
        paired=frame.dropna(subset=cols).groupby(GROUPS)[cols].rank(ascending=False)
        frame[field]=paired[cols[0]]-paired[cols[1]]
    frame["Previous Classification"] = frame["Measured v1 class"]
    frame["Revised Classification"] = frame["v3 class"]
    frame["Review"] = frame["v3 Effective Coverage"] < threshold
    keep = ["Sample","ETF","Report Date",*[f"{label} Score" for label in MODELS.values()],
            "v3 Observed Composite","v3 Effective Coverage","v3 minus Measured v1","v3 minus v2",
            "Measured v1 Rank","v2 Rank","v3 Rank","Rank Change","Previous Classification",
            "Revised Classification","Primary Reason for Score Change","Rank change vs v2","Largest driver vs v2",
            "Original v1 Rank","Original v1 class","v2 class","Original v1 coverage","Measured v1 coverage","v2 coverage","Review"]
    return frame[keep]


def distributions(out, keys, funds, components, evidence, threshold=BASE.review_threshold):
    for code, label in MODELS.items():
        scores = funds[f"{label} Score"]
        observed = components.loc[components[f"{label} Coefficient"].gt(0)]
        raw = observed[f"{label} Observed score"].dropna()
        coverage = funds[f"{label} coverage" if code!="v3" else "v3 Effective Coverage"]
        ratings = scores.map(lambda x:classification(x) if pd.notna(x) else "Unavailable")
        out["Statistics"].append({**keys,"Model":label,**summary(scores),"Observed cells":len(raw),
                  "Components at zero":fraction(raw.eq(0)),"Components at ten":fraction(raw.eq(10)),
                  "Clipped":fraction(raw.isin([0,10])),"Mean coverage":coverage.mean(),
                  f"Below {threshold:.0%}":fraction(coverage.lt(threshold)),
                  "Unavailable share":fraction(scores.isna()),**{l:int(ratings.eq(l).sum()) for l in LABELS}})
        for attr in ATTRIBUTES:
            out["Associations"].append({**keys,"Model":label,"Attribute":attr,**correlation(scores,evidence[attr])})
        matrix = observed.pivot(index="ETF",columns="Component",values=f"{label} Observed score")
        for x,y in combinations_with_replacement(matrix,2):
            out["Component pairs"].append({**keys,"Model":label,"First":x,"Second":y,**correlation(matrix[x],matrix[y])})
    for x,y in combinations(MODELS.values(),2):
        a,b = funds[f"{x} Score"],funds[f"{y} Score"]
        valid = a.notna() & b.notna()
        a,b = a[valid],b[valid]
        delta = b-a
        move = a.rank(ascending=False)-b.rank(ascending=False)
        def extreme(series,positive):
            valid = series[series.gt(0) if positive else series.lt(0)]
            if valid.empty:
                return {}
            amount = valid.max() if positive else valid.min()
            return {"fund":", ".join(valid[valid.eq(amount)].index), "value":amount}
        row = {**keys,"From":x,"To":y,**correlation(a,b),**change(a,b)}
        for title,values,up in [("Gain",delta,True),("Loss",delta,False),("Climb",move,True),("Fall",move,False)]:
            info = extreme(values,up)
            row[title] = info.get("fund")
            row[title+" size"] = info.get("value")
        out["Model pairs"].append(row)


def sensitivity(out,keys,funds,trials):
    for test, group in trials.groupby("Test",sort=False):
        base = "v2" if test=="Isolation" else "v3"
        for label, subset in group.groupby("Variant",sort=False):
            sub = subset.set_index("ETF")
            eligible = sub if test=="Isolation" else sub.dropna(subset=["Input score"])
            x = funds.loc[eligible.index,f"{base} Score"]
            eligible = eligible.loc[x.notna() & eligible["Composite"].notna()]
            x = x.loc[eligible.index]
            y = eligible["Composite"]
            raw = eligible["Input score"].dropna()
            cover = funds.loc[eligible.index,"v2 coverage" if base=="v2" else "v3 Effective Coverage"]
            out["Sensitivity"].append({**keys,"Test":test,"Variant":label,"Baseline":base,**change(x,y),
                "Coverage change":(eligible["Coverage"]-cover).mean(),"Unavailable share":1-len(eligible)/len(sub),
                "Input mean":raw.mean(),"Input SD":raw.std(),"At zero":fraction(raw.eq(0)),"At ten":fraction(raw.eq(10)),
                "Clipped legs":eligible["Clipped legs"].mean(), "Composite SD":y.std(),
                "Size rho":correlation(eligible["Beginning USD"],(raw-5).abs())["Spearman"]})
    for test in ["Holiday test","Flows","Trend"]:
        g = trials[trials.Test.eq(test)].dropna(subset=["Input score"])
        if g.empty:
            continue
        matrix = g.pivot(index="ETF",columns="Variant",values="Composite")
        values = g.pivot(index="ETF",columns="Variant",values="Input score")
        main = "One year" if test=="Trend" else "40 35 25"
        for variant in matrix:
            sample = matrix[[main,variant]].dropna().index
            vals = values.loc[sample,variant]
            out["Matched trials"].append({**keys,"Test":test,"Variant":variant,"Baseline":main,
                **change(matrix.loc[sample,main],matrix.loc[sample,variant]),"Input SD":vals.std(),
                "At zero":fraction(vals.eq(0)),"At ten":fraction(vals.eq(10)),
                "Clipped legs":g[g.Variant.eq(variant)&g.ETF.isin(sample)]["Clipped legs"].mean()})


def analyze(day="2026-12-19",persist=None):
    rows = defaultdict(list)
    real = list(real_inputs(day))
    names = [record["etf"] for record,_ in real]
    for source in (real,examples(),stress()):
        for record,meta in source:
            result = one_fund(rows,record,meta)
            if persist and meta["Sample"]=="Real":
                save_snapshot(persist,record["etf"],result,universe=names)
    tables = {k:pd.DataFrame(v) for k,v in rows.items()}
    tables["Comparison"] = comparisons(tables["Comparison"])
    assert not tables["Comparison"].duplicated(KEY).any()
    out = defaultdict(list)
    for (sample,date), group in tables["Comparison"].groupby(GROUPS,sort=False):
        keys = {"Sample":sample,"Report Date":date}
        def extract(name):
            frame = tables[name]
            return frame.loc[frame.Sample.eq(sample)&frame["Report Date"].eq(date)]
        funds = group.set_index("ETF")
        distributions(out,keys,funds,extract("Components"),extract("Evidence").set_index("ETF"))
        sensitivity(out,keys,funds,extract("Trials"))
        for scale, frame in extract("Signals").groupby("Scale"):
            for factor,subset in [("All",frame), *frame.groupby("factor")]:
                out["Saturation"].append({**keys,"Factor":factor,"Scale":scale,**summary(subset["score"])})
    tables.update({k:pd.DataFrame(v) for k,v in out.items()})
    return tables


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--day",default="2026-12-19")
    parser.add_argument("--persist",help="Optional first-seen directory for same-day captures only")
    args = parser.parse_args()
    tables = analyze(args.day,args.persist)
    from validation.workbook import publish
    destination = Path("outputs") / f"etf-v3-{args.day}"
    destination.mkdir(exist_ok=True,parents=True)
    for key, filename in [("Comparison","ETF_SCORE_COMPARISON.csv"),("Components","ETF_COMPONENT_COMPARISON.csv")]:
        tables[key].to_csv(destination / filename,index=False,encoding="utf-8-sig")
    publish(tables,destination / "ETF_SCORE_VALIDATION.xlsx")


if __name__ == "__main__":
    main()
