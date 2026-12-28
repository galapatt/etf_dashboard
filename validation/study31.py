"""Offline v3.1 validation. Each observation is scored once per evidence set."""
from collections import defaultdict
from dataclasses import replace
import gzip
import json
from math import fsum
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from data.analytics import compute_etf_score, prepare_scoring_holdings, compute_quality_metrics
from data.etf_flows import flow_metrics
from data.market31 import timestamp,history31,liquidity31
from data.prospective import clean,encoded,hash_bytes,evaluate
from data.scoring import ScoreConfig,V2,V3,classification
from validation.records31 import DAY,CAPTURE,ROOT,new_data,frozen,population,load,daily

NAMES={"original_v1":"Original v1","v1":"Measured v1","v2":"v2","v3":"v3","v3.1":"v3.1"}
CFG=ScoreConfig(version="v3.1")
OUT=Path("outputs/etf-v31")
CACHE=ROOT/"__pycache__"/"study31.json.gz"
Q,T,I,A,E,R,F,L=V2


def rows(model):
    return model["components"].set_index("Component").to_dict("index")


def flows(tables,key,record,meta,detail,raw,other):
    proof=detail["flow"]["evidence"]
    for m,w in proof["windows"].items():
        status=w["reason"] or "verified"
        tables["Flows"].append({**key,"Months":m,"Status":status,**{k:v for k,v in w.items()
                          if k not in ("daily_errors","off_calendar","reason","method","currency","verified")},
                          "Flat dates":", ".join(w["off_calendar"])})
        if m!=1 or not raw:
            continue
        frame,refreshed=daily(raw),daily(other)
        assets,usd,impact=frame["Ending AUM"],frame["Net Flows"],frame["Price Impact"]
        actions=other.get("actions",{}) if key["Run"]=="A" else raw.get("actions",{})
        for d,err in w["daily_errors"].items():
            dt=pd.Timestamp(d)
            selected=frame.loc[d]
            revised=refreshed.loc[d] if dt in refreshed.index else None
            tables["Breaks"].append({**key,"Date":d,"Residual USD":err,"Residual bp":10000*err/assets.shift().loc[d],
                    "Flow USD":usd.loc[d],"Impact USD":impact.loc[d],"Opening USD":assets.shift().loc[d],
                    "Closing USD":assets.loc[d],"Prior impact residual":assets.diff().loc[d]-usd.loc[d]-impact.shift().loc[d],
                    "Next impact residual":assets.diff().loc[d]-usd.loc[d]-impact.shift(-1).loc[d],
                    "Prior flow residual":assets.diff().loc[d]-usd.shift().loc[d]-impact.loc[d],
                    "Next flow residual":assets.diff().loc[d]-usd.shift(-1).loc[d]-impact.loc[d],
                    "Same day action":str(actions.get(d) or "None reported"),
                    "Action dates in B":", ".join(actions) or "None reported",
                    "Other capture identical":revised is not None and selected.equals(revised)})
    for scenario,source in [("A strict",record.get("flows")),("B holiday OR",meta.get("alternate")),
                            ("C quarantine",proof)]:
        if source is None:
            continue
        for label,field,options in [("40/35/25","score",{}),("30/50/20","score",{"weights":(.3,.5,.2)}),
                                     ("Levels","levels_score",{}),("Disjoint","disjoint_score",{}),
                                     ("Nested","nested_score",{}),("Half","score",{"scales":(1,2,1)}),
                                     ("Double","score",{"scales":(4,8,4)})]:
            val=flow_metrics(source,record["as_of"],**options)
            x=val[field]
            legs=None
            marginal=[None]*3
            if x is not None:
                a,b,c=options.get("weights",(.4,.35,.25))
                s,u,v=options.get("scales",(2,4,2))
                first,third,prior,acc=[val[n] for n in ("r1_pct","r3_pct","prior_pct","accel_pp")]
                one,three=source["windows"][1],source["windows"][3]
                if label=="Nested":
                    acc=first-50*(three["flow"]-one["flow"])/three["aum"]
                levels=[first/s,(3*prior if label=="Disjoint" else third)/u]
                if label!="Levels":
                    levels.append(acc/v)
                legs=float(np.mean(np.abs(levels)>=5))
                if label=="40/35/25" and val["method"]=="monthly mean":
                    # Right derivative of a one pp shock, prior period denominators held fixed.
                    denom=[one["aum"],*[w["aum"] for w in reversed(source["prior_months"])]]
                    def slope(y,z):
                        return z if -5<y<5 or (y==-5 and z>0) or (y==5 and z<0) else 0.
                    marginal=[a*slope(first/s,int(j==0)/s)+b*slope(third/u,d/three["aum"]/u)
                              +c*slope(acc/v,(1 if j==0 else -.5)/v) for j,d in enumerate(denom)]
            tables["Flow trials"].append({**key,"Scenario":scenario,"Variant":label,"Observation":x,
                    "Contribution":None if x is None else .1*(x-5),"Clipped legs":legs,
                    "1M pct":val["r1_pct"],"3M pct":val["r3_pct"],"Acceleration pp":val["accel_pp"],
                    "Latest slope":marginal[0],"Prior slope":marginal[1],"Oldest slope":marginal[2],
                    "Prior sessions":", ".join(str(w.get("sessions","")) for w in source.get("prior_months",[])),
                    "Flags":", ".join(val["flags"])})


def measure(tables,run,record,meta,raw,other):
    result=compute_etf_score(**record,config=CFG)
    d=result["v3.1"]
    key={"Run":run,"Sample":meta["Sample"],"ETF":record["etf"],"Report Date":result["report_date"]}
    fund={**key,"Cutoff":d["cutoff"]}
    for code,label in NAMES.items():
        model=result["versions"][code]
        fund[label+" Score"]=model["composite"]
        fund[label+" Coverage"]=model["effective_coverage"]
        fund[label+" Class"]=classification(model["composite"])
        fund[label+" Review"]=model["review"]
        parts=rows(model)
        limit=0.
        for name in V2:
            p=parts.get(name,{})
            coef=p.get("Coefficient",0.)
            rel=p.get("Reliability",0.)
            cap=(min(1.,d["quality"]["constituent_weight"]) if name in (Q,I) else
                 (d["history"]["reliability"] if code in ("v3","v3.1") else
                  result["history"]["reliability"] if code!="original_v1" else 1.) if name in (T,R) else 1.)
            if code=="original_v1" and name in (Q,I):
                cap=prepare_scoring_holdings(record["holdings_df"].head(10))[1]["known_weight_total"] or 0.
            limit+=coef*cap
            tables["Components"].append({**key,"Model":label,"Component":name,"Coefficient":coef,
                    "Reliability":rel,"Effective coefficient":coef*rel,"Observed":p.get("Observed score"),
                    "Adjusted":p.get("Score"),"Contribution":p.get("Contribution",0.),
                    "Evidence":"Inactive" if not coef else "Missing" if not rel else "Partial" if rel<1 else "Full",
                    "Detail":p.get("Notes"),"Formula":model["formula"],"Config hash":model["config_hash"]})
        fund[label+" Ceiling"]=min(1.,limit)
    fund.update({"Observed":result["observed_composite"],"State":result["evidence_state"],
                 "Review threshold":CFG.review_threshold,"Minimum possible":5-5*result["effective_coverage"],
                 "Maximum possible":5+5*result["effective_coverage"]})
    tables["Funds"].append(fund)
    q,liq,h=d["quality"],d["liquidity"],d["history"]
    tables["Evidence"].append({**key,**{k:meta.get(k) for k in ("Age years","AUM USD","Holdings","Venue")},
          "Top ten":result["coverage"]["top_ten_weight"],"Depth":q["constituent_weight"],
          "Available metrics":q["available_metric_weight"],"Quality coverage":q["metric_weighted_coverage"],
          "Expense":result["fees"]["total"],"Dollar volume":liq["volume_median"],"Volume percentile":liq["volume_percentile"],
          "Reference size":liq["volume_reference_n"],"Outside":liq.get("volume_outside"),"Ties":liq.get("volume_ties"),
          "History":h["reliability"],"Complete 3Y":record["period"]=="3Y" and result["history"]["horizon_return"] is not None,
          "Return":h["total_return"],"Drawdown":h["drawdown"],"Sharpe":h.get("sharpe"),"Sessions":h["observations"],
          "Rate fallbacks":h["rate_fallbacks"],"Start":h["start"],"End":h["through"],"Price checks":", ".join(h["flags"]),
          "Liquidity checks":", ".join(liq["flags"]),"Missing metrics":d["missing"][Q]})
    for name,status in d["statuses"].items():
        stamp=d["sources"].get(name,{})
        tables["Sources"].append({**key,"Source":name,"Status":status,"Cutoff":d["cutoff"],
                                   "published":stamp.get("published"),
                                   "Age days":(pd.Timestamp(key["Report Date"])-pd.Timestamp(stamp["observed"])).days
                                   if stamp.get("observed") else None,**stamp})
    for issuer,x in d["insiders"].items():
        tables["Insiders"].append({**key,"Issuer":issuer,"Status":x["reason"] or x.get("status"),
                   "Observed":x["score"],"Recent bp":x["recent_bp"],"Prior bp":x["prior_bp"],
                   "Broad bp":x["broad_bp"],"Acceleration bp":x["acceleration_bp"],"Counts":json.dumps(x["counts"])})
    for version in ("v3","v3.1"):
        v=result[version]
        for m in v["metrics"].iloc[:8].to_dict("records"):
            tables["Metrics"].append({**key,"Model":version,"Metric":m["Metric"],"Observed":m["Observed score"],
                     "Coverage":m["Portfolio coverage"],"Coefficient":m["Base allocation"]})
        weights=record["holdings_df"].groupby("Ticker")["Portfolio Weight"].sum()
        for x in v["factors"]:
            tables["Signals"].append({**key,"Model":version,**x,"Weight":weights.get(x["issuer"],0),
                    "Sector":d["accounting"].get(x["issuer"],{}).get("sector")})
    flows(tables,key,record,meta,d,raw,other)
    trial_inputs(tables,key,record,result)
    if meta["Sample"]=="Real" and run=="B":
        for name,notes in d["accounting"].items():
            tables["Accounting"].append({**key,"Issuer":name,"Revenue":notes["growth"].get("Revenue"),
                    "Income":notes["growth"].get("Net Income"),"Operating row":notes["operating_revenue"],
                    "Total row":notes["total_revenue"],"Periods and basis":json.dumps(notes,default=str)})


def trial_inputs(tables,key,record,result):
    d=result["v3.1"]
    v3=rows(result["versions"]["v3"])
    updated=rows(result)
    def trial(name,pairs):
        for component,(raw,rel) in pairs.items():
            tables["Variants"].append({**key,"Trial":name,"Component":component,"Observed":raw,
                                       "Reliability":rel if raw is not None else 0.})
    for label,components in [("A Flow gate",[F]),("E Filing provenance",[I]),("F Return path",[T,R]),
                              ("G Reference support",[L])]:
        trial(label,{k:(updated[k]["Observed score"],updated[k]["Reliability"]) for k in components})
    # No conflicting exposure or repeated verified market event in either study input.
    assert not d["issues"] and not any(x.get("counts",{}).get("replay") and x.get("score") is not None
                                      for x in d["insiders"].values())
    assert set(d["statuses"].values())<= {"verified","vintage_unknown"}
    for name in ("B Identity","H Source cutoff"):
        trial(name,{Q:(v3[Q]["Observed score"],v3[Q]["Reliability"])})
    for name,subset in [("C Factor provenance",set(range(5))),("D Fiscal evidence",{5,6})]:
        old=result["v3"]["metrics"].iloc[:8].to_dict("records")
        new=d["metrics"].iloc[:8].to_dict("records")
        items=[new[i] if i in subset else old[i] for i in range(8)]
        mass=sum(m["Base allocation"]*(m["Portfolio coverage"] or 0) for m in items)
        numerator=sum(m["Base allocation"]*(m["Portfolio coverage"] or 0)*(m["Observed score"] or 0) for m in items)
        trial(name,{Q:(numerator/mass if mass else None,mass)})
    if key["Sample"]!="Real":
        return
    for name,params in [("3M",dict(horizon=3)),("6M",dict(horizon=6)),("Calendar accrual",dict(elapsed=True)),
                        ("DD divisor 6",dict(drawdown_divisor=6.)),("DD if no Sharpe",dict(drawdown_only=True)),
                        ("Zero rate",{})]:
        h=history31(record["returns_df"][record["etf"]],record["adjusted_close"],record["as_of"],CFG,
                    record.get("risk_free_history") if name!="Zero rate" else None,inception=record["evidence31"].get("inception"),**params)
        trial(name,{T:(h["trend_score"],h["reliability"]),R:(h["risk_score"],h["reliability"]*h["risk_fraction"])})
    observed=d["history"]
    if observed.get("sharpe") is not None:
        sample=record["adjusted_close"].loc[observed["start"]:observed["through"]].pct_change(fill_method=None).iloc[1:]
        raw_sd=sample.std()
        if raw_sd>1e-12:
            ratio=observed["sharpe"]*observed["excess_sd"]/raw_sd
            trial("Raw volatility denominator",{R:(.6*np.clip(5+1.8*ratio,0,10)+.4*np.clip(10+25*observed["drawdown"],0,10),
                                                  observed["reliability"])})
    for factor in (.1,1,10):
        ref=record["reference"].copy()
        ref["Median Dollar Volume"]*=factor
        x=liquidity31(record["liquidity_history"],ref,record["as_of"],CFG,timestamp(d["cutoff"]),allow_outside=factor==1)
        trial(f"Reference x{factor}",{L:(x["score"],x["reliability"])})
    for name,metric in [("No momentum","Momentum (12-1)"),("No dilution","3Y Share Change")]:
        m=d["metrics"].set_index("Metric").loc[metric]
        lost=m["Base allocation"]*(m["Portfolio coverage"] or 0)
        remaining=updated[Q]["Reliability"]-lost
        delta=updated[Q]["Contribution"]/.32-lost*((m["Observed score"] or 0)-5)
        trial(name,{Q:(5+delta/remaining if remaining>1e-12 else None,remaining)})
    trial("No expense",{E:(None,0)})
    if d["history"]["drawdown"] is not None:
        trial("Downside only",{R:(max(0,10+25*d["history"]["drawdown"]),.4*d["history"]["reliability"])})
    if record["evidence31"].get("qualified"):
        from data.analytics import _quality_summary
        held,metadata=prepare_scoring_holdings(record["holdings_df"])
        metrics=compute_quality_metrics(held,record["factor_df"].drop(columns=["Book Value","Shares Outstanding","Total Debt"]),
                                        record["financial_growth_loader"],metadata,
                                        fixed=True,oriented=True,multiplier=12)
        trial("Multiplier 12",{Q:_quality_summary(metrics)})


def measure_all():
    data={"A":frozen(),"B":new_data()}
    tables=defaultdict(list)
    for run,source in data.items():
        by_fund={f["etf"]:f for f in source[0]["funds"]}
        adjacent={f["etf"]:f for f in data["B" if run=="A" else "A"][0]["funds"]}
        for record,meta in population(run,source):
            symbol=record["etf"]
            measure(tables,run,record,meta,by_fund.get(symbol),adjacent.get(symbol))
        print("Measured",run,len(tables["Funds"]),flush=True)
    refs=data["B"][2]["reference"]
    for ref,rows_ in [("A",data["A"][1]["reference"]),("B",refs["rows"])]:
        for row in rows_:
            tables["Reference"].append({"Run":ref,**{k:v for k,v in row.items() if k!="volumes"}})
    OUT.mkdir(exist_ok=True,parents=True)
    CACHE.parent.mkdir(exist_ok=True)
    with gzip.open(CACHE,"wb") as file:
        file.write(encoded(tables))


if __name__=="__main__":
    if "--tables" not in sys.argv:
        measure_all()
    if "--measure" not in sys.argv:
        from validation.stats31 import build
        from validation.book31 import publish
        publish(build(load(CACHE)),OUT/"ETF_SCORE_VALIDATION_V31.xlsx")
