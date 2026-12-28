"""Matched sample diagnostics for v3.1. Every rank change is computed after matching."""
from itertools import combinations,product
from collections import defaultdict
from math import fsum
from pathlib import Path

import pandas as pd
import numpy as np

from data.scoring import V3,classification
from data.prospective import evaluate
from validation.study31 import NAMES,Q,T,I,A,E,R,F,L,OUT,CFG,DAY,ROOT
from validation.records31 import new_data,load
from validation.compare import correlation

MODELS=list(NAMES.values())
KEY=["Run","Sample","ETF","Report Date"]
GROUP=KEY[:2]
FEATURES=["Age years","AUM USD","Holdings","Top ten","Quality coverage","Expense","Dollar volume"]


def paired(a,b,legs=None):
    both=pd.concat([a.rename("a"),b.rename("b")],axis=1)
    valid=both.dropna().astype(float)
    x,y=valid.a,valid.b
    gap=y-x
    shifts=x.rank(ascending=False)-y.rank(ascending=False)
    stats={"Total":len(both),"Missing":len(both)-len(x),
           "Entries":int((both.a.isna()&both.b.notna()).sum()),"Exits":int((both.a.notna()&both.b.isna()).sum()),
           **correlation(x,y),"Left SD":x.std(),"Right SD":y.std(),"SD change":y.std()-x.std(),
           "Mean signed":gap.mean(),"Mean abs":gap.abs().mean(),"Max abs":gap.abs().max(),
           "Rank moves":int(shifts.ne(0).sum()),"Class changes":int(x.map(classification).ne(y.map(classification)).sum()),
           "Max climb":shifts.max(),"Max fall":shifts.min(),"Largest gain":gap.max(),"Largest loss":gap.min()}
    if legs is not None:
        stats["Clipped legs"]=legs.reindex(valid.index).mean()
    return stats,valid,shifts


def deletion(x,y,k):
    z=np.stack([x,y]).astype(float)
    if len(x)<=k+1:
        return {}
    trials=[]
    for indices in combinations(range(len(x)),k):
        a,b=np.delete(z,indices,axis=1)
        trials.append(b.std(ddof=1)-a.std(ddof=1))
    return {"Cases":len(trials),"SD gap min":min(trials),"SD gap max":max(trials),
            "Negative":int(np.sum(np.array(trials)<0))}


def variance(parts,score):
    observed=score.dropna()
    subset=parts.reindex(observed.index).fillna(0.)
    if len(observed)<2 or observed.max()==observed.min():
        return pd.Series(np.nan,index=subset.columns)
    ratios=subset.apply(lambda s:s.cov(observed)/observed.var())
    if not np.isclose(ratios.sum(),1,atol=1e-10,rtol=0):
        raise ValueError("variance reconciliation")
    return ratios


def sat(raw):
    vals=raw.dropna()
    return vals.isin([0,10]).mean() if len(vals) else np.nan


def level(x,n):
    return np.clip(5+x/n,0,10)


def comparisons(tables,out,base,group):
    fund=group.set_index("ETF")
    def get(name):
        x=tables[name]
        return x[x.Run.eq(base["Run"])&x.Sample.eq(base["Sample"])]
    evidence=get("Evidence").set_index("ETF")
    components=get("Components")
    def matrix(label,field):
        pivot=components[components.Model.eq(label)].pivot(index="ETF",columns="Component",values=field)
        return pivot.reindex(fund.index)
    scores={m:fund[m+" Score"] for m in MODELS}
    contributions={m:matrix(m,"Contribution") for m in MODELS}
    raw={m:matrix(m,"Observed").where(matrix(m,"Coefficient")>0) for m in MODELS}
    rels={m:matrix(m,"Reliability").where(matrix(m,"Coefficient")>0,0) for m in MODELS}
    def compare(title,a,b):
        stats,ab,moves=paired(a,b)
        out["Controls"].append({**base,"Contrast":title,**stats})
        return ab
    for m in MODELS:
        score=scores[m]
        coverage=fund[m+" Coverage"]
        ceiling=fund[m+" Ceiling"]
        s=score.dropna()
        values=raw[m].stack()
        out["Distribution"].append({**base,"Model":m,"Total":len(fund),"Scored":len(s),"Missing":len(fund)-len(s),
            "Mean":s.mean(),"Median":s.median(),"SD":s.std(),"IQR":s.quantile(.75)-s.quantile(.25),
            "Min":s.min(),**{f"P{x}":s.quantile(x/100) for x in (10,25,75,90)},"Max":s.max(),
            "Median separation":np.median([abs(a-b) for a,b in combinations(s,2)]) if len(s)>1 else None,
            "Unique":s.nunique(),"Unique 1dp":s.round(1).nunique(),"Unique 2dp":s.round(2).nunique(),
            "At zero":s.eq(0).sum(),"At ten":s.eq(10).sum(),"Observed cells":len(values),
            "Boundary share":sat(values),"Coverage":coverage.mean(),"Attainable":ceiling.mean(),
            "Can pass":int(ceiling.ge(fund["Review threshold"]).sum()),"Under review":int(fund[m+" Review"].sum()),
            **{label:int(fund[m+" Class"].eq(label).sum()) for label in ("Constructive","Mixed / Positive","Neutral / Watch","Caution","Unavailable")}})
        coeff=matrix(m,"Coefficient")
        ratios=variance(contributions[m],score)
        for col in ratios.index:
            if coeff[col].max()==0:
                continue
            x=raw[m][col]
            out["Variance"].append({**base,"Model":m,"Component":col,"N":len(score),"Observed N":int(x.count()),
                "Missing":int(x.isna().sum()),"Nominal":coeff[col].mean(),"Mean effective":(coeff[col]*rels[m][col]).mean(),
                "Contribution SD":contributions[m][col].std(),"Variance fraction":ratios[col],
                "At zero":int(x.eq(0).sum()),"At ten":int(x.eq(10).sum()),"Boundary share":sat(x)})
        for field in FEATURES:
            for target,series in [("Score",score),("Coverage",coverage)]:
                out["Associations"].append({**base,"Model":m,"Attribute":field,"Target":target,
                                              "Total":len(fund),**correlation(series,evidence[field])})
        for a,b in combinations([k for k in coeff if coeff[k].max()>0],2):
            for kind,data in [("Observed",raw[m]),("Contribution",contributions[m])]:
                out["Overlap"].append({**base,"Model":m,"Basis":kind,"Left":a,"Right":b,**correlation(data[a],data[b])})
        out["Overlap"].append({**base,"Model":m,"Basis":"Fund","Left":"Expense","Right":"Realized 12M return",
                              **correlation(evidence["Expense"],evidence["Return"])})
        if m in ("v3","v3.1"):
            metrics=get("Metrics")
            signals=metrics[metrics.Model.eq(m)].pivot(index="ETF",columns="Metric",values="Observed")
            for l,r,a,b in [(T,"Momentum (12-1)",raw[m][T],signals["Momentum (12-1)"]),
                            ("Shareholder Yield","3Y Share Change",signals["Shareholder Yield"],signals["3Y Share Change"])]:
                out["Overlap"].append({**base,"Model":m,"Basis":"Metric","Left":l,"Right":r,**correlation(a,b)})
    for left,right in combinations(MODELS,2):
        stats,ab,moves=paired(scores[left],scores[right])
        names={**base,"Left":left,"Right":right}
        out["Pairs"].append({**names,**stats})
        for k in (1,2):
            out["Deletion"].append({**names,"Removed":k,**deletion(ab.a,ab.b,k)})
        for symbol,row in ab.iterrows():
            out["Rank changes"].append({**names,"ETF":symbol,"Signed":row.b-row.a,"Absolute":abs(row.b-row.a),
                "Left rank":ab.a.rank(ascending=False)[symbol],"Right rank":ab.b.rank(ascending=False)[symbol],
                "Climb":moves[symbol],"Previous":classification(row.a),"Revised":classification(row.b)})
    b,v,w=[scores[m] for m in ("v2","v3","v3.1")]
    p={m:contributions[m][[T,R]].sum(axis=1) for m in MODELS}
    diff=p["v3"]-p["v2"]
    np.testing.assert_allclose((v-(b+diff)).values,((v-diff)-b).values,atol=1e-10)
    ab=compare("v2 plus v3 path vs v3",b+diff,v)
    if base==dict(Run="A",Sample="Real"):
        assert np.isclose(correlation(ab.a,ab.b)["Spearman"],.9928571428571429)
    compare("v2 vs v3 with v2 path",b,v-diff)
    complete=evidence["Complete 3Y"].astype(bool)
    compare("Complete 3Y only",b[complete],v[complete])
    eligible=pd.concat([raw[m].notna().astype(int) for m in MODELS]).groupby(level=0).min().astype(bool)
    common={m:5+contributions[m].where(eligible,0).sum(axis=1) for m in MODELS}
    for m in MODELS:
        compare(m+" common positive observed components vs 3.1",common[m],common["v3.1"])
        compare(m+" same v3.1 path vs 3.1",scores[m]-p[m]+p["v3.1"],w)
        for cols,label in [([L],"liquidity"),([F],"flows"),([F,L],"flows and liquidity")]:
            compare(m+" without "+label,scores[m],scores[m]-contributions[m][cols].sum(axis=1))
        c=fund[m+" Coverage"]
        compare(m+" constant mean coverage",scores[m],5+c.mean()*(scores[m]-5)/c.where(c.gt(0)))
    for m in ("v2","v3"):
        compare(m+" matched path and quality vs 3.1",
                scores[m]-p[m]+p["v3.1"]-contributions[m][Q]+contributions["v3.1"][Q],w)
    # Replace one ingredient of the return pair at a time, then the full pair.
    old=raw["v2"]
    c0=rels["v2"]
    new=raw["v3"]
    c1=rels["v3"]
    if base["Sample"]=="Real":
        # The one-year, zero-rate trial gives v2 the same raw path and
        # observation counts, retaining its risk-free assumption.
        rn=get("Variants")
        z=rn[rn.Trial.eq("Zero rate")].copy()
        z["Points"]=z.Component.map(V3)*z.Reliability*(z.Observed-5)
        common_path=z.groupby("ETF").Points.sum().reindex(b.index)
        compare("v2 selected vs one year at zero rate",b,b-p["v2"]+common_path)
        compare("v2 one year zero rate vs historical",b-p["v2"]+common_path,b+diff)
        compare("v2 and v3 one year at zero rate",b-p["v2"]+common_path,v-p["v3"]+common_path)
        compare("v3 and 3.1 one year at zero rate",v-p["v3"]+common_path,w-p["v3.1"]+common_path)
        choices=get("Evidence").set_index("ETF")
        for attr in ("Age years","AUM USD","Top ten","Depth","Dollar volume","Venue"):
            values=choices[attr].dropna()
            if values.empty:
                continue
            if attr=="AUM USD":
                values=np.log(values[values>0])
            category=values if attr=="Venue" else values.ge(values.median()).map({True:"Upper",False:"Lower"})
            for label,keys in category.groupby(category):
                idx=keys.index
                out["Groups"].append({**base,"Attribute":"Log AUM" if attr=="AUM USD" else attr,"Group":label,
                    "Split":values.median() if attr!="Venue" else None,"N":len(idx),"Mean score":w[idx].mean(),
                    "Mean coverage":fund.loc[idx,"v3.1 Coverage"].mean(),"Mean change":(w[idx]-v[idx]).mean(),
                    "Volume USD":choices.loc[idx,"Dollar volume"].median(),**correlation(v[idx],w[idx])})
    for col in (T,R):
        change=(new[col]-old[col])*c0[col]*V3[col]
        compare(col+" raw change at v2 reliability",b,b+change)
        compare(col+" reliability change at v3 observation",b,b+(new[col]-5)*(c1[col]-c0[col])*V3[col])
    # Every isolation compares one measurement against the published v3 on that same evidence.
    changes=[]
    def experiment(name,obs,rel,baseline="v3"):
        base_score=scores[baseline]
        before=raw[baseline][list(V3)]
        weights=pd.Series(V3)
        cov=rel.mul(weights).sum(axis=1)
        final=5+(obs.fillna(5)-5).mul(rel).mul(weights).sum(axis=1)
        final=final.where(cov>0)
        stats,ab,_=paired(base_score,final)
        idx=ab.index
        entry={**base,"Trial":name,"Baseline":baseline,**stats,
               "Coverage change":(cov-fund[baseline+" Coverage"]).loc[idx].mean(),
               "Saturation change":sat(obs.loc[idx].stack())-sat(before.loc[idx].stack()),
               "New cells":int((before.isna()&obs.notna()).sum().sum()),
               "Lost cells":int((before.notna()&obs.isna()).sum().sum())}
        out["Incremental" if name[:2] in [c+" " for c in "ABCDEFGHI"] else "Sensitivity"].append(entry)
        return final-base_score
    for name,g in get("Variants").groupby("Trial"):
        source="v3" if name[:2] in [c+" " for c in "ABCDEFGH"] else "v3.1"
        obs=raw[source][list(V3)].copy()
        rel=rels[source][list(V3)].copy()
        for row in g.itertuples():
            obs.loc[row.ETF,row.Component]=row.Observed
            rel.loc[row.ETF,row.Component]=row.Reliability
        change=experiment(name,obs,rel,source)
        if source=="v3":
            changes.append(change.rename(name))
    full=experiment("I Combined",raw["v3.1"][list(V3)],rels["v3.1"][list(V3)])
    frame=pd.concat(changes,axis=1)
    frame["Sum of isolated"]=frame.sum(axis=1)
    frame["Combined"]=full
    frame["Interaction"]=full-frame["Sum of isolated"]
    for symbol,line in frame.iterrows():
        out["Interactions"].append({**base,"ETF":symbol,**line.to_dict()})
    for scenario,g in get("Flow trials").groupby("Scenario"):
        main=g[g.Variant.eq("40/35/25")].set_index("ETF")["Contribution"]
        rest=w-contributions["v3.1"][F] if scenario.startswith("C") else v-contributions["v3"][F]
        for name,part in g.groupby("Variant"):
            variant=part.set_index("ETF")
            stats,ab,_=paired(rest+main,rest+variant["Contribution"],variant["Clipped legs"])
            out["Flow sensitivity"].append({**base,"Scenario":scenario,"Variant":name,**stats})
        compare("Flow "+scenario+" vs strict on v3",v,v+.0+main.reindex(v.index).fillna(0)-contributions["v3"][F])
    # Same exposure count, different issuer multiplicity and weights.
    signal=get("Signals")
    mapping={"FCF Yield":.21,"Shareholder Yield":.18,"Momentum (12-1)":.12,"3Y Share Change":.06,"Leverage (D/E)":.03}
    for model,sub in signal.groupby("Model"):
        for factor,cells in [("All",sub),*sub.groupby("factor")]:
            for scale in [5,12]:
                x=cells.copy()
                x["s"]=(5+scale*x.signal).clip(0,10)
                unique=x.drop_duplicates(["issuer","factor"])
                mass=x.Weight*x.factor.map(mapping)*.32
                out["Saturation"].append({**base,"Model":model,"Factor":factor,"Scale":scale,"N":len(x),
                    "Unique pairs":len(unique),"At zero":int(x.s.eq(0).sum()),"At ten":int(x.s.eq(10).sum()),
                    "Boundary share":sat(x.s),"Unique boundary share":sat(unique.s),
                    "Weighted share":mass[x.s.isin([0,10])].sum()/mass.sum(),
                    "Effective mass":mass.sum()/len(fund),"Raw P10":x.raw.quantile(.1) if factor!="All" else None,
                    "Raw P90":x.raw.quantile(.9) if factor!="All" else None})


def data_bridge(tables,out):
    parts=tables["Components"].query("Sample=='Real'")
    def pick(run,model):
        return parts[parts.Run.eq(run)&parts.Model.eq(model)].set_index(["ETF","Component"]).sort_index()
    old=pick("A","v3")
    a,b=pick("A","v3.1"),pick("B","v3.1")
    for key in a.index:
        name=key[1]
        u,z=a.loc[key],b.loc[key]
        x=0 if pd.isna(u.Observed) else u.Observed-5
        y=0 if pd.isna(z.Observed) else z.Observed-5
        amount=z.Contribution-u.Contribution
        cov=(z["Effective coefficient"]-u["Effective coefficient"])*(x+y)/2
        obs=(y-x)*(u["Effective coefficient"]+z["Effective coefficient"])/2
        assert abs(obs+cov-amount)<1e-10
        out["Data bridge"].append({"ETF":key[0],"Component":name,"A calculation":u.Contribution-old.loc[key].Contribution,
             "B data effect":amount,"Observation effect":obs,"Coverage effect":cov,
             "Market or fee":amount if name in (T,R,E,F) else 0.,
             "Holdings and statements":amount if name==Q else 0.,
             "Filing or reference":amount if name in (I,L) else 0.,
             "New evidence":bool(not u.Reliability and z.Reliability),
             "Total change":z.Contribution-old.loc[key].Contribution})
    # Replace old depth with the same top-feed holding identities measured on corrected sources.
    raw,extra,meta=new_data()
    original=load(ROOT/f"inputs-{DAY}.json.gz")
    for f,prior in zip(raw["funds"],original["funds"]):
        assert f["etf"]==prior["etf"]
        symbol=f["etf"]
        def quality(holdings,include_growth):
            from data.analytics import compute_quality_metrics,prepare_scoring_holdings
            h,meta=prepare_scoring_holdings(pd.DataFrame([{**x,**{k:raw["issuers"].get(x["Ticker"],{}).get(k)
                      for k in ("Trailing PE","Forward PE")}} for x in holdings]))
            factors=pd.DataFrame([dict(Ticker=t,**raw["issuers"].get(t,{}).get("factors",{})) for t in h.Ticker])
            def growth(t):
                return pd.DataFrame(**raw["issuers"].get(t,{}).get("growth",{})) if include_growth else None
            records=compute_quality_metrics(h,factors,growth,meta,fixed=True,oriented=True,multiplier=5)
            return .32*fsum(r["Base allocation"]*(r["Adjusted score"]-5) for r in records if r["Adjusted score"] is not None)
        q0=a.loc[(symbol,Q)].Contribution
        q1=quality(prior["holdings"],False)
        q2=quality(prior["holdings"],True)
        q3=quality(f.get("top_feed",f["holdings"]),True)
        q4=b.loc[(symbol,Q)].Contribution
        out["Quality bridge"].append({"ETF":symbol,"Frozen":q0,"Verified factor and PE":q1-q0,
                                     "New annual growth":q2-q1,"Top-feed revision":q3-q2,
                                     "Provider depth and eligibility":q4-q3,"New quality":q4})


def crossed():
    from data.candidate import decay_score
    from data.scoring import composite
    for n,sign,shares,visible,quality in product((63,126,252),(-1,1),(1e6,1e8),(.1,.3,.6,1.),(2.,8.)):
        insider=decay_score(10000*sign*100/shares,0,CFG)
        legs={Q:quality,T:7.,I:insider}
        z=composite(legs,{Q:visible,T:n/252,I:visible},config=CFG)
        yield {"Sessions":n,"Trade sign":sign,"Shares":shares,"Visibility":visible,"Quality":quality,
               "Insider":insider,"Coverage":z["effective_coverage"],"Score":z["composite"],
               "Quality contribution":.32*visible*(quality-5)}


def masking():
    rng=np.random.default_rng(31)
    weights=np.arange(20,0,-1)/210
    for direction in (-1,1):
        quality=5+direction*np.linspace(4,1,20)
        true=.32*weights.dot(quality-5)
        for design,order in [("Largest first",np.arange(20)),("Random",rng.permutation(20)),
                             ("Lowest quality first",quality.argsort())]:
            for depth in (.1,.3,.6,1.):
                before=np.r_[0,weights[order].cumsum()[:-1]]
                visible=np.minimum(weights[order],np.maximum(depth-before,0))
                delta=.32*visible.dot(quality[order]-5)
                yield {"Design":design,"Direction":direction,"Depth":depth,"Observed":5+delta/(.32*depth),
                       "Contribution":delta,"Full contribution":true,"Error":delta-true}


def build(records):
    tables={k:pd.DataFrame(v) for k,v in records.items()}
    out=defaultdict(list)
    fund=tables["Funds"]
    parts=tables["Components"]
    for label in MODELS:
        fund[label+" Rank"]=fund.groupby(GROUP)[label+" Score"].rank(ascending=False)
    for label in MODELS[:-1]:
        fund["Change vs "+label]=fund["v3.1 Score"]-fund[label+" Score"]
        base=parts[parts.Model.eq(label)].set_index(KEY+["Component"]).Contribution
        parts["Delta vs "+label]=parts.Contribution-parts.set_index(KEY+["Component"]).index.map(base)
    for key,group in fund.groupby(GROUP,sort=False):
        comparisons(tables,out,dict(zip(GROUP,key)),group)
    data_bridge(tables,out)
    for name,items in out.items():
        tables[name]=pd.DataFrame(items)
    for k in ("Funds","Components","Flows","Sources","Insiders","Metrics","Signals","Breaks","Flow trials","Evidence","Accounting"):
        frame=tables[k]
        first=KEY+({"Funds":[m+" Score" for m in MODELS]+["Observed","v3.1 Coverage","v3.1 Ceiling","State"],
                    "Components":["Model","Component","Observed","Reliability","Coefficient","Contribution","Evidence"]}.get(k,[]))
        tables[k]=frame[first+[c for c in frame if c not in first]]
    for name,file in [("Funds","SCORE"),("Components","COMPONENT")]:
        tables[name].to_csv(OUT / f"ETF_{file}_COMPARISON_V31.csv",index=False,encoding="utf-8-sig")
    tables["Incremental"]=tables["Incremental"].sort_values(GROUP+["Trial"])
    tables["Masks"]=pd.DataFrame(crossed())
    tables["Selection"]=pd.DataFrame(masking())
    shared=[]
    for run,raw in [("A",load(ROOT/f"inputs-{DAY}.json.gz")["funds"]),("B",load(ROOT/("capture31-"+DAY)/"funds.json.gz"))]:
        for a,b in combinations(raw,2):
            def exposures(row):
                return {h["Ticker"]:h["Portfolio Weight"] for h in row.get("provider",{}).get("rows",row["holdings"])}
            x,y=exposures(a),exposures(b)
            names=set(x)&set(y)
            shared.append({"Run":run,"First":a["etf"],"Second":b["etf"],"Shared names":len(names),
                           "Common exposure":fsum(min(x[n],y[n]) for n in names)})
    tables["Shared"]=pd.DataFrame(shared)
    stamp=load(ROOT/("capture31-"+DAY)/"cutoff.json.gz")["cutoff"]
    members=[{"ETF":r["ETF"],"score":r["v3.1 Score"],"available":stamp}
             for r in fund[fund.Run.eq("B")].to_dict("records")]
    forward=[]
    for m in (3,6,12):
        result=evaluate({stamp:members},{},stamp,m)
        forward.append({"Months":m,"Eligible dates":result["eligible_dates"],"Eligible observations":result["dates"][0]["total_n"],
                        "Estimate":result["estimate"],"Reason":"No endpoint has matured",**result["dates"][0]})
    tables["Forward"]=pd.DataFrame(forward)
    raw=tables["Signals"]
    tails=[]
    for (run,model,sector,metric),g in raw[raw.Sample.eq("Real")].groupby(["Run","Model","Sector","factor"],dropna=False):
        series=g.drop_duplicates("issuer").raw
        tails.append({"Run":run,"Model":model,"Sector":sector,"Factor":metric,"Issuers":len(series),
                      "Rows":len(g),"Min":series.min(),"P10":series.quantile(.1),"Median":series.median(),
                      "P90":series.quantile(.9),"Max":series.max()})
    tables["Tails"]=pd.DataFrame(tails)
    return tables
