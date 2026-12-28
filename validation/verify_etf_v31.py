"""Direct numerical replication. No project imports. Run from the review directory with Python."""
import gzip
import json
from pathlib import Path
from math import fsum,sqrt
import sys
import hashlib

import numpy as np
import pandas as pd
import exchange_calendars as xc

if not __debug__:
    raise RuntimeError("Enable assertions")
ROOT=Path(__file__).resolve().parents[1]
DAY="2026-12-19"
B=ROOT/"validation"/("capture31-"+DAY)
CAL=xc.get_calendar("XNYS")
Q,T,I,A,E,R,F,L=("Holdings Quality","Return Trend","Insider Flow","ETF Activity","Expense Ratio",
                 "Risk-Adj. Return","Net Flows","Liquidity")
WEIGHTS=dict(zip((Q,T,I,A,E,R,F,L),(.32,.18,.14,0,.13,.08,.10,.05)))
COEFF=np.array([.21,.18,.12,.06,.03,.20,.10,.10])
KNOTS=[(.005,.015,.035),(.005,.015,.04),(-.10,.05,.20),(-.03,0,.05),(.40,1,2)]
end=pd.Timestamp("2026-12-18")


def read(path):
    with gzip.open(path,"rt",encoding="utf-8") as stream:
        return json.load(stream)


def load(name):
    return read(B/(name+".json.gz"))


def eq(a,b):
    np.testing.assert_allclose(a,b,atol=1e-10,rtol=1e-12,equal_nan=True)


def clip(x):
    return min(10,max(0,x))


def mapped(values):
    return [None if x is None else 5+5*np.interp(x,KNOTS[i],[-1,0,1] if i<3 else [1,0,-1])
            for i,x in enumerate(values)]


def dated(record):
    df=pd.DataFrame(**record)
    df.index=pd.to_datetime(df.index)
    return df.sort_index()


def growth(pairs):
    dates=sorted(pairs)
    rates=[100*(pairs[b]-pairs[a])/abs(pairs[a]) for a,b in zip(dates,dates[1:])
           if pairs[a] and pairs[b] is not None and 335<=(pd.Timestamp(b)-pd.Timestamp(a)).days<=395]
    if not rates or (pd.Timestamp(DAY)-pd.Timestamp(dates[-1])).days>550:
        return None
    return clip(5+np.mean(rates[-3:])/8)


def income(raw,sec,metric):
    for code in (["RevenueFromContractWithCustomerExcludingAssessedTax","Revenues","SalesRevenueNet"]
                 if metric=="Revenue" else ["NetIncomeLoss"]):
        facts=sorted(sec.get("annual",{}).get(code,[]),key=lambda r:r["filed"])
        latest={}
        for r in facts:
            if r["end"]<=r["filed"]<DAY:
                k=r["end"]
                if k in latest and latest[k][0]==r["filed"] and latest[k][1]!=r["val"]:
                    latest[k]=(r["filed"],None)
                else:
                    latest[k]=(r["filed"],r["val"])
        result=growth({k:v for k,(_,v) in latest.items()})
        if result is not None:
            return result
    return growth({r["end"]:r["items"].get("Total Revenue" if metric=="Revenue" else metric)
                   for r in raw.get("income",[]) if r["end"]<=DAY})


def endpoint(rows,anchor,age):
    valid=[(d,x) for d,x in rows if 0<=(anchor-pd.Timestamp(d)).days<=age]
    if not valid:
        return None
    last=max(d for d,x in valid)
    values={x for d,x in valid if d==last}
    if len(values)==1:
        x=values.pop()
        return x if x and x>0 else None


def factors(raw):
    cap=raw.get("marketCap")
    compatible=not any(s in str(raw.get("longName","")).upper() for s in (" ADR","DEPOSITARY","DEPOSITORY RECEIPT"))
    free=payout=debt=momentum=change=None
    if cap and cap>0 and compatible and raw.get("currency") and raw["currency"]==raw.get("financialCurrency"):
        for table,n,limit in [("quarterly",4,185),("annual",1,550)]:
            periods=sorted([(pd.Timestamp(x["end"]),x["items"]) for x in raw.get(table,[]) if x["end"]<=DAY],
                           key=lambda p:p[0],reverse=True)[:n]
            if len(periods)!=n or (pd.Timestamp(DAY)-periods[0][0]).days>limit:
                continue
            if any(not 75<=(a[0]-b[0]).days<=105 for a,b in zip(periods,periods[1:])):
                continue
            cf=[]
            net=[]
            for _,r in periods:
                def choose(*names):
                    return next((r[k] for k in names if r.get(k) is not None),None)
                cash=choose("Free Cash Flow")
                capex=choose("Capital Expenditure","Purchase Of PPE")
                ops=choose("Operating Cash Flow")
                if cash is not None:
                    cf.append(cash)
                elif ops is not None and capex is not None:
                    cf.append(ops-abs(capex))
                issuance=choose("Net Common Stock Issuance")
                sale=choose("Common Stock Issuance","Issuance Of Capital Stock")
                repurchase=choose("Repurchase Of Capital Stock")
                if issuance is None and None not in (sale,repurchase):
                    issuance=abs(sale)-abs(repurchase)
                div=choose("Common Stock Dividend Paid","Cash Dividends Paid")
                if issuance is not None and div is not None:
                    net.append(abs(div)-issuance)
            if free is None and len(cf)==n:
                free=sum(cf)/cap
            if payout is None and len(net)==n:
                payout=sum(net)/cap
    balances=[r for r in raw.get("balance",[]) if 0<=(pd.Timestamp(DAY)-pd.Timestamp(r["end"])).days<=185]
    if balances and raw.get("financialCurrency"):
        row=max(balances,key=lambda r:r["end"])["items"]
        d,e=row.get("Total Debt"),row.get("Stockholders Equity")
        if d is not None and d>=0 and e and e>0:
            debt=d/e
    a,b=[endpoint(raw.get("prices",[]),end-pd.DateOffset(months=m),7) for m in [12,1]]
    if a and b:
        momentum=b/a-1
    a,b=[endpoint(raw.get("shares",[]),end-pd.DateOffset(years=y),31) for y in [3,0]]
    if a and b and not raw.get("splits") and compatible:
        change=b/a-1
    return mapped([free,payout,momentum,change,debt])


def pe(t,u):
    return clip(5+12.5*(1-u/t)) if t and t>0 and u and u>0 else None


def neutral_eligible(filings,shares,cutoff):
    # Capture B contains no venue-verified trade. Prove which windows are eligible neutral observations.
    if not filings.get("complete") or not shares or shares<=0 or filings["index_from"]>"2026-06-23":
        return False
    for filing in filings["filings"]:
        if pd.Timestamp(filing["accepted"])>cutoff:
            continue
        if filing["form"]=="4/A" or not filing["date"]:
            return False
        for tx in filing["non_deriv_trades"]:
            if not tx["date"]:
                return False
            if (pd.Timestamp(DAY)-pd.Timestamp(tx["date"])).days>=180:
                continue
            if tx["transaction_code"] in ("P","S"):
                assert not tx.get("market_verified")
                return False
            if tx["transaction_code"] not in set("ADFGMLIJCKUWZXOHEN"):
                return False
    return True


def weighted(items):
    valid=[(w,x) for w,x in items if x is not None and w>0]
    coverage=fsum(w for w,x in valid)
    return (fsum(w*x for w,x in valid)/coverage,coverage) if coverage else (None,0.)


def flow(fund):
    df=dated(fund["daily"])
    through=df.index[-1]
    t1,t2,t3=[through-pd.DateOffset(months=m) for m in (1,2,3)]
    grid=CAL.sessions_in_range(t3,through)
    off=df.loc[t3:].index.difference(grid)
    assert len(off)==1 and off[0]==pd.Timestamp("2026-11-26")
    assert df.at[off[0],"Net Flows"]==df.at[off[0],"Price Impact"]==df["Ending AUM"].diff().at[off[0]]==0
    df=df.drop(off)
    assert grid.equals(df.loc[t3:].index)
    balances=df["Ending AUM"]
    assert df.loc[t3:].notna().all().all()
    delta=balances.diff()-df["Net Flows"]-df["Price Impact"]
    ok=True
    for m,t in [(1,t1),(3,t3)]:
        money=df.loc[t:,"Net Flows"].sum()
        amount,tol=fund["published"][str(m)]
        assert abs(money-amount)<=tol+.01
        before=balances.loc[balances.index<t].iloc[-1]
        error=balances.iloc[-1]-before-money-df.loc[t:,"Price Impact"].sum()
        if abs(error)>.01 or delta.loc[t:].abs().max()>.01:
            ok=False
    if not ok:
        return None,0.
    def ratio(start,stop):
        return 100*df.loc[start:stop,"Net Flows"].sum()/balances.loc[balances.index<start].iloc[-1]
    x=ratio(t1,through)
    avg=(ratio(t3,t2-pd.Timedelta(days=1))+ratio(t2,t1-pd.Timedelta(days=1)))/2
    return .4*clip(5+x/2)+.35*clip(5+ratio(t3,through)/4)+.25*clip(5+(x-avg)/2),1.


def risk(ret,full,annual):
    wealth=np.r_[1.,np.cumprod(1+ret)]
    drawdown=(wealth/np.maximum.accumulate(wealth)).min()-1
    excess=ret-np.expm1(np.log1p(annual)/252)
    sharpe=excess.mean()/excess.std(ddof=1)*sqrt(252)
    reliability=1 if full else min(1,len(ret)/252)
    return {T:(clip(5+12.5*(wealth[-1]-1)),reliability),
            R:(.6*clip(5+1.8*sharpe)+.4*clip(10+25*drawdown),reliability)}


def percentile(x,values,reverse=False):
    if len(values)<5 or x is None or not min(values)<=x<=max(values):
        return None
    p=np.mean([1 if v<x else .5 if v==x else 0 for v in values])
    return 10*(1-p if reverse else p)


def real(run):
    if run=="A":
        raw=read(ROOT/"validation"/("inputs-"+DAY+".json.gz"))
        funds=raw["funds"]
        extra=json.loads((ROOT/"validation"/("supplement-"+DAY+".json")).read_text())
        reference=extra["reference"]
        rates=extra["rates"]
    else:
        names=load("names")
        funds=load("funds")
        rates=load("rates")["values"]
        reference=load("reference")["rows"]
        cutoff=pd.Timestamp(load("cutoff")["cutoff"])
    ref=[]
    for peer in reference:
        if "Median Dollar Volume" in peer:
            assert peer["As Of"]=="2026-12-18" and peer["Available"]<=DAY
            if run=="B":
                eq(np.median(peer["volumes"][-20:]),peer["Median Dollar Volume"])
                assert pd.Timestamp(peer["retrieved"])<=cutoff
            ref.append(peer["Median Dollar Volume"])
    series=pd.Series(rates)
    series.index=pd.to_datetime(series.index)
    conflicts=set()
    for fund in funds:
        symbol=fund["etf"]
        prices=dated(fund["market"])
        px=prices.loc["2025-12-18":"2026-12-18","Adj Close"]
        assert px.index.equals(CAL.sessions_in_range(px.index[0],end))
        r=px.to_numpy()[1:]/px.to_numpy()[:-1]-1
        y=series.sort_index().reindex(px.index[1:]-pd.Timedelta(days=1),method="ffill",tolerance=pd.Timedelta(days=6))
        assert y.notna().all()
        result=risk(r,px.index[0]==pd.Timestamp("2025-12-18"),y.to_numpy())
        result[E]=(clip(10-800*fund["fee"]),1.)
        result[F]=flow(fund)
        if result[F][0] is None:
            conflicts.add(symbol)
        volume=(prices.Close*prices.Volume).tail(20).median()
        result[L]=weighted([(.4,percentile(volume,ref))])
        quality=[]
        insider=[]
        holdings=fund.get("provider",{}).get("rows",fund["holdings"])
        for holding in holdings:
            name=holding["Ticker"]
            w=holding["Portfolio Weight"]
            if run=="A":
                item=raw["issuers"][name]
                values=[None]*7+[pe(item.get("Trailing PE"),item.get("Forward PE"))]
            elif name in names:
                idx=names.index(name)
                item=load("issuer-"+str(idx))
                assert pd.Timestamp(item["retrieved"])<=cutoff
                sec=load("sec-"+str(idx)) if (B/f"sec-{idx}.json.gz").exists() else {}
                values=factors(item)+[income(item,sec,k) for k in ("Revenue","Net Income")]
                values.append(pe(item.get("trailingPE"),item.get("forwardPE")))
                if neutral_eligible(sec,item.get("sharesOutstanding"),cutoff):
                    insider.append((w,5.))
            else:
                continue
            quality.extend(zip(w*COEFF,values))
        result[Q]=weighted(quality)
        result[I]=weighted(insider)
        yield symbol,result
    assert conflicts==set("CIBR QTUM GRID EUV JEDI PSIL FCLD".split())


def synthetic():
    for i in range(8):
        r=np.tile([.001+.0001*i,-.0005],63)
        yield "Regression",f"Fund-{i+1}",{**risk(r,False,0),Q:(8.,.08),I:(None,0.),F:(None,0.),
                                          L:(6.4,1.),E:(4.8,1.)}
    grid=CAL.sessions_in_range("2025-12-15","2026-12-15")
    for i in range(24):
        n=(63,126,252,len(CAL.sessions_in_range("2023-12-15","2026-12-15"))-1)[i%4]
        ret=.0002*(i%7-3)+.012*np.sin(np.arange(n)/4+i)
        result=risk(ret[-(len(grid)-1):],n>=len(grid)-1,0)
        values=mapped([.003*i,.004*(i%10),.03*(i%13)-.15,.01*(i%9-4),(i%9)/4])
        result[Q]=weighted(zip((.2+.1*(i%8))*COEFF[:5],values))
        spread=percentile(.001*(1+i%5),[.001,.002,.002,.003,.004],True) if i%3!=1 else None
        volume=percentile(10+2*i,[10,20,30,40,50]) if i%3!=2 else None
        result.update({L:weighted([(.6,spread),(.4,volume)]),I:(None,0),E:(clip(10-800*.0004*i),1),F:(None,0)})
        yield "Stress",f"Sim-{i+1:02d}",result


def verify():
    manifest=ROOT/"validation/v31_manifest.json"
    if manifest.exists():
        record=json.loads(manifest.read_text(encoding="utf8"))
        for name,digests in record["evidence"].items():
            assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest() in digests,name
        assert sorted(f["etf"] for f in load("funds"))==record["universe"]
        print("PASS evidence integrity",len(record["evidence"]),"files")
    scores,parts=[pd.read_csv(ROOT/"outputs/etf-v31"/("ETF_"+k+"_COMPARISON_V31.csv"),float_precision="round_trip")
                  for k in ("SCORE","COMPONENT")]
    key=["Run","Sample","ETF"]
    assert not scores.duplicated(key).any() and not parts.duplicated(key+["Model","Component"]).any()
    assert len(scores)==62 and len(parts)==2480
    results=scores.set_index(key)
    points=parts.set_index(key+["Model","Component"]).sort_index()
    legacy=read(ROOT/"validation/v31_baseline.json.gz")
    models=("Original v1","Measured v1","v2","v3")
    labels=lambda s: "Constructive" if s>=7.5 else "Mixed / Positive" if s>=6 else "Neutral / Watch" if s>=4.5 else "Caution"
    for model in models+("v3.1",):
        s=scores[model+" Score"]
        assert s.between(0,10).all() and s.map(labels).equals(scores[model+" Class"])
        eq(scores[model+" Rank"],s.groupby([scores.Run,scores.Sample]).rank(ascending=False))
        assert scores[model+" Review"].eq(scores[model+" Coverage"]<scores["Review threshold"]).all()
    for row in legacy["Comparison"]:
        current=results.loc[("A",row["Sample"],row["ETF"])]
        for model in models:
            eq(current[model+" Score"],row[model+" Score"])
            eq(current[model+" Coverage"],row["v3 Effective Coverage" if model=="v3" else model+" coverage"])
            eq(current[model+" Rank"],row[model+" Rank"])
            label={"Measured v1":"Previous Classification","v3":"Revised Classification"}.get(model,model+" class")
            assert current[model+" Class"]==row[label]
    for row in legacy["Components"]:
        for model in models:
            now=points.loc[("A",row["Sample"],row["ETF"],model,row["Component"])]
            eq(now.Contribution,row[model+" Contribution"])
    print("PASS 188 pre-change scores, coverage, classifications, ranks and contributions")
    for identity,frame in parts.groupby(key+["Model"]):
        model=identity[-1]
        row=results.loc[identity[:-1]]
        coeff=frame.Coefficient
        coverage=coeff*frame.Reliability
        if model in ("Measured v1","Original v1"):
            d=coeff*(frame.Adjusted.fillna(5)-5)/coeff[frame.Adjusted.notna()].sum()
        else:
            d=coverage*(frame.Observed.fillna(5)-5)
        eq(d,frame.Contribution)
        eq([5+fsum(d),fsum(coverage)],[row[model+" Score"],row[model+" Coverage"]])
    print("PASS 310 model scores and coverages from 2480 component rows")
    cases={(run,"Real",s):v for run in ["A","B"] for s,v in real(run)}
    cases.update({("A",sample,name):v for sample,name,v in synthetic()})
    assert set(cases)==set(results.index)
    for identity,expected in cases.items():
        try:
            coverage=observed=0
            for label,(x,c) in expected.items():
                part=points.loc[identity+("v3.1",label)]
                eq([part.Coefficient,part.Observed,part.Reliability],[WEIGHTS[label],x if x is not None else np.nan,c])
                coverage+=WEIGHTS[label]*c
                observed+=WEIGHTS[label]*c*(x or 0)
            row=results.loc[identity]
            eq([5+observed-5*coverage,coverage,observed/coverage],[row["v3.1 Score"],row["v3.1 Coverage"],row.Observed])
            if identity[1]=="Real":
                inputs=load("funds") if identity[0]=="B" else read(ROOT/"validation"/("inputs-"+DAY+".json.gz"))["funds"]
                f=next(f for f in inputs if f["etf"]==identity[2])
                mass=fsum(x["Portfolio Weight"] for x in f.get("provider",{}).get("rows",f["holdings"]))
                eq(.46*mass+.26*expected[T][1]+.28,row["v3.1 Ceiling"])
        except AssertionError:
            print("Mismatch",identity,label)
            raise
    print("PASS 62 direct v3.1 reconstructions from frozen evidence and synthetic definitions")
    original=results.loc[("A","Real")]
    realparts=parts.query("Run=='A' and Sample=='Real'")
    pair=realparts[realparts.Component.isin([T,R])].pivot_table(index="ETF",columns="Model",values="Contribution",aggfunc="sum")
    rho=(original["v2 Score"]+pair.v3-pair.v2).rank().corr(original["v3 Score"].rank())
    eq(rho,.9928571428571429)
    assert original["v3.1 Ceiling"].ge(.8).sum()==4
    for (run,sample,model),frame in parts.groupby(["Run","Sample","Model"]):
        d=frame.pivot(index="ETF",columns="Component",values="Contribution")
        y=results.loc[(run,sample)][model+" Score"].reindex(d.index)
        if y.std()>0:
            eq(sum(y.cov(d[k])/y.var() for k in d),1.)
    print("PASS matched horizon",rho,"and variance identities")
    return True


if __name__=="__main__":
    verify()
