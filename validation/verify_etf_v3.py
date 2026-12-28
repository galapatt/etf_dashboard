"""Offline cross-check for the December 19, 2026 review ZIP. No project imports.
Usage: python verify_etf_v3.py ETF_V3_REVIEW.zip
Requires Python 3.10+, numpy, pandas and openpyxl. Run without -O.
"""
import gzip, json, sys, zipfile
from io import BytesIO
from itertools import combinations
import numpy as np
import pandas as pd

if not __debug__:
    raise RuntimeError("Enable assertions")
z = zipfile.ZipFile(sys.argv[1] if len(sys.argv)>1 else "ETF_V3_REVIEW.zip")
day="2026-12-19"
data=json.loads(gzip.decompress(z.read("validation/inputs-"+day+".json.gz")))
extra=json.loads(z.read("validation/supplement-"+day+".json"))
book=pd.ExcelFile(BytesIO(z.read(next(k for k in z.namelist() if k.endswith(".xlsx")))))
def sheet(name):
    return book.parse(name, header=4).iloc[:,1:]
def real(df):
    return df.loc[df.Sample.eq("Real")].set_index("ETF")
def read(part):
    return pd.read_csv(z.open("ETF_"+part+"_COMPARISON.csv"),float_precision="round_trip")
def eq(x,y,atol=1e-10):
    np.testing.assert_allclose(x,y,rtol=1e-12,atol=atol,equal_nan=True)
def clip(x):
    return np.clip(x,0.,10.)
def rankcorr(a,b):
    return a.rank().corr(b.rank())
def labels(a):
    return np.digitize(a,[4.5,6,7.5])
def compare(a,b):
    return [len(a),float(a.std()),float(b.std()),float(abs(a-b).mean()),float(abs(a-b).max()),rankcorr(a,b),int(sum(labels(a)!=labels(b))),int((a.rank()!=b.rank()).sum())]
scores,parts=read("SCORE"),read("COMPONENT")
assert scores.groupby('Sample').size().to_dict()==dict(Real=15,Regression=8,Stress=24)
keys=["Sample","Report Date","ETF"]
assert not parts.duplicated(keys+["Component"]).any() and not scores.duplicated(keys).any()
models=["Original v1","Measured v1","v2","v3"]
for title,frame in [('Comparison',scores),('Components',parts)]:
    x=sheet(title)
    assert list(x.columns)==list(frame.columns)
    cols=frame.select_dtypes(include="number").columns
    eq(x[cols].to_numpy(),frame[cols].to_numpy())
for k,f in scores.set_index(keys).iterrows():
    g=parts.set_index(keys).sort_index().loc[k]
    assert len(g)==8
    for n in models:
        coeff=g[n+" Coefficient"]
        rel=g[n+" Reliability"]
        weight=coeff*rel
        obs=g[n+" Observed score"]
        if n in ("v2","v3"):
            delta=weight*(obs.fillna(5)-5)
        else:
            used=g[n+" Adjusted or fallback"]
            delta=coeff*(used.fillna(5)-5)/coeff[used.notna()].sum()
        eq(delta,g[n+" Contribution"])
        eq(5+delta.sum(),f[n+" Score"])
        eq(weight.sum(),f[n+" coverage" if n!="v3" else "v3 Effective Coverage"])
    eq(5+weight.sum()*(f["v3 Observed Composite"]-5),f["v3 Score"])
print("PASS 188 scores, contributions, coverage and workbook numeric columns")
s=real(scores)
p=real(parts)
v=s['v3 Score']
b=s['v2 Score']
coverage=s['v3 Effective Coverage']
def matrix(field):
    return p.reset_index().pivot(index="ETF",columns="Component",values=field).reindex(s.index)
d,d2=matrix("v3 Contribution"),matrix("v2 Contribution")
obs=matrix("v3 Observed score")
rel=matrix("v3 Reliability")
tr=real(sheet("Trials"))
ev=real(sheet("Evidence"))
rates=pd.Series(extra["rates"]).sort_index()
rates.index=pd.to_datetime(rates.index)
ref=np.array([x["Median Dollar Volume"] for x in extra["reference"]])
def dated(x):
    q=pd.DataFrame(**x)
    q.index=pd.to_datetime(q.index)
    return q.sort_index()
# Use the frozen full-length price histories as a session cross-check, not an external calendar.
grid=dated(data["funds"][0]["market"]).index
aweights=np.array([.21,.18,.12,.06,.03,.20,.10,.10])
anchors={"FCF Yield":(.005,.015,.035),"Shareholder Yield":(.005,.015,.04),
         "Momentum (12-1)":(-.10,.05,.20),"3Y Share Change":(.05,0,-.03),
         "Leverage (D/E)":(2,1,.4)}
def quality(f,orient,scale,fixed,valid_debt):
    mass=np.zeros(8)
    delta=np.zeros(8)
    for h in f["holdings"]:
        info=data["issuers"][h["Ticker"]]
        factors=info.get('factors',{})
        vals=[]
        for j,(nm,knots) in enumerate(anchors.items()):
            x=factors.get(nm)
            if j==4 and valid_debt:
                if info.get('debt')==0: x=0
                if min(info.get('shares') or 0,info.get('Book Value') or 0)<=0 or (x or 0)<0: x=None
            if x is None:
                vals.append(np.nan)
                continue
            sig=np.interp(x,sorted(knots),[-1,0,1] if j<3 else [1,0,-1])
            vals.append(clip(5+scale*sig*(1 if j<3 or orient else -1)))
        growth=pd.DataFrame(**info.get("growth",{}))
        for col in ["Revenue","Net Income"]:
            pct=growth.get(col,pd.Series(dtype=float)).dropna().sort_index().tail(3)
            vals.append(clip(5+pct.mean()/8) if len(pct) else np.nan)
        t,u=info.get("Trailing PE"),info.get("Forward PE")
        vals.append(clip(5+12.5*(1-u/t)) if (t or 0)>0 and (u or 0)>0 else np.nan)
        mass+=h["Portfolio Weight"]*np.isfinite(vals)
        delta+=h["Portfolio Weight"]*np.nan_to_num(np.array(vals)-5)
    den=1 if fixed else aweights[mass>0].sum()
    return .32*delta.dot(aweights)/den,mass.dot(aweights)/den
qcases={}
flowcases={}
resids={}
for f in data["funds"]:
    k=f["etf"]
    snap=json.loads(z.read(f"validation/snapshots/{day}/{k}-3Y.json"))
    for key,name in zip(["original_v1","v1","v2","v3"],models):
        eq(snap["versions"][key]["composite"],s.at[k,name+" Score"])
    m=dated(f['market'])
    assert m.index.equals(grid[grid>=m.index[0]])
    px=m.loc["2025-12-18":"2026-12-18","Adj Close"]
    ret=px.to_numpy()[1:]/px.to_numpy()[:-1]-1
    annual=rates.reindex(px.index[1:]-pd.Timedelta(days=1),method="ffill",tolerance=pd.Timedelta(days=6))
    assert annual.notna().all()
    ex=ret-np.expm1(np.log1p(annual.to_numpy())/252)
    sh=ex.mean()*np.sqrt(252)/ex.std(ddof=1)
    dd=(px/px.cummax()-1).min()
    tot=px.iloc[-1]/px.iloc[0]-1
    reliability=1 if px.index[0]==pd.Timestamp("2025-12-18") else min(1,len(ret)/252)
    eq([tot,dd,sh],ev.loc[k,["Return","Drawdown","Sharpe"]].astype(float))
    risk=.6*clip(5+1.8*sh)+.4*clip(10+25*dd)
    trend=clip(5+12.5*tot)
    eq([reliability,reliability],rel.loc[k,["Return Trend","Risk-Adj. Return"]])
    eq([risk,trend,clip(10-800*f["fee"])],obs.loc[k,["Risk-Adj. Return","Return Trend","Expense Ratio"]])
    volume=(m.Close*m.Volume).tail(20).median()
    pct=((ref<volume).sum()+.5*(ref==volume).sum())/len(ref)
    eq(.02*(10*pct-5),d.loc[k,'Liquidity'])
    old,c=quality(f,False,12,False,False)
    eq(old,d2.loc[k,"Holdings Quality"])
    new,c=quality(f,True,5,True,True)
    eq([new,c],[d.loc[k,"Holdings Quality"],rel.loc[k,"Holdings Quality"]])
    qcases[k]=[quality(f,*args)[0]-old for args in [(True,12,False,False),(False,12,True,False),(False,5,False,False)]]
    # For THIS sanitized file, date-eligible P/S records lack any venue evidence.
    neutral_weight=0.
    for h in f["holdings"]:
        issuer=h["Ticker"]
        filings=extra["filings"].get(issuer)
        if filings is None or (data['issuers'][issuer].get('shares') or 0)<=0:
            continue
        unresolved=False
        for filing in filings:
            when=pd.Timestamp(filing["filing_date"])
            if not 0<=(pd.Timestamp(day)-when).days<180:
                continue
            for row in filing["non_deriv_trades"]:
                if row["transaction_code"] in ("P","S") and 0<=(pd.Timestamp(day)-pd.Timestamp(row["date"])).days<180:
                    assert not row.get("market_verified")
                    unresolved=True
        if not unresolved:
            neutral_weight+=h["Portfolio Weight"]
    eq(neutral_weight,rel.loc[k,"Insider Flow"])
    eq(.32*c+.26*reliability+.14*neutral_weight+.13+.02,coverage[k])
    eq(d.loc[k,"Insider Flow"],0)
    eq(rel.loc[k,"Net Flows"],0)
    eq(5+new+.18*reliability*(trend-5)+.08*reliability*(risk-5)+.13*(clip(10-800*f["fee"])-5)+.02*(10*pct-5),v[k])
    q=dated(f["daily"])
    end=q.index[-1]
    t1,t2,t3=[end-pd.DateOffset(months=i) for i in [1,2,3]]
    off=q.loc[t3:].index.difference(grid)
    assert list(off)==[pd.Timestamp("2026-11-26")]
    assert q.at[off[0],'Net Flows']==q.at[off[0],'Price Impact']==q['Ending AUM'].diff().loc[off[0]]==0
    q=q.loc[q.index.isin(grid)]
    assert q.loc[t3:].index.equals(grid[(grid>=t3)&(grid<=end)])
    def rate(start,stop,months=None):
        a=q.loc[start:stop]
        denom=q.loc[q.index<start,"Ending AUM"].iloc[-1]
        flow=a["Net Flows"].sum()
        if months:
            published,tol=f["published"][str(months)]
            assert abs(flow-published)<=tol+.01
            err=a["Ending AUM"].iloc[-1]-denom-flow-a["Price Impact"].sum()
            if abs(err)>.01: resids[k,months]=(err,err/denom)
        return 100*flow/denom
    r1=rate(t1,end,1)
    r3=rate(t3,end,3)
    prior=(rate(t3,t2-pd.Timedelta(days=1))+rate(t2,t1-pd.Timedelta(days=1)))/2
    flowcases[k]=.4*clip(5+r1/2)+.35*clip(5+r3/4)+.25*clip(5+(r1-prior)/2)
print("PASS raw price, rate, quality, fee, volume, score and archive checks")
print("Residuals USD / opening assets after calendar sensitivity",resids)
holiday=pd.Series(flowcases).reindex(s.index)
eq(holiday,tr[(tr.Test=='Holiday test')&(tr.Variant=='40 35 25')]['Input score'].reindex(s.index))
print('Comparisons: n, SD(x), SD(y), MAE, max absolute change, rho, labels changed, ranks moved')
isolate=[b+x for _,x in pd.DataFrame.from_dict(qcases,orient="index").reindex(s.index).items()]
isolate.extend([b+(d-d2)[k] for k in ['Insider Flow','Return Trend','Risk-Adj. Return','Liquidity']])
isolate.append(v)
for letter,score in zip("ABCDEFGH",isolate):
    target=tr[(tr.Test=="Isolation")&tr.Variant.str.startswith(letter+" ")]
    eq(score,target.Composite.reindex(s.index))
    print(letter,np.round(compare(b,score),6))
path=(d-d2)[["Return Trend","Risk-Adj. Return"]].sum(axis=1)
for name,x,y in [('same v3 path',b+path,v),('same v2 path',b,v-path),('holiday',v,v+.1*(holiday-5)),('omit volume',v,v-d.Liquidity),('equal coverage',v,5+coverage.mean()*(s["v3 Observed Composite"]-5))]:
    print(name,np.round(compare(x,y),6))
print('Variance fractions',d.apply(lambda x:v.cov(x)/v.var()).round(6).to_dict())
print('Saturation',real(sheet("Signals")).groupby('Scale').score.apply(lambda x:x.isin([0,10]).mean()))
for a in ['Age years','AUM USD','Top ten','Fundamental coverage','Expense ratio','Holdings','Daily USD']:
    print(a,'rho score,coverage',rankcorr(ev[a],v),rankcorr(ev[a],coverage))
print('Top-ten vs quality reliability',rankcorr(ev['Top ten'],ev['Fundamental coverage']))
print('Median absolute pair distance',*[np.median([abs(x-y) for x,y in combinations(w,2)]) for w in [b,v]])
print('IQR',*[w.quantile(.75)-w.quantile(.25) for w in [b,v]])
print('Legacy sample and stress dispersion',scores.groupby("Sample")[[m+" Score" for m in models]].std())
for j in (1,2):
    zscores=[compare(b.drop(list(k)),v.drop(list(k))) for k in combinations(b.index,j)]
    gaps=np.array([a[2]-a[1] for a in zscores])
    print('delete',j,'min/max SD gap and negative count',min(gaps),max(gaps),sum(gaps<0))
print('Core numerical assertions passed')

# Supplemental checks for the exact archive. No inference about live source completeness.
eq([coverage.mean(),coverage.min(),coverage.max()],[.5260537440383763,.453006461056,.59543736882])
assert len(resids)==14
eq([ref.min(),ref.max()],[330745934,2231086640],atol=10)
print('Eligibility cap under current observed holdings and otherwise full data')
caps=.54+.46*ev['Top ten']-.26*(1-rel["Return Trend"])
print(caps.round(4).to_dict(), 'pass count',sum(caps>=.8))
print('Rank and label sensitivity to fees',compare(v,v-d["Expense Ratio"]))
print('Only complete 3y',compare(b[ev.CAGR.notna()],v[ev.CAGR.notna()]))
print('Largest activity and return horizons',ev[['Sessions','Return','Drawdown','Sharpe']].round(5))
print('Holiday only if both checks pass',compare(v,v+.1*(holiday-5)*[int((k,1) not in resids and (k,3) not in resids) for k in s.index]))
print('Sensitivity in the published single-component trials')
for name in ['Holiday test','Trend','Rates']:
    t=tr[tr.Test.eq(name)].pivot(columns="Variant",values="Composite")
    good=tr[tr.Test.eq(name)].pivot(columns="Variant",values="Input score").notna()
    t=t.where(good)
    base={'Holiday test':'40 35 25','Trend':'One year','Rates':'One year as supplied'}[name]
    for variant in t:
        e=t[base].notna() & t[variant].notna()
        print(variant,np.round(compare(t.loc[e,base],t.loc[e,variant]),6))
# The provided synthetic paths are intentionally distinct.
ret=np.tile([.0011,-.0005],63)
wealth=np.r_[1.,np.cumprod(1+ret)]
dd=(wealth/np.maximum.accumulate(wealth)).min()-1
risk=.6*clip(5+1.8*np.sqrt(252)*ret.mean()/ret.std(ddof=1))+.4*clip(10+25*dd)
trend=clip(5+12.5*(wealth[-1]-1))
fixed=5+.18*.5*(trend-5)+.13*(4.8-5)+.08*.5*(risk-5)+.1*.925+.05*1.4
qret=99/100-1
activity=5+qret*100/8+.1
a=5+.32*.4*3+.18*(trend-5)+.08*(risk-5)+.13*(4.8-5)+.15*(10/8+.1+(64/62-1)*4)
u=5+.32*.4*3+.18*.5*(trend-5)+.08*.5*(risk-5)+.13*(4.8-5)+.15*(activity-5)
eq([a,u,fixed+.384,fixed+.0768],scores.loc[scores.ETF.eq('Fund-2'),[n+' Score' for n in models]].values[0])
print("Fund-2 all four models passed",a,u,fixed+.384,fixed+.0768)
# Fund-level eligibility and adverse flow sensitivity depend on evidence quality.
assert (s['v3 Effective Coverage']<.8).all()
assert (d['Liquidity']<0).sum()==14 and (d['Liquidity']>0).sum()==1
assert (5+5*coverage<7.5).sum()==4
assert (ev.Drawdown<=-.4).sum()==7
assert np.isclose(rankcorr(v,b+path),.9928571428571429)
print("PASS supplemental checks")
