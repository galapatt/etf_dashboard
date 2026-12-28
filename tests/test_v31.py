"""Deterministic regression checks for F01–F18, using no network or user configuration."""
from uuid import uuid4
import unittest
from pathlib import Path
from dataclasses import replace

import numpy as np
import pandas as pd

from components.clipboard import latest_report_row
from data.analytics import compute_etf_score, score_funds, score_factor, FACTOR_THRESHOLDS
from data.flow31 import verified_flow, verify_windows, COLUMNS
from data.fundamentals31 import cash, changes, derive, identities, periods
from data.insider_data import parse_ownership_document
from data.insiders31 import market31
from data.market31 import history31, liquidity31, source_status
from data.measurements import sessions, historical_rates
from data.prospective import store_capture, evaluate, forward_path
from data.scoring import ScoreConfig, composite, V3
from tests.test_versioned_scoring import END, reference, snapshot
from validation.records31 import DAY, daily, frozen, load, ROOT
from validation.stats31 import paired, variance, crossed

CFG=ScoreConfig(version="v3.1")
CUT=pd.Timestamp("2026-12-15T22:00Z")


def frame(amount=0, offset=-1):
    dates=sessions("2026-09-14",END)
    x=pd.DataFrame({"Net Flows":0.,"Price Impact":0.,"Ending AUM":100.},index=dates)
    x.iloc[offset,:2]=[amount,-amount]
    x.attrs["published_flows"]={1:(amount if dates[offset]>=pd.Timestamp("2026-11-15") else 0,0),3:(amount,0)}
    return x


class Flows(unittest.TestCase):
    def test_required_and_unrelated(self):
        for amount in (-10,0,10):
            for totals in (True,False):
                d=frame(amount)
                if not totals:
                    d.attrs.clear()
                val=verified_flow(d,END,CFG)["score"]
                self.assertEqual(val is not None,totals)
                if amount==0 and totals:
                    self.assertEqual(val,5)
                self.assertEqual(verified_flow(d.assign(notes=np.nan),END,CFG)["score"],val)
                for col in COLUMNS:
                    for bad in (d.drop(columns=col),d.copy()):
                        bad.loc[END,col]=np.nan
                        self.assertIsNone(verified_flow(bad,END,CFG)["score"])
                    self.assertIsNone(verified_flow(d.drop(columns=col),END,CFG)["score"])
                d.loc[END,"Ending AUM"]=101
                for x in [d,d.drop(columns="Price Impact")]:
                    self.assertIsNone(verified_flow(x,END,CFG)["score"])

    def test_calendar_and_residuals(self):
        d=frame()
        d.loc[pd.Timestamp("2026-11-26")]=[0,0,100]
        self.assertEqual(verified_flow(d,END,CFG)["score"],5)
        for field in COLUMNS:
            bad=d.copy()
            bad.loc["2026-11-26",field]+=1
            self.assertIsNone(verified_flow(bad,END,CFG)["score"])
        d.loc["2026-12-14","Ending AUM"]+=5
        w=verify_windows(d,END,CFG)["windows"][1]
        self.assertTrue(w["cumulative_ok"])
        self.assertEqual(len(w["daily_errors"]),2)
        self.assertFalse(w["verified"])

    def test_dates_and_opening(self):
        d=frame()
        self.assertIsNone(verified_flow(d.iloc[1:],END,CFG)["score"])
        self.assertIsNone(verified_flow(d,END,CFG,"2026-12-16")["score"])
        self.assertIsNone(verified_flow(d,"2026-12-23",CFG)["score"])
        d.attrs["published_through"]=END
        d.loc[END+pd.Timedelta(days=1)]=[999,0,1]
        self.assertEqual(verified_flow(d,END,CFG)["score"],5)
        d.attrs["published_through"]="2026-12-14"
        self.assertIsNone(verified_flow(d,END,CFG)["score"])

    @unittest.skipUnless((ROOT / f"inputs-{DAY}.json.gz").is_file(), "Requires local frozen inputs")
    def test_discrepancies(self):
        bad=set()
        for f in frozen()[0]["funds"]:
            v=verify_windows(daily(f),"2026-12-19",CFG)
            for m,w in v["windows"].items():
                self.assertTrue(w["published_ok"])
                self.assertIn("2026-11-26",w["off_calendar"])
                if not w["verified"]:
                    bad.add(f["etf"])
                if f["etf"]=="CIBR":
                    self.assertFalse(w["daily_ok"] or w["cumulative_ok"] or w["verified"])
        self.assertEqual(bad,set("CIBR QTUM GRID EUV JEDI PSIL FCLD".split()))

    def test_impulse(self):
        for offset,delta in [(-1,.4125),(25,.025),(2,.025)]:
            for sign in (-1,1):
                for scale in (1,1000):
                    d=frame(sign,offset)
                    d[COLUMNS]*=scale
                    d.attrs["published_flows"]={m:(x*scale,t) for m,(x,t) in d.attrs["published_flows"].items()}
                    self.assertAlmostEqual(verified_flow(d,END,CFG)["score"],5+sign*delta)
        for impulse in (1e6,-1e6):
            self.assertIn(verified_flow(frame(impulse),END,CFG)["score"],(0.,10.))


class Inputs(unittest.TestCase):
    def test_aliases(self):
        d=pd.DataFrame({"Ticker":["CCO.TO","CCJ","B","B"],"Portfolio Weight":[.1,.3,.15,.15]})
        a,x=identities(d,END)
        b,y=identities(d[::-1],END)
        pd.testing.assert_frame_equal(a,b)
        self.assertEqual(x,y)
        self.assertEqual(a.Ticker.tolist(),["B"])
        classes=d.iloc[2:].assign(**{"Share Class":["a","b"]})
        self.assertEqual(len(identities(classes,END)[0]),2)
        self.assertTrue(identities(classes.assign(**{"Portfolio Weight":[.7,.5]}),END)[0].empty)
        self.assertTrue(identities(d.iloc[:1].assign(**{"Portfolio Weight":-1}),END)[0].empty)

    def test_anchors(self):
        raw=dict(prices=[["2025-12-15",100],["2026-11-13",120],["2026-12-14",999]],
                 shares=[[str(d.date()),10] for d in pd.date_range("2025-12-15",END,periods=36)])
        f=derive(raw,{},END)[0]
        self.assertAlmostEqual(f["Momentum (12-1)"],.2)
        self.assertIsNone(f["3Y Share Change"])
        raw["shares"].append(["2023-12-15",20])
        self.assertEqual(derive(raw,{},END)[0]["3Y Share Change"],-.5)
        raw["splits"]=[1]
        self.assertIsNone(derive(raw,{},END)[0]["3Y Share Change"])

    def test_periods(self):
        a,b,c=pd.to_datetime(["2023-06-30","2024-06-30","2026-06-30"])
        self.assertEqual(changes({a:2,b:4,c:8}),{"2024-06-30":100})
        self.assertFalse(changes({a:0,b:9}))
        rows=[dict(end=a,items={"Revenue":n}) for n in [1,2]]
        self.assertEqual(periods(rows,END)[a],{})
        facts=[dict(start=str(y)+"-01-01",end=str(y)+"-12-31",filed=filed,form="10-K",val=v)
               for y,filed,v in [(2024,"2025-01-31",100),(2025,"2026-01-31",110),(2025,"2026-12-16",500)]]
        x=derive({},{"annual":{"SalesRevenueNet":facts}},END)
        self.assertEqual(x[1]["Revenue"],{"2025-12-31":10})

    def test_cash_and_currency(self):
        row={"Operating Cash Flow":10,"Common Stock Dividend Paid":-1,"Cash Dividends Paid":-1,
             "Repurchase Of Capital Stock":-3,"Common Stock Issuance":1,"Issuance Of Capital Stock":1}
        self.assertEqual(cash([row]),(None,3))
        row["Capital Expenditure"]=0
        self.assertEqual(cash([row]),(10,3))
        bal={"Total Debt":0,"Stockholders Equity":100}
        raw=dict(currency="EUR",financialCurrency="USD",marketCap=100,
                 annual=[dict(end="2025-12-31",items=row)],balance=[dict(end="2026-09-30",items=bal)])
        self.assertIsNone(derive(raw,{},END)[0]["FCF Yield"])
        self.assertEqual(derive(raw,{},END)[0]["Leverage (D/E)"],0)
        bal["Stockholders Equity"]=0
        self.assertIsNone(derive(raw,{},END)[0]["Leverage (D/E)"])
        for currency,m in [("USD",1),("CAD",2)]:
            raw.update(currency=currency,financialCurrency=currency,marketCap=100*m)
            row["Operating Cash Flow"]=10*m
            self.assertEqual(derive(raw,{},END)[0]["FCF Yield"],.1)

    def test_statement_precedence(self):
        rec=snapshot()
        rec["factor_df"]=pd.DataFrame([{"Ticker":"Issuer","Leverage (D/E)":1,"Book Value":None,
                                        "Shares Outstanding":100,"Total Debt":0}])
        r=compute_etf_score(**rec,config=CFG,evidence31={"qualified":True})
        row=r["metrics"].set_index("Metric").loc["Leverage (D/E)"]
        self.assertEqual(row["Observed score"],5)
        self.assertAlmostEqual(r["v3.1"]["quality"]["metric_weighted_coverage"],.4*.23)

    def test_anchors_monotone(self):
        for knots in FACTOR_THRESHOLDS.values():
            x=sorted([1e30,-1e30]+[k+e for k in knots for e in (-1e-8,0,1e-8)],reverse=knots[0]>knots[-1])
            self.assertTrue(np.all(np.diff([score_factor(v,*knots) for v in x])>=0))
            self.assertEqual([score_factor(k,*knots) for k in knots],[-1,0,1])


class Filings(unittest.TestCase):
    tx=dict(date="2026-12-01",transaction_code="P",change="A",amount=10,planned=False,market_verified=True)
    meta=dict(complete=True,index_from="2026-01-01",through=END,event_basis="A",shares_basis="A")

    def filing(self,*rows,**extras):
        return {**dict(accession_number="a",date="2026-12-01",filing_date="2026-12-02",
                       accepted="2026-12-02T21:00Z",non_deriv_trades=list(rows)),**extras}

    def inspect(self,filings,shares=1e5,**meta):
        return market31(filings,shares,END,CUT,CFG,{**self.meta,**meta})

    def test_executions(self):
        a=self.filing(self.tx,self.tx)
        self.assertEqual(self.inspect([a,a])["recent_bp"],1)
        self.assertIsNone(self.inspect([self.filing(self.tx,accession_number=None)])["score"])
        b=self.filing(dict(self.tx,amount=20),form="4/A",accession_number="b",amends="a",accepted="2026-12-03T21:00Z")
        self.assertEqual(self.inspect([b,a])["recent_bp"],2)
        self.assertIsNone(self.inspect([b])["score"])
        e=self.filing(*[dict(self.tx,execution_id=x) for x in "ab"])
        self.assertEqual(self.inspect([e])["recent_bp"],2)
        self.assertEqual(self.inspect([self.filing(dict(self.tx,split_factor=2))],shares=2e5)["recent_bp"],1)

    def test_evidence(self):
        self.assertIsNone(self.inspect([],complete=False)["score"])
        self.assertIsNone(self.inspect([],index_from="2026-11-01")["score"])
        self.assertEqual(self.inspect([])["score"],5)
        for changes_ in (dict(transaction_code="A"),dict(private=True,market_verified=False),dict(planned=True)):
            self.assertEqual(self.inspect([self.filing(dict(self.tx,**changes_))])["score"],5)
        for changes_ in (dict(transaction_code="?"),dict(private=True),dict(planned=None),dict(market_verified=None),dict(share_basis="X")):
            self.assertIsNone(self.inspect([self.filing(dict(self.tx,**changes_))])["score"])
        future=self.filing(self.tx,accepted="2026-12-15T22:01Z")
        self.assertEqual(self.inspect([future])["score"],5)
        self.assertAlmostEqual(self.inspect([self.filing(self.tx)])["score"],6.4)

    def test_documents(self):
        xml="""<ownershipDocument><documentType>4</documentType><periodOfReport>2026-12-01</periodOfReport>
        <aff10b5One>0</aff10b5One><nonDerivativeTable><nonDerivativeTransaction>
        <transactionDate><value>2026-12-01</value></transactionDate>
        <transactionCoding><transactionCode>P</transactionCode></transactionCoding>
        <transactionAmounts><transactionShares><value>10</value></transactionShares>
        <transactionAcquiredDisposedCode><value>A</value></transactionAcquiredDisposedCode></transactionAmounts>
        </nonDerivativeTransaction></nonDerivativeTable></ownershipDocument>"""
        html="""<p>Date of Earliest Transaction 12/01/2026</p>
        <table><tr><th>Table I - Non-Derivative Securities Acquired, Disposed of, or Beneficially Owned</th>
        </tr><tr></tr><tr></tr><tr><td>Common</td><td>12/01/2026</td><td></td><td>P</td><td></td>
        <td>10</td><td>A</td><td>5</td><td>200</td><td>D</td></tr></table>"""
        for text,plan in ((xml,False),(html,None)):
            parsed=parse_ownership_document(text,"a")
            self.assertIs(parsed["planned"],plan)
            self.assertEqual(parsed["non_deriv_trades"][0]["amount"],10)
        with self.assertRaises(ValueError):
            parse_ownership_document("<html/>","a")


class Markets(unittest.TestCase):
    def test_excess(self):
        days=sessions("2026-11-30",END)
        rates=pd.Series(np.linspace(0,.1,len(days)),index=days)
        r=pd.Series(.001,index=days[1:])
        self.assertIsNotNone(history31(r,None,END,CFG,rates)["sharpe"])
        r+=np.expm1(np.log1p(rates.to_numpy()[:-1])/252)
        data=history31(r,None,END,CFG,rates)
        self.assertIsNone(data["sharpe"])
        self.assertEqual(data["drawdown"],0)
        flat=history31(r*0,None,END,CFG)
        self.assertIn("flat_prices_check_staleness",flat["flags"])
        self.assertIn("zero_rate_fallback",flat["flags"])
        dates=pd.to_datetime(["2026-12-01","2026-12-08","2026-12-09"])
        y=historical_rates(dates,pd.Series(.15,index=dates[:1]),7)
        self.assertEqual(y.notna().tolist(),[False,True,False])

    def test_gap_drawdown(self):
        days=sessions("2026-12-07",END)
        s=pd.Series([100,60,62,np.nan,100,90,99],index=days)
        def run(x,**kw):
            return history31(pd.Series(dtype=float),x,END,CFG,**kw)
        partial=run(s.tail(3),inception=days[-3])
        self.assertAlmostEqual(partial["drawdown"],-.1)
        self.assertIn("short_inception",partial["flags"])
        self.assertIn("internal_gap",run(s)["flags"])
        self.assertAlmostEqual(run(s)["observed_drawdown"],-.4)
        self.assertIn("stale_endpoint",run(s[:-1])["flags"])
        self.assertIn("suspended",run(s,status="suspended")["flags"])
        self.assertEqual(run(pd.Series([1,0],index=days[-2:]),status="terminal")["drawdown"],-1)
        s.loc[END+pd.Timedelta(days=1)]=10
        self.assertEqual(run(s)["observed_drawdown"],-.4)
        for y in [40,60]:
            self.assertAlmostEqual(run(pd.Series([100,100,y],index=days[-3:]))["drawdown"],y/100-1)

    def test_support(self):
        h=snapshot()["liquidity_history"]
        def liq(d,r):
            return liquidity31(d,r,END,CFG,CUT)
        for cols,score,rel in [(["Spread"],6,.6),(["Dollar Volume"],7,.4),(list(h),6.4,1)]:
            x=liq(h[cols],reference())
            self.assertAlmostEqual(x["score"],score)
            self.assertEqual(x["reliability"],rel)
        r=reference()
        self.assertEqual(liq(h[["Dollar Volume"]],r.assign(**{"Median Dollar Volume":40}))["score"],5)
        self.assertIsNone(liq(h,r.assign(Available="2026-12-14"))["score"])
        self.assertIsNone(liq(h,r.assign(Published="2026-12-15T21:30Z",Retrieved="2026-12-15T21:10Z"))["score"])
        with self.assertRaises(ValueError):
            liq(h,pd.concat([r,r]))
        for scale in [.1,10]:
            self.assertIsNone(liq(h[["Dollar Volume"]],r.assign(**{"Median Dollar Volume":r["Median Dollar Volume"]*scale}))["score"])

    def test_availability(self):
        self.assertEqual(source_status({"published":"2026-12-14","observed":"2026-12-15"},CUT),"invalid_chronology")
        self.assertEqual(source_status({"retrieved":"2026-12-15T22:01Z"},CUT),"future_retrieved")
        self.assertEqual(source_status({},CUT),"vintage_unknown")
        e=dict(cutoff="2026-12-15T19:00Z",sources={"fees":{"published":"2026-12-16"}})
        r=compute_etf_score(**snapshot(),evidence31=e,config=CFG)
        self.assertIsNone(r["composite"])
        self.assertEqual(r["v3.1"]["statuses"]["prices"],"close_after_cutoff")


class Validation(unittest.TestCase):
    def test_persistence(self):
        r=compute_etf_score(**snapshot(),config=CFG,evidence31=dict(cutoff=CUT))
        path=ROOT/"__pycache__"/("snapshot-"+uuid4().hex)
        path.mkdir(parents=True)
        try:
            def save(time):
                return store_capture(path,"FUND",r,{"raw":[1,2]},["FUND"],captured_at=time)
            with self.assertRaises(ValueError):
                save("2026-12-15T20:00Z")
            self.assertTrue(save(CUT))
            manifest=next(Path(path).rglob("*.json"))
            before=manifest.read_bytes()
            self.assertFalse(save(CUT+pd.Timedelta(minutes=1)))
            self.assertEqual(before,manifest.read_bytes())
        finally:
            for item in sorted(path.rglob("*"),reverse=True):
                if item.is_file():
                    item.unlink()
                else:
                    item.rmdir()
            path.rmdir()

    def test_forward(self):
        member={"ETF":"X","available":CUT,"score":5}
        self.assertEqual(evaluate({CUT:[member]},{},CUT,3)["eligible_dates"],0)
        self.assertEqual(forward_path(pd.Series(dtype=float),"2026-12-19T16:30Z","2026-12-19T16:30Z",12)["status"],"immature")
        with self.assertRaises(ValueError):
            evaluate({CUT:[member,member]},{},CUT,3)
        with self.assertRaises(ValueError):
            evaluate({CUT:[dict(member,available="2026-12-16T15:00Z")]},{},CUT,3)
        y=pd.Series(100.,index=sessions("2026-12-16","2027-03-16"))
        later="2027-04-01T21:00Z"
        self.assertEqual(forward_path(y,CUT,later,3)["total"],0)
        event=dict(date="2027-01-04",available=later,proceeds=0)
        self.assertEqual(forward_path(y,CUT,later,3,terminal=event)["drawdown"],-1)
        self.assertEqual(forward_path(y.iloc[:-1],CUT,later,3)["status"],"censored")

    def test_coverage(self):
        for c in (0,.4999,.5,.7999,.8):
            z=composite(dict.fromkeys(V3,8),dict.fromkeys(V3,c),config=CFG)
            self.assertEqual(z["review"],c<.8)
            if not c:
                self.assertIsNone(z["composite"])
            else:
                self.assertAlmostEqual(z["composite"],5+3*c)
        for q,sign in [(8,1),(2,-1)]:
            for c,expected in [(.2,.192),(.8,.768)]:
                z=composite({"Holdings Quality":q},{"Holdings Quality":c},config=CFG)
                self.assertAlmostEqual(z["composite"]-5,expected*sign)
        self.assertFalse(composite(dict.fromkeys(V3,5),dict.fromkeys(V3,.5),config=replace(CFG,review_threshold=.5))["review"])
        self.assertAlmostEqual(composite({})["composite"],4.861111111111111)

    def test_matched_and_variance(self):
        s=pd.Series([9.,8.,7.])
        result,_,_=paired(s,s.where(s!=9))
        self.assertEqual((result["Matched"],result["Exits"],result["Rank moves"]),(2,1,0))
        for a in [s[:0],s[:1],s*0]:
            self.assertIsNone(paired(a,a)[0]["Spearman"])
        self.assertEqual(paired(s[1:2],s[1:],pd.Series([0,1,0]))[0]["Clipped legs"],1)
        self.assertAlmostEqual(variance(pd.DataFrame({"a":s*.7,"b":s*.3}),s).sum(),1)
        self.assertTrue(variance(pd.DataFrame({"a":s}),s*0).isna().all())

    def test_crossed(self):
        cases=pd.DataFrame(crossed())
        self.assertEqual(len(cases),96)
        self.assertTrue(cases.Score.between(0,10).all())
        self.assertTrue(cases.groupby(["Visibility","Quality"])["Quality contribution"].nunique().eq(1).all())

    @unittest.skipUnless((ROOT.parent / "outputs/etf-v31").is_dir(), "Requires local v3.1 exports")
    def test_frozen(self):
        old=pd.DataFrame(load(ROOT/"v31_baseline.json.gz")["Comparison"]).set_index(["Sample","ETF"])
        scores=pd.read_csv(ROOT.parent/"outputs/etf-v31/ETF_SCORE_COMPARISON_V31.csv").query("Run=='A'").set_index(["Sample","ETF"])
        self.assertEqual(len(scores),47)
        for name in ("Original v1","Measured v1","v2","v3"):
            np.testing.assert_allclose(old[name+" Score"],scores.loc[old.index,name+" Score"],atol=1e-12,rtol=0)
        real=scores.loc["Real"]
        self.assertEqual(real["v3.1 Ceiling"].ge(.8).sum(),4)
        self.assertEqual(set(real.index[real["v3 Coverage"].lt(.5)]),set("QTUM EUV ORBX FCLD".split()))
        self.assertEqual(real["v3.1 Coverage"].ge(.8).sum(),0)

    def test_batch_export(self):
        a,b=snapshot(),snapshot(1)
        def run(batch):
            return score_funds(batch,config=CFG,reference=reference())[("FUND-1","2026-12-15")]
        z=run([a])
        self.assertEqual(run([b,a])["composite"],z["composite"])
        self.assertEqual(len(set(v["config_hash"] for v in z["versions"].values())),5)
        self.assertEqual(compute_etf_score(**a)["version"],"v1")
        export=latest_report_row(a["activity_df"],a["flows"],z,a["holdings_df"],etf=a["etf"])
        self.assertLess(list(export).index("v3 insider reason"),list(export).index("v3.1 composite"))
        self.assertEqual(export["v3.1 composite"],z["composite"])
        with self.assertRaises(ValueError):
            run([a,a])
