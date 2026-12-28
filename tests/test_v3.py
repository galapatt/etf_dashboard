"""Deterministic candidate regressions and cross-version contract tests."""
from dataclasses import replace
import json
import os
import subprocess
import sys
from math import fsum, sqrt
from pathlib import Path
from uuid import uuid4
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from components.clipboard import latest_report_row
from components.ui_layout import etf_score_section
from data.analytics import (_quality_summary, compute_etf_score, compute_quality_metrics, FACTOR_THRESHOLDS,
                            insider_holding_score, prepare_scoring_holdings, score_funds)
from data.candidate import market_observation, partial_liquidity
from data.etf_flows import flow_metrics
from data.measurements import (calendar, historical_rates, horizon_sessions, quarterly_activity,
                               return_metrics, sessions)
from data.scoring import classification, composite, ScoreConfig, V1, V3
from data.snapshots import save_snapshot, supplemental_inputs, venue_evidence
from tests.test_versioned_scoring import END, reference, snapshot, windows


CFG = ScoreConfig(version="v3")


def run_case(i=0, **changes):
    return compute_etf_score(**{**snapshot(i), "reference": reference(), "config": CFG, **changes})


def factor(name, raw, scale=5, **denominators):
    h, meta = prepare_scoring_holdings(pd.DataFrame({"Ticker":["X"], "Portfolio Weight":[.4]}))
    values = pd.DataFrame([{"Ticker":"X", name:raw, **denominators}])
    rows = compute_quality_metrics(h, values, None, meta, fixed=True, oriented=True, multiplier=scale)
    return next(row["Observed score"] for row in rows if row["Metric"] == name)


class Fundamentals(unittest.TestCase):
    def test_full_metric_set_agrees_on_constant_individual_scores(self):
        raw = pd.DataFrame([{"Ticker":"X","Portfolio Weight":1., "Trailing PE":20,"Forward PE":18}])
        h, meta = prepare_scoring_holdings(raw)
        inputs = pd.DataFrame([{"Ticker":"X", **{k:v[2] for k,v in FACTOR_THRESHOLDS.items()}}])
        def growth(_):
            return pd.DataFrame({"Revenue":[16.], "Net Income":[-4.]})
        values = []
        for fixed in (False,True):
            metrics = compute_quality_metrics(h,inputs,growth,meta,oriented=True,multiplier=5,fixed=fixed)
            self.assertEqual(len(metrics),8)
            self.assertTrue(all(m["Portfolio coverage"]==1 for m in metrics))
            values.append(_quality_summary(metrics))
        np.testing.assert_allclose(values[0],values[1],atol=1e-14)

    def test_orientation_and_scaling(self):
        for name, (bad, neutral, good) in FACTOR_THRESHOLDS.items():
            with self.subTest(name=name):
                scores = [factor(name, raw) for raw in np.linspace(bad, good, 21)]
                self.assertTrue(all(a <= b for a,b in zip(scores, scores[1:])))
                self.assertEqual((scores[0], factor(name, neutral), scores[-1]), (0,5,10))
                for anchor, expected in ((bad, 2.), (good, 8.)):
                    x = neutral + .25 * (anchor - neutral)
                    self.assertAlmostEqual(factor(name, x, 12), expected)
                    self.assertAlmostEqual(factor(name, x), 5 + (expected-5)*5/12)

    def test_zero_debt_and_invalid_equity(self):
        name = "Leverage (D/E)"
        self.assertEqual(factor(name, 0), 10)
        self.assertEqual(factor(name, None, **{"Total Debt":0, "Book Value":1, "Shares Outstanding":50}), 10)
        for raw in (None, -1, np.inf):
            self.assertIsNone(factor(name, raw))
        for value in (None, 0, -1, np.nan):
            self.assertIsNone(factor(name, .4, Equity=value))

    def test_fixed_weights_and_per_metric_coverage(self):
        h = pd.DataFrame({"Ticker":["A","B"], "Portfolio Weight":[.4,.2]})
        f = pd.DataFrame({"Ticker":["A","B"],"FCF Yield":[.035, None], "3Y Share Change":[None,0.]})
        s = run_case(holdings_df=h, factor_df=f, financial_growth_loader=None)
        m = s["metrics"].set_index("Metric")
        self.assertEqual(m.at["3Y Share Change","Portfolio coverage"], .2)
        self.assertEqual(m.at["FCF Yield","Portfolio coverage"], .4)
        self.assertEqual(m.at["Income Growth","Portfolio coverage"], 0)
        self.assertAlmostEqual(m.iloc[:8]["Effective allocation"].sum(), 1)
        self.assertAlmostEqual(s["v3"]["quality"]["metric_weighted_coverage"], .21*.4+.06*.2)
        self.assertAlmostEqual(s["components"].iloc[0]["Contribution"], .32*.21*.4*5)

    def test_fund_two(self):
        s = run_case(1)
        for v, expected in [("v2", (.40, 8, 6.20, .3840, .594, 5.76358524471817)),
                            ("v3", (.08, 8, 5.24, .0768, .4916, 5.45638524471817))]:
            model = s["versions"][v]
            row = model["components"].iloc[0]
            values = [row[key] for key in ("Reliability","Observed score","Score","Contribution")]
            np.testing.assert_allclose(values+[model["effective_coverage"],model["composite"]], expected, atol=1e-12, rtol=0)
        self.assertAlmostEqual(s["v3"]["history"]["risk_score"], 9.995)


def trade(bp, age=1, code=None, **changes):
    day = str((END-pd.Timedelta(days=age)).date())
    tx = dict(date=day, amount=abs(bp)*100, change="A" if bp>=0 else "D",
              transaction_code=code or ("P" if bp>=0 else "S"), market_verified=True)
    return {"date":day,"filing_date":day,"non_deriv_trades":[{**tx, **changes}]}


def market(*filings, config=CFG):
    return market_observation(list(filings), 1e6, END, 180, config)


class InsiderTests(unittest.TestCase):
    def test_venue_evidence_is_dated_and_row_specific(self):
        item = dict(trade(1,market_verified=False),accession_number="abc")
        venue = pd.DataFrame([{"Accession":"abc","Row":1,"Available":END,
                               "Source":"verified transaction","Venue":"open market"}])
        for record,expected in [(venue,6.4),(venue.assign(Row=2),None),
                                (venue.assign(Venue="private"),5),
                                (venue.assign(Available="2026-12-16"),None)]:
            result = market_observation([item],1e6,END,180,CFG,venue_evidence(record,END))
            self.assertEqual(result["score"],expected)
        with self.assertRaises(ValueError):
            venue_evidence(pd.concat([venue,venue]),END)

    def test_cancellation_and_decay(self):
        for r,p,old,new in [(0,1,5,5.6),(0,-1,5,4.4),(1,0,7,6.4),(-1,0,3,3.6),(1,1,7,7)]:
            # A unit-weight code isolates the legacy algebra from its P multiplier.
            legacy = [trade(r, 89, "S"),trade(p, 90, "S")]
            self.assertAlmostEqual(insider_holding_score(legacy, 1e6, 180, END), old)
            data = market(trade(r,89),trade(p,90))
            self.assertAlmostEqual(data["score"],new)
            self.assertAlmostEqual(data["acceleration_bp"],r-p)

    def test_exclusions_and_missing(self):
        self.assertEqual(market()["score"],5)
        self.assertEqual(market(trade(100,code="A"))["score"],5)
        self.assertIsNone(market_observation(None,1e6,END,180,CFG)["score"])
        self.assertIsNone(market(trade(1,market_verified=False))["score"])
        result = market(trade(1),trade(100,code="A"),trade(-5,code="F"),
                        trade(-10,planned=True),trade(2,private=True),trade(3,code="J"))
        self.assertEqual(result["score"],6.4)
        self.assertEqual(result["counts"],dict(purchases=1, awards=1, compensation=1, planned=1, private=1, other=1))
        self.assertEqual(market(trade(-1,planned=True),config=replace(CFG,include_planned=True))["score"],3.6)

    def test_dates_and_duplicates(self):
        item = dict(trade(1), accession_number="123")
        self.assertIsNone(market(item,item)["score"])
        for row in [dict(item, stale=True),dict(item,filing_date=None),trade(1,date=None),
                    trade(1,date="2026-12-16"),dict(item,filing_date="2026-11-01")]:
            self.assertIsNone(market(row)["score"])
        self.assertEqual(market(trade(1),trade(-20,180),dict(trade(5),filing_date="2026-12-16"))["score"],6.4)


class MarketHistory(unittest.TestCase):
    def test_same_adjusted_series_for_quarter_trend_and_risk(self):
        idx = sessions("2025-09-30","2026-09-30")
        close = pd.Series(100.,index=idx)
        close.loc["2026-07-01":] = np.linspace(90,99,len(close.loc["2026-07-01":]))
        m = pd.DataFrame({"Close":200., "Adj Close":close, "Volume":100.})
        activity = quarterly_activity(m, pd.Series(1e6,index=idx), idx[-1])
        self.assertAlmostEqual(activity.iloc[-1]["Quarter Return %"],-1.)
        returns = close.pct_change().iloc[1:]
        s = run_case(available=idx[-1],source_as_of=idx[-1],as_of=idx[-1],adjusted_close=close,
                     returns_df=returns.to_frame("Fund-1"), activity_df=activity)
        h = s["v3"]["history"]
        self.assertAlmostEqual(h["total_return"],-.01)
        self.assertAlmostEqual(h["trend_score"],4.875)
        self.assertAlmostEqual(h["drawdown"],-.10)
        self.assertEqual(h["trough"],"2026-07-01")
        self.assertEqual(h["peak"],"2025-09-30")
        self.assertAlmostEqual(h["sharpe"], returns.mean()/returns.std()*sqrt(252))
        self.assertLessEqual(h["risk_score"],9)

    def test_equal_annualized_performance(self):
        grid = horizon_sessions("5Y",END)
        prices = pd.Series(index=grid,dtype=float)
        for years,total in [(1,6.25),(3,9.1375),(5,10)]:
            dates = horizon_sessions(f"{years}Y",END)
            prices.loc[dates[0]], prices.loc[END] = 100/(1.1**years),100
        prices = prices.interpolate()
        for years,total in [(1,6.25),(3,9.1375),(5,10)]:
            s = run_case(period=f"{years}Y", returns_df=prices.pct_change().iloc[1:].to_frame("Fund-1"),
                         adjusted_close=prices)
            self.assertAlmostEqual(s["history"]["trend_score"], total)
            self.assertAlmostEqual(s["v3"]["selected_cagr"], .1)
            self.assertAlmostEqual(s["v3"]["history"]["trend_score"], 6.25)

    def test_partial_stale_and_future(self):
        s = run_case()
        h = s["v3"]["history"]
        self.assertEqual(h["reliability"],.5)
        self.assertIsNone(h["horizon_return"])
        self.assertIsNone(s["v3"]["selected_cagr"])
        self.assertIn("zero_rate_fallback",h["flags"])
        returns = snapshot()["returns_df"]
        self.assertIsNone(run_case(returns_df=returns.iloc[:-1])["v3"]["history"]["total_return"])
        returns.loc[END+pd.Timedelta(days=1)] = 9.
        self.assertEqual(run_case(returns_df=returns)["v3"]["history"],h)
        with self.assertRaises(ValueError):
            run_case(available="2026-12-16")
        with self.assertRaises(ValueError):
            run_case(adjusted_close=pd.Series([1,2],index=[END,END]))

    def test_rate_publication_and_sample_volatility(self):
        idx = calendar().sessions_window(END,-5)
        data = pd.DataFrame({"Annual Rate":[.04,.06,.9],"Available":idx[[0,2,4]]},index=idx[[0,1,4]])
        rates = historical_rates(idx,data,7)
        np.testing.assert_allclose(rates,[np.nan,.04,.04,.06,.06])
        self.assertTrue(historical_rates(idx,data.set_axis(idx[[0,1,4]]-pd.Timedelta(days=15)),7).isna().all())
        r = pd.Series([0,.01,-.005,.03,-.015],index=idx)
        result = return_metrics(r, END, candidate=CFG,risk_free_history=data)
        excess = r - ((1+rates.fillna(0))**(1/252)-1)
        self.assertAlmostEqual(result["sharpe"], sqrt(252)*excess.mean()/excess.std())
        self.assertEqual(result["rate_fallbacks"],1)

    def test_boundaries_and_zero_volatility(self):
        for values, drawdown in [([0.,0.],0.),([-1.,0.],-1.),([-.4,.01],-.4),([.1,.2],0.)]:
            result = return_metrics(pd.Series(values),END,candidate=CFG)
            self.assertAlmostEqual(result["drawdown"],drawdown)
            if values[0]==0:
                self.assertIsNone(result["risk_score"])


class Integration(unittest.TestCase):
    def test_dashboard_environment_selection(self):
        env = dict(os.environ, ETF_SCORE_VERSION="v3",
                   ETF_SCORE_PARAMETERS='{"factor_multiplier":12,"review_threshold":0.82}')
        script = ("import app; print(app.SCORING.version, app.SCORING.factor_multiplier, "
                  "app.SCORING.review_threshold, app.server.test_client().get('/_dash-layout').status_code)")
        output = subprocess.check_output([sys.executable,"-c",script],env=env,text=True)
        self.assertEqual(output.strip().splitlines()[-1],"v3 12 0.82 200")

    def test_supplements_reject_duplicate_sources(self):
        first = reference()
        with patch.dict(os.environ,{"ETF_LIQUIDITY_REFERENCE":"ref.csv"},clear=True), \
                patch("data.snapshots.pd.read_csv",return_value=pd.concat([first,first])):
            with self.assertRaisesRegex(ValueError,"duplicate_reference"):
                supplemental_inputs("FUND",pd.DataFrame(),END)
        rates = pd.DataFrame({"Annual Rate":[0,.02]},index=[END,END])
        with patch.dict(os.environ,{"ETF_RISK_FREE_HISTORY":"rates.csv"},clear=True), \
                patch("data.snapshots.pd.read_csv",return_value=rates):
            with self.assertRaisesRegex(ValueError,"duplicate_session"):
                supplemental_inputs("FUND",pd.DataFrame(),END)

    def test_flow_bounds_and_size(self):
        for multiple in [1,1000,1e6]:
            # Constant monthly rates leave acceleration neutral even at extreme levels.
            for amount,expected in [(1e3,8.75),(-1e3,1.25),(0,5),(2,5.925)]:
                data = windows(amount*multiple,100*multiple,3*amount*multiple,100*multiple)
                self.assertAlmostEqual(flow_metrics(data,END)["score"],expected)
        self.assertLess(flow_metrics(windows(2,1000,6,1000),END)["score"],5.925)

    def test_partial_liquidity(self):
        data = snapshot()["liquidity_history"]
        ref = reference()
        for columns,rel,value in [(["Spread"],.6,6),(["Dollar Volume"],.4,7),(list(data),1.,6.4)]:
            out = partial_liquidity(data[columns],ref,END,CFG)
            self.assertAlmostEqual(out["score"],value)
            self.assertAlmostEqual(out["reliability"],rel)
            liquidity = run_case(liquidity_history=data[columns])["components"].iloc[-1]
            self.assertAlmostEqual(liquidity["Contribution"], .05*rel*(value-5))
        for missing in [None, ref.iloc[:4], ref.assign(Available=END+pd.Timedelta(days=1))]:
            self.assertIsNone(partial_liquidity(data,missing,END,CFG)["score"])
        with self.assertRaises(ValueError):
            partial_liquidity(data,pd.concat([ref,ref]),END,CFG)

    def test_fixed_and_legacy_empty_cases(self):
        self.assertAlmostEqual(composite({})["composite"],4.861111111111111)
        neutral = dict.fromkeys(V1,5)
        self.assertEqual(composite(neutral)["composite"],5)
        del neutral["ETF Activity"]
        self.assertAlmostEqual(composite(neutral)["composite"],4.925)
        empty = composite({"ETF Activity":10},config=CFG)
        for key in ("observed_composite","composite"):
            self.assertIsNone(empty[key])
        self.assertEqual(classification(empty["composite"]),"Unavailable")
        self.assertEqual(empty["effective_coverage"],0)
        self.assertEqual(fsum(V3.values()),1.)
        single = composite({"Expense Ratio":0},config=replace(CFG,review_threshold=.13))
        self.assertFalse(single["review"])
        self.assertEqual(single["effective_coverage"],.13)
        self.assertEqual(single["composite"],4.35)
        self.assertEqual(single["observed_composite"],0)
        blank = run_case(holdings_df=pd.DataFrame(),returns_df=pd.DataFrame(),activity_df=pd.DataFrame(),
                         expense_ratio=None,liquidity_history=None,flows=None,reference=None)
        self.assertEqual(blank["label"],"Unavailable")
        self.assertIsNone(blank["score"])
        self.assertIsNone(blank["v3"]["quality"]["adjusted_score"])
        self.assertAlmostEqual(blank["versions"]["v1"]["composite"],4.861111111111111)

    def test_reconstruction_and_bounds(self):
        rng = np.random.default_rng(11)
        for i in range(102):
            obs = {k:(10.*i if i<2 else rng.uniform(0,10)) for k in V3}
            rel = {k:(1. if i<2 else rng.uniform()) for k in V3}
            s = composite(obs,rel,config=CFG)
            self.assertTrue(0<=s["composite"]<=10 and 0<=s["observed_composite"]<=10)
            self.assertEqual(s["composite"], 5+fsum(s["components"]["Contribution"]))
            self.assertAlmostEqual(s["composite"],5+s["effective_coverage"]*(s["observed_composite"]-5))

    def test_pre_edit_baseline_and_export(self):
        baseline = json.loads(Path("validation/legacy_baseline.json").read_text())
        for i in range(8):
            record = snapshot(i)
            s = run_case(i, config=ScoreConfig())
            self.assertEqual(s["version"],"v1")
            for model, expected in baseline["models"][record["etf"]].items():
                found = s["versions"][model]
                self.assertEqual([found["composite"],found["effective_coverage"]],expected)
            row = latest_report_row(record["activity_df"], record["flows"],s,record["holdings_df"],etf=record["etf"])
            self.assertEqual(list(row)[:len(baseline["header"])],baseline["header"])
            self.assertEqual(row["v3 observed composite"],s["versions"]["v3"]["observed_composite"])
        self.assertIn("Experimental v3",str(etf_score_section(run_case())))

    def test_batch_and_first_seen_snapshot(self):
        rows = [snapshot(1),snapshot()]
        s = run_case()
        for ref in [None,reference()]:
            group = score_funds(rows,config=CFG,reference=ref)
            self.assertEqual(group[("FUND-1","2026-12-15")]["score"],run_case(reference=ref)["score"])
        with self.assertRaises(ValueError):
            score_funds(rows*2,config=CFG)
        tmp = Path(__file__).parent / ("snapshot-" + uuid4().hex)
        tmp.mkdir()
        try:
            stamp = "2026-12-15T18:00:00-05:00"
            self.assertTrue(save_snapshot(tmp,"EXAMPLE",s,captured_at=stamp))
            self.assertFalse(save_snapshot(tmp,"EXAMPLE",s,captured_at=stamp))
            data = json.loads(next(Path(tmp).rglob("*.json")).read_text())
            self.assertEqual(data["versions"]["v3"]["composite"],s["score"])
            with self.assertRaises(ValueError):
                save_snapshot(tmp,"EXAMPLE",s,captured_at="2026-12-16T18:00:00-05:00")
        finally:
            folder = tmp/"2026-12-15"
            (folder/"EXAMPLE-1Y.json").unlink(missing_ok=True)
            if folder.exists():
                folder.rmdir()
            tmp.rmdir()
