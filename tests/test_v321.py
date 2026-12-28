"""v3.2.1 acceptance tests. Synthetic XML is built by the shared Form 4 test helpers."""
from base64 import b64decode
from copy import deepcopy
from datetime import timedelta
from io import BytesIO
import json
import os
from pathlib import Path
from unittest import TestCase, skipUnless
from unittest.mock import patch

from openpyxl import load_workbook
import pandas as pd

import app
from components.clipboard import latest_report_row
from components.ui_layout import etf_score_section, report_copy_controls
from data import analytics
from data.insiders321 import attach_share_notices, score_rows, stock_flow
from data.sec32 import Documents
from data.model31 import insider_observation
from data.measurements import report_price_metrics, report_activity_changes, sessions
from data.flow31 import positive_flow_weeks
from data.prospective import store_capture
from data.scoring import STOCK_FLOW, ScoreConfig, composite, configuration_hash
from data.snapshots import save_snapshot
from tests.test_v32 import (ACC, AMEND, CIK, CUT, DAY, ISSUER, KNOWN, PLAN, VERIFIED,
                            record32, scratch, submissions, synthetic, transaction)
from validation.compare321 import BRIEF, matched

CFG = ScoreConfig(version=STOCK_FLOW)
OLD = ScoreConfig(version="v3.2")


def run(window, issuer=ISSUER, **kwargs):
    return stock_flow("ISSUER",window,issuer,CUT,CFG,**kwargs)


def raw(age=0, **changes):
    row=dict(accession=ACC,row=age+2,amount=100,scale=1,change="A",transaction_code="P",
             ownership_type="D",date=str(DAY-timedelta(days=age)))
    return {**row,**changes}


def calc(rec):
    return analytics.compute_etf_score(**rec,config=CFG)


class Evidence(TestCase):
    def notice_window(self, units=1000000, title="Common Stock", cik=CIK):
        window = synthetic(transaction())
        issuer = dict(ISSUER, shares=[["2026-11-10", 1e6]])
        xml = f"""<edgarSubmission><headerData><submissionType>144</submissionType></headerData>
          <formData><issuerInfo><issuerCik>{cik}</issuerCik></issuerInfo><securitiesInformation>
          <securitiesClassTitle>{title}</securitiesClassTitle><noOfUnitsSold>800000</noOfUnitsSold>
          <noOfUnitsOutstanding>{units}</noOfUnitsOutstanding></securitiesInformation>
          <noticeSignature><noticeDate>12/15/2026</noticeDate></noticeSignature></formData>
          </edgarSubmission>""".encode()
        with scratch() as folder, patch("data.insiders321.last_session",return_value=pd.Timestamp(DAY)):
            store = Documents(folder, getter=lambda url:(xml, KNOWN))
            store.submissions = submissions([ACC, AMEND])
            store.submissions["filings"]["recent"]["form"] = ("10-K","4","144")
            attach_share_notices(window,issuer,store)
        return window,issuer

    def test_notice_confirms_units_only(self):
        w,issuer = self.notice_window()
        result = run(w,issuer)
        self.assertEqual(result["shares_date"],str(DAY))
        self.assertEqual(result["score"],run(w)["score"])
        self.assertEqual(result["recent_shares"],200)
        self.assertEqual(len(result["rows"]),1)
        self.assertEqual(issuer["shares"],[["2026-11-10",1e6]])
        self.assertIsNone(stock_flow("ISSUER",w,issuer,CUT,ScoreConfig(version=STOCK_FLOW,legacy_activity=True))["score"])
        self.assertIsNone(run(w,dict(issuer,shares=[["2026-12-16",1e6]]))["score"])

    def test_notice_mismatch_conflict_and_cutoff(self):
        for args in (dict(units=123),dict(title="Ordinary Shares"),dict(cik="0000009999")):
            w,issuer = self.notice_window(**args)
            self.assertIsNone(run(w,issuer)["score"])
        w,issuer = self.notice_window()
        notice = w["share_notices"][0]
        w["share_notices"].append(dict(notice,units=12))
        self.assertIsNone(run(w,issuer)["score"])
        w["share_notices"].pop()
        notice["source"]["retrieved"] = "2026-12-15T22:30Z"
        self.assertIsNone(run(w,issuer)["score"])

    @skipUnless(BRIEF.is_dir(), "Requires the local v3.2.1 replay brief")
    def test_all_supplied_chart_and_etf_replays(self):
        stocks,fixture=matched()
        self.assertEqual((len(stocks),len(fixture["funds"])),(61,15))

    def test_direct_ownership_and_fallback(self):
        for code,weight in {**analytics.TRADE_WEIGHTS,"I":1}.items():
            obs=score_rows([raw(transaction_code=code,change="D")],DAY,1e6,CFG)
            self.assertEqual(obs["recent_shares"],-100*weight)
        self.assertEqual(run(synthetic(transaction()))["recent_shares"],200.)
        for nature,total in [("By Family Trust",75.),("401(k) trust",0.),("Spouse Trust",40.),("",25.)]:
            obs=score_rows([raw(ownership_type="I",indirect_nature=nature)],DAY,1e6,CFG)
            self.assertEqual(obs["recent_shares"],total)
            if not total:
                self.assertEqual((obs["score"],obs["status"]),(5.,"zero_weight"))

    def test_paired_execution_and_informational_plan_status(self):
        pair=synthetic(transaction("M",amount=100000)+transaction("S",amount=100000),PLAN,checkbox=1)
        obs=run(pair)
        self.assertEqual((obs["recent_shares"],obs["score"]),(-30000.,0.))
        self.assertTrue(obs["rows"][1]["diagnostics"]["planned"])
        for note in ("Undisclosed", "Shares sold to cover tax withholding obligations.", PLAN+" "+VERIFIED):
            obs=run(synthetic(transaction("S"),note))
            self.assertAlmostEqual(obs["score"],3.6)
        # The shared synthetic builder emits A for every code except S.
        tax=transaction("F")
        self.assertEqual(run(synthetic(tax))["recent_shares"],20.)
        disposal=tax.replace("transactionAcquiredDisposedCode><value>A","transactionAcquiredDisposedCode><value>D")
        self.assertEqual(run(synthetic(disposal))["recent_shares"],-20.)
        conflict=run(pair,overrides={(ACC,1):{"conflict":True,"sources":[{"source":"test","available":KNOWN}]}})
        self.assertEqual(conflict["score"],0.)
        self.assertEqual(conflict["rows"][0]["diagnostics"]["warning"],"conflicting_override")

    def test_distinct_neutral_states_and_age(self):
        self.assertEqual(run(synthetic())["status"],"verified_empty")
        zero=run(synthetic(transaction(amount=0)))
        self.assertEqual((zero["status"],zero["counts"]["zero_quantity"]),("zero_quantity_only",1))
        self.assertEqual(run(synthetic(transaction()+transaction("S",amount=200)))["status"],"offsetting")
        rows=[raw(d,amount=2**i) for i,d in enumerate((-1,0,89,90,179,180))]
        v=score_rows(rows,DAY,1e6,CFG)
        self.assertEqual((v["recent_shares"],v["prior_shares"]),(12.,48.))
        self.assertEqual(len(v["rows"]),4)
        self.assertAlmostEqual(run(synthetic(transaction(age=90)))["score"],6.2)
        self.assertAlmostEqual(run(synthetic(transaction(age=89)))["score"],7.8)

    def test_duplicates_and_corrections(self):
        w=synthetic(transaction()+transaction("S"),amendment=transaction(amount=200))
        self.assertEqual(run(w)["recent_shares"],300.)
        w["records"].append(deepcopy(w["records"][0]))
        self.assertEqual(run(w)["recent_shares"],300.)
        w["records"][-1]["non_deriv_trades"][0]["amount"]="9"
        self.assertEqual(run(w)["reason"],"conflicting_accession")
        self.assertEqual(run(synthetic(transaction()*2,amendment=transaction()))["reason"],"amendment_unresolved")
        with self.assertRaises(ValueError):
            score_rows([raw(),raw()],DAY,1e6,CFG)

    def test_invalid_leg_blocks_whole_issuer(self):
        w=synthetic(transaction()+transaction("S"))
        for field,bad in (("change","?"),("amount",None),("amount",-1),("amount",True),("amount","nan"),
                          ("ownership_type",""),("transaction_code",""),("transaction_code","??"),
                          ("sec_title","Class B Common Stock"),("sec_title","Depositary Receipts"),
                          ("sec_title","Ordinary Shares"),("sec_title","Common Stock (Deferred Stock Units)"),
                          ("weighted_shares",100)):
            copy=deepcopy(w)
            copy["records"][0]["non_deriv_trades"][1][field]=bad
            self.assertIsNone(run(copy)["score"],field)
        with patch.object(analytics,"get_weighted_shares",return_value=(200,2)):
            self.assertIsNone(run(w)["score"])

    def test_one_split_and_bad_basis(self):
        w=synthetic(transaction(age=9))
        for day,ratio,expected in [("2026-12-11",2,400.),("2026-12-11",.5,100.),("2024-07-15",10,200.)]:
            self.assertEqual(run(w,dict(ISSUER,splits={day:ratio}))["recent_shares"],expected)
        for changes in (dict(splits={"2026-12-06":2}),dict(splits={"2026-12-15":2}),
                        dict(splits={"2026-12-12":-1}),dict(sharesOutstanding=0),dict(shares=[]),
                        dict(split_history_complete=False),dict(shares=[["2026-10-01",1e6]]),
                        dict(symbol="OTHER"),dict(retrieved="2026-12-15T23:00Z")):
            self.assertIsNone(run(w,dict(ISSUER,**changes))["score"])

    def test_partial_or_post_cutoff_is_unavailable(self):
        w=synthetic(transaction())
        for changes in (dict(stale=True), dict(complete=False),dict(index=[]),dict(records=[]),
                        dict(symbol="OTHER"),dict(tickers=["ISSUER","SECOND"]),dict(through="2026-12-14")):
            self.assertIsNone(run(dict(w,**changes))["score"])
        for field in ("accepted","retrieved"):
            late=deepcopy(w)
            f=late["records"][0]
            (f if field=="accepted" else f["source"])[field]="2026-12-15T23:00Z"
            self.assertIsNone(run(late)["score"])

class Dashboard(TestCase):
    def test_production_default_and_selector(self):
        with patch.dict(os.environ,{},clear=True):
            self.assertEqual(app.dashboard_score_config(),CFG)
            os.environ["ETF_SCORE_VERSION"]="v3.2"
            self.assertEqual(app.dashboard_score_config(),CFG)
        if app.SCORING.version == STOCK_FLOW:
            control=app.app.layout["use-v321"]
            self.assertTrue(control.value)
            self.assertEqual(control.label,"Use v3.2.1")
            self.assertNotIn("use-v32",list(app.app.layout))
        self.assertNotEqual(configuration_hash(CFG),configuration_hash(OLD))

    def test_selector_and_policy(self):
        with patch.dict(os.environ, {"ETF_SCORE_VERSION":STOCK_FLOW},clear=True):
            self.assertEqual(app.dashboard_score_config(),CFG)
        for base in (CFG,ScoreConfig(version="v3.1")):
            with patch.object(app,"SCORING",base):
                self.assertEqual(app.etf_score_config(True),CFG)
                self.assertEqual(app.etf_score_config(False).version,"v3.1")
                self.assertIs(app.etf_score_config(None),base)
        for setting in ({"review_threshold":.5},{"insider_scale":1.},{"volume_sessions":1}):
            with self.assertRaises(ValueError):
                ScoreConfig(version=STOCK_FLOW,**setting)

    def test_stock_policy_changes_both_path_and_key(self):
        rec=record32()
        first=calc(rec)
        old_hash=configuration_hash(OLD)
        with patch.dict(analytics.TRADE_WEIGHTS, P=1.25):
            after=calc(rec)
            self.assertNotEqual(first["config_hash"],after["config_hash"])
            self.assertNotEqual(first[STOCK_FLOW]["evidence_key"],after[STOCK_FLOW]["evidence_key"])
            self.assertEqual(after[STOCK_FLOW]["insiders"]["ISSUER"]["recent_shares"],125.)
            self.assertEqual(configuration_hash(OLD),old_hash)
        with patch.object(analytics,"INDIRECT_RULES",tuple(reversed(analytics.INDIRECT_RULES))):
            self.assertNotEqual(first["config_hash"],configuration_hash(CFG))
        rec["evidence31"]["cutoff"]="2026-12-15T22:01Z"
        self.assertNotEqual(first[STOCK_FLOW]["evidence_key"],calc(rec)[STOCK_FLOW]["evidence_key"])

    def test_single_adjustment_and_zero_eligible(self):
        for score,expected,points in [(8,5.6,.084),(0,4.,-.14),(None,None,0)]:
            value,mass=insider_observation({"A":.2,"B":.6},{"A":{"score":score},"B":{"score":None}})
            summary=composite({"Insider Flow":value},{"Insider Flow":mass},config=CFG)
            part=summary["components"].set_index("Component").loc["Insider Flow"]
            self.assertAlmostEqual(part["Score"],expected)
            self.assertAlmostEqual(part["Contribution"],points)
            self.assertAlmostEqual(summary["effective_coverage"],.028 if score is not None else 0.)
        rec=record32()
        rec["holdings_df"]=pd.concat([rec["holdings_df"]]*2,ignore_index=True)
        self.assertEqual(calc(rec)["components"].set_index("Component").at["Insider Flow","Reliability"],.4)
        rec["holdings_df"].at[0,"Portfolio Weight"]=.2
        self.assertEqual(calc(rec)["components"].set_index("Component").at["Insider Flow","Reliability"],0)

    def test_fund_order_and_allocation_independence(self):
        a,b=record32(),record32(1)
        key=("FUND-1",str(DAY))
        first=analytics.score_funds([a],config=CFG)[key]
        a["evidence31"].update(allocations={"ISSUER":.99},preferences=["Other"],provider={"rows":[]})
        for batch in ([b,a],[a,b]):
            scored=analytics.score_funds(batch,config=CFG)[key]
            self.assertEqual(first["composite"],scored["composite"])
            pd.testing.assert_frame_equal(first["components"],scored["components"])

    def test_historical_versions_and_isolation(self):
        rec=record32()
        prev=analytics.compute_etf_score(**rec,config=OLD)
        now=calc(rec)
        self.assertNotIn("v3.2",now["versions"])
        self.assertEqual(len(prev["versions"]),len(now["versions"]))
        for k,v in prev["versions"].items():
            if k!="v3.2":
                self.assertEqual(v["config_hash"],now["versions"][k]["config_hash"])
                pd.testing.assert_frame_equal(v["components"],now["versions"][k]["components"])
        def rest(x):
            return x["components"].set_index("Component").drop(index="Insider Flow")
        frozen = analytics.compute_etf_score(**rec,config=ScoreConfig(version=STOCK_FLOW,legacy_activity=True))
        pd.testing.assert_frame_equal(rest(prev),rest(frozen))
        self.assertEqual(prev["v3.2"]["liquidity"],frozen[STOCK_FLOW]["liquidity"])
        self.assertNotEqual(frozen["config_hash"],now["config_hash"])
        # The missing growth explanation now identifies the quarterly period.
        pd.testing.assert_frame_equal(rest(prev).drop(index="Net Flows",columns="Notes"),
                                      rest(now).drop(index="Net Flows",columns="Notes"))
        self.assertEqual(rest(now).at["Net Flows","Score"],5.)  # measured daily zeros
        self.assertAlmostEqual(now["components"].set_index("Component").at["Insider Flow","Score"],6.12)
        rec["evidence31"]["sec32"]={}
        unavailable=calc(rec)["components"].set_index("Component")
        self.assertIsNone(unavailable.at["Insider Flow","Score"])
        self.assertEqual(unavailable.at["Liquidity","Score"],5.)

    def test_published_flows_and_turnover_survive_accounting_mismatch(self):
        rec = record32()
        daily = rec["evidence31"]["daily"]
        daily.attrs["published_flows"] = {1:(-38610000,5000),3:(-121630000,5000)}
        daily.loc[daily.index[-1],"Ending AUM"] = 5e8
        result = calc(rec)
        detail = result[STOCK_FLOW]
        flow = detail["flow"]
        self.assertIn("aum_discrepancy",flow["flags"])
        self.assertIn("published_daily_difference",flow["flags"])
        self.assertAlmostEqual(flow["r1_pct"],-3.861)
        self.assertAlmostEqual(flow["r3_pct"],-12.163)
        self.assertIsNotNone(flow["score"])
        self.assertEqual(detail["liquidity"]["reliability"],1.)
        self.assertAlmostEqual(detail["liquidity"]["turnover_fraction"],(.01*62+.02)/63)
        export = latest_report_row(rec["activity_df"],rec["flows"],result,rec["holdings_df"],etf=rec["etf"])
        self.assertEqual(export["Net Flow (1M) USD"],-38610000)
        full = report_copy_controls(export, None).children[1].children[0].content
        self.assertEqual(full.splitlines()[1].split("\t")[-2:], ["-3.8610", "-12.1630"])
        self.assertEqual(export["Flow Status (3M)"],"ETFdb published")
        self.assertEqual(export["v3.2.1 1M daily_flow"],0)
        self.assertFalse(export["v3.2.1 1M daily_ok"])

    def test_turnover_needs_only_63_balances_and_matching_sessions(self):
        rec = record32()
        daily = rec["evidence31"]["daily"].iloc[-63:][["Ending AUM"]].copy()
        rec["evidence31"]["daily"] = daily
        self.assertEqual(calc(rec)[STOCK_FLOW]["liquidity"]["reliability"],1.)
        daily.iloc[-3,0] = 0
        self.assertEqual(calc(rec)[STOCK_FLOW]["liquidity"]["reliability"],.6)

    def test_published_totals_require_right_etf_and_opening_balance(self):
        rec = record32()
        daily = rec["evidence31"]["daily"]
        daily.attrs["published_flows"] = {1:(500,0),3:(600,0)}
        daily["Price Impact"] = float("nan")
        self.assertIsNotNone(calc(rec)[STOCK_FLOW]["flow"]["score"])
        daily.attrs["source32"]["symbol"] = "OTHER"
        self.assertIsNone(calc(rec)[STOCK_FLOW]["flow"]["score"])
        daily.attrs["source32"]["symbol"] = rec["etf"]
        daily["Ending AUM"] = 0
        self.assertIsNone(calc(rec)[STOCK_FLOW]["flow"]["score"])

    def test_snapshot_and_capture_isolation(self):
        rec=record32()
        with scratch() as folder:
            before=analytics.compute_etf_score(**rec,config=OLD)
            save_snapshot(folder,"FUND",before,captured_at=CUT)
            path=folder/str(DAY)/"v3.2"/"FUND-1Y.json"
            original=path.read_bytes()
            result=calc(rec)
            for expected in (True,False):
                self.assertEqual(save_snapshot(folder,"FUND",result,captured_at=CUT),expected)
                self.assertEqual(store_capture(folder,"FUND",result,rec["evidence31"],["FUND"],captured_at=CUT),expected)
            snapshot=next((folder/str(DAY)/STOCK_FLOW).rglob("*.json"))
            saved=json.loads(snapshot.read_bytes())
            self.assertEqual(saved["version"],STOCK_FLOW)
            self.assertEqual(saved["insider_periods"],result[STOCK_FLOW]["insider_periods"])
            self.assertEqual(saved["versions"][STOCK_FLOW]["components"],result["components"].to_dict("records"))
            manifest=json.loads(next((folder/"evidence321").rglob("FUND.json")).read_bytes())
            self.assertEqual(manifest["insider_key"],saved["evidence_key"])
            self.assertEqual(manifest["version"],STOCK_FLOW)
            rec["evidence31"]["sec32"]["ISSUER"]["records"][0]["non_deriv_trades"][0]["amount"]="200"
            changed=calc(rec)
            self.assertNotEqual(changed[STOCK_FLOW]["evidence_key"],saved["evidence_key"])
            self.assertTrue(save_snapshot(folder,"FUND",changed,captured_at=CUT))
            self.assertTrue(store_capture(folder,"FUND",changed,rec["evidence31"],["FUND"],captured_at=CUT))
            self.assertEqual(original,path.read_bytes())

    def test_quarterly_observation_is_independent_of_chart_period(self):
        rec=record32()
        first=calc(rec)
        for period in ("1Y","3Y","10Y"):
            rec["period"]=period
            result=calc(rec)
            self.assertEqual(result[STOCK_FLOW]["insiders"],first[STOCK_FLOW]["insiders"])
            self.assertEqual(result[STOCK_FLOW]["insider_periods"], {
                "Score observation quarter":"2026Q4",
                "Insider prior start":"2026-06-19","Insider prior end":"2026-09-16",
                "Insider recent start":"2026-09-17","Insider recent end":"2026-12-15"})

    def test_workbook_clipboard_and_display(self):
        rec=record32()
        rec["holdings_df"].attrs["quarterly_growth"] = {
            "ISSUER":{"end":"2026-09-30", "prior":"2025-09-30", "Revenue":.15}}
        result=calc(rec)
        view=etf_score_section(result,stocks={})
        rows=next(t.data for t in view.children if getattr(t,"id","")=="etf-score-table")
        export=latest_report_row(rec["activity_df"],rec["flows"],result,rec["holdings_df"],etf=rec["etf"])
        full, body = report_copy_controls(export, None).children[1].children
        header, values = full.content.splitlines()
        self.assertEqual(body.content, values + "\n")
        summary = dict(zip(header.split("\t"), values.split("\t"), strict=True))
        self.assertEqual(len(summary), 30)
        self.assertEqual(list(summary), [
            "ETF", "Report Date", "Annualized Volatility 3M %", "Distance From 200D MA %",
            "AUM USD", "Top Ten Concentration %", "Composite Score",
            "Holdings Quality Score", "Insider Flow Score", "Expense Ratio %",
            "Risk-Adj. Return Score", "Positive Net Flow Weeks (12W)", "Liquidity Score", "Effective Coverage %",
            "Holdings Quality Coverage %", "Insider Flow Coverage %", "Return 1M %", "Return 3M %",
            "Return 1Y %", "Weighted Revenue Growth %", "Weighted Net Income Growth %",
            "Excess Return vs SPY 1M %", "Excess Return vs SPY 3M %",
            "Drawdown From 52W High %", "Dollar Volume Change %", "Turnover Change (pp)",
            "Net Flow Acceleration (pp)", "Net Flow (1M) USD",
            "Net Flow (1M) % of Beginning AUM", "Net Flow (3M) % of Beginning AUM"])
        self.assertEqual(summary["Report Date"], "2026-12-15")
        self.assertEqual(summary["Weighted Revenue Growth %"], "15.0000")
        self.assertEqual(summary["Weighted Net Income Growth %"], "")
        self.assertEqual(summary["Annualized Volatility 3M %"], "0.0000")
        self.assertEqual(summary["Distance From 200D MA %"], "")  # Only 80 sessions.
        self.assertEqual(summary["AUM USD"], "1000000000.00")
        self.assertEqual(summary["Insider Flow Coverage %"], "40.0000")
        self.assertEqual(summary["Net Flow Acceleration (pp)"], "0.0000")
        self.assertEqual(summary["Net Flow (1M) % of Beginning AUM"], "0.0000")
        self.assertEqual(summary["Net Flow (3M) % of Beginning AUM"], "0.0000")
        self.assertEqual(summary["Net Flow (1M) USD"], "0.00")
        self.assertEqual(summary["Positive Net Flow Weeks (12W)"], "0")
        self.assertEqual(summary["Expense Ratio %"], "0.6500")
        self.assertEqual(summary["Top Ten Concentration %"], "40.0000")
        self.assertNotIn("Insider evidence key", summary)
        for part in rows:
            if part["Component"] in ("Expense Ratio", "Return Trend", "Net Flows"):
                continue
            score = part["Score"]
            self.assertEqual(summary[part["Component"]+" Score"], "" if score is None else f"{score:.4f}")
        chart=dict(prices_json=rec["returns_df"].to_json(orient="split",date_format="iso"),
                   holdings_json=rec["holdings_df"].to_json(orient="records"),factor_json="[]",
                   tickers=[rec["etf"]],etf_scores=export)
        book=load_workbook(BytesIO(b64decode(app.export_excel(1,chart,"daily")["content"])),read_only=True)
        values=book.active.values
        cells=dict(zip(next(values),next(values)))
        book.close()
        self.assertEqual(cells["Score Version"],STOCK_FLOW)
        self.assertEqual(cells["Prices Through"], "2026-12-15")
        self.assertEqual(cells["Flows Through"], "2026-12-15")
        self.assertEqual(cells["Revenue Growth Quarter Ends YoY"], "ISSUER 2026-09-30 vs 2025-09-30")
        for field,value in result[STOCK_FLOW]["insider_periods"].items():
            self.assertEqual(cells[field],value)
            self.assertEqual(export[field],value)
        self.assertEqual(cells["Insider evidence key"],result[STOCK_FLOW]["evidence_key"])
        self.assertIn("Weighted reported insider activity over 180 days",cells["Score notes · Insider Flow"])
        for row in rows:
            self.assertEqual(cells["Score notes · "+row["Component"]],row["Notes"])
            self.assertEqual(cells[STOCK_FLOW+" "+row["Component"]+" Score"],row["Score"])

    def test_model_prices_use_identical_calendar_endpoints_and_no_future_high(self):
        days = sessions("2025-12-15","2026-12-16")
        market = pd.DataFrame({"Close":90., "High":100., "Adj Close":100.},index=days)
        spy = pd.Series(100.,index=days)
        market.loc["2026-12-15","Adj Close"] = 110.
        market.loc["2026-12-16"] = 999.
        market.loc["2026-09-15","Adj Close"] = 125.
        spy.loc["2026-12-15"] = 105.
        # November 15 was a Sunday, so both series must use the Friday close.
        spy.loc["2026-11-13"] = 120.
        values = report_price_metrics(market,spy,DAY)
        self.assertEqual(values["Prices Through"],str(DAY))
        self.assertAlmostEqual(values["Return 1M %"],.10)
        self.assertAlmostEqual(values["Return 3M %"],-.12)
        self.assertAlmostEqual(values["Return 6M %"],.10)
        self.assertAlmostEqual(values["Return 1Y %"],.10)
        self.assertAlmostEqual(values["Excess Return vs SPY 1M %"],.225)
        self.assertAlmostEqual(values["Excess Return vs SPY 3M %"],-.17)
        self.assertAlmostEqual(values["Drawdown From 52W High %"],-.10)
        market.loc["2026-06-15","High"] = None
        values = report_price_metrics(market,spy.iloc[:-2],DAY)
        self.assertNotIn("Excess Return vs SPY 1M %", values)
        self.assertNotIn("Drawdown From 52W High %", values)
        self.assertAlmostEqual(values["Return 1M %"],.10)

    def test_report_uses_quarterly_yoy_with_independent_coverage(self):
        rec = record32()
        rec["holdings_df"] = pd.DataFrame({"Ticker":["A","B","C","D"],"Portfolio Weight":[.3,.1,.2,.1]})
        before = calc(rec)
        annual_only = latest_report_row(rec["activity_df"],rec["flows"],before,rec["holdings_df"],etf=rec["etf"])
        self.assertIsNone(annual_only["Weighted Revenue Growth %"])
        rec["holdings_df"].attrs["quarterly_growth"] = {
            "A":{"end":"2026-09-30","prior":"2025-09-30","Revenue":.2,"Net Income":-.5},
            "B":{"end":"2026-08-31","prior":"2025-08-31","Revenue":-.2},
            "C":{"end":"2026-07-31","prior":"2025-07-31","Revenue":float("inf"),"Net Income":1.},
            "D":{"end":"2026-12-31","prior":"2025-12-31","Revenue":9.,"Net Income":9.},
        }
        result = calc(rec)
        export = latest_report_row(rec["activity_df"],rec["flows"],result,rec["holdings_df"],etf=rec["etf"])
        metrics = result[STOCK_FLOW]["metrics"].set_index("Metric")
        self.assertAlmostEqual(metrics.at["Revenue Growth","Observed score"], 6.25)
        self.assertAlmostEqual(metrics.at["Income Growth","Observed score"], 4.)
        self.assertAlmostEqual(metrics.at["Revenue Growth","Portfolio coverage"], .4)
        self.assertAlmostEqual(metrics.at["Income Growth","Portfolio coverage"], .5)
        self.assertAlmostEqual(export["Composite Score"] - annual_only["Composite Score"], .016)
        self.assertNotEqual(result[STOCK_FLOW]["evidence_key"], before[STOCK_FLOW]["evidence_key"])
        self.assertIn("Quarterly YoY · Revenue +10.00% (2/4) · Net Income +10.00% (2/4) · Quarter ends Jul–Sep 2026",
                      export["Score notes · Holdings Quality"])
        self.assertAlmostEqual(export["Revenue Growth Asset Coverage %"],.4)
        self.assertAlmostEqual(export["Net Income Growth Asset Coverage %"],.5)
        self.assertAlmostEqual(export["Weighted Revenue Growth %"],.1)
        self.assertAlmostEqual(export["Weighted Net Income Growth %"],.1)
        full = report_copy_controls(export,None).children[1].children[0].content
        self.assertEqual(full.splitlines()[1].split("\t")[19:21],["10.0000","10.0000"])

    def test_growth_policy_replay_and_missing_quarters(self):
        rec = record32()
        rec["evidence31"]["qualified"] = True
        annual = analytics.compute_etf_score(**rec,config=ScoreConfig(version=STOCK_FLOW, legacy_growth=True))
        current = calc(rec)
        self.assertNotEqual(current["config_hash"], annual["config_hash"])
        self.assertEqual(annual[STOCK_FLOW]["metrics"].set_index("Metric").at["Revenue Growth","Observed score"],8.)
        self.assertIsNone(current[STOCK_FLOW]["metrics"].set_index("Metric").at["Revenue Growth","Observed score"])
        for bad in ({"retrieved":"2026-12-16T10:00:00Z"}, {"prior":"2026-06-30"}, {"prior":"invalid"}):
            rec["holdings_df"].attrs["quarterly_growth"] = {
                "ISSUER":dict({"end":"2026-09-30","prior":"2025-09-30","Revenue":.2}, **bad)}
            self.assertEqual(calc(rec)["composite"],current["composite"])
        rec["holdings_df"].attrs["quarterly_growth"] = {
            "ISSUER":{"end":"2026-09-30","prior":"2025-09-30","Revenue":0.}}
        flat = calc(rec)
        self.assertEqual(flat[STOCK_FLOW]["metrics"].set_index("Metric").at["Revenue Growth","Observed score"],5.)
        self.assertAlmostEqual(flat["effective_coverage"]-current["effective_coverage"], .32*.2*.4)
        self.assertEqual(flat["versions"]["v3.1"]["composite"],annual["versions"]["v3.1"]["composite"])

    def test_positive_flow_weeks(self):
        days = sessions("2026-09-28", "2026-12-28")
        data = pd.DataFrame({"Net Flows":0.}, index=days)
        data.loc["2026-09-28", "Net Flows"] = 1.
        data.loc["2026-12-25", "Net Flows"] = 0.
        data.sort_index(inplace=True)
        data.loc["2026-10-05":"2026-10-06", "Net Flows"] = [5.,-5.]
        data.loc["2026-10-12":"2026-10-13", "Net Flows"] = [5.,-7.]
        data.loc["2026-12-21", "Net Flows"] = 10.
        data.loc["2026-12-24", "Net Flows"] = 10.
        data.loc["2026-12-28", "Net Flows"] = 1000.
        # Wednesday excludes the current week. Thursday completes it before Christmas.
        self.assertEqual(positive_flow_weeks(data,pd.Timestamp("2026-12-23")),1)
        data.loc["2026-09-28", "Net Flows"] = 0.
        self.assertEqual(positive_flow_weeks(data,pd.Timestamp("2026-12-24")),1)
        self.assertEqual(positive_flow_weeks(data,days[-1]),1)
        data = data.reindex(days)
        data["Net Flows"] = 1.
        self.assertEqual(positive_flow_weeks(data,days[-1]),12)
        self.assertIsNone(positive_flow_weeks(data.drop(pd.Timestamp("2026-12-03")),days[-1]))

    def test_three_month_risk_and_200_session_distance(self):
        from statistics import stdev
        from math import sqrt
        days = sessions("2025-12-15","2026-12-16")
        market = pd.DataFrame({"Close":100., "Adj Close":50.},index=days)
        market.loc["2026-09-15","Adj Close"] = 40.
        market.loc["2026-12-15",["Close","Adj Close"]] = [90.,45.]
        market.loc["2026-12-16"] = 999.
        market.iloc[-202, 0] = 999.  # Before the 200-session window.
        vol, distance = "Annualized Volatility 3M %", "Distance From 200D MA %"
        result = report_price_metrics(market,None,DAY)
        count = len(sessions("2026-09-15",DAY)) - 1
        self.assertAlmostEqual(result[vol],stdev([.25,-.10]+[0.]*(count-2))*sqrt(252))
        self.assertAlmostEqual(result[distance],90/99.95-1)
        market.loc["2026-11-13","Adj Close"] = None
        missing = report_price_metrics(market,None,DAY)
        self.assertNotIn(vol,missing)
        self.assertEqual(missing[distance],result[distance])
        market.loc["2026-11-13","Close"] = None
        self.assertNotIn(distance,report_price_metrics(market,None,DAY))

    def test_model_activity_requires_adjacent_complete_quarters(self):
        activity = pd.DataFrame({"Quarter":["2026Q2","2026Q3"],"Complete":[True,True],
                                 "Avg Daily Dollar Volume":[100.,125.],
                                 "Avg Daily Turnover % of AUM":[2.,1.5]})
        self.assertEqual(report_activity_changes(activity),
                         {"Dollar Volume Change %":.25,"Turnover Change (pp)":-.5})
        activity.at[0,"Complete"] = False
        self.assertFalse(report_activity_changes(activity))
        activity.at[0,"Complete"] = True
        activity.at[0,"Quarter"] = "2026Q1"
        self.assertFalse(report_activity_changes(activity))

    def test_registered_callback_selects_stock_flow(self):
        class Clock(pd.Timestamp):
            @classmethod
            def now(cls,tz=None):
                return pd.Timestamp(CUT).tz_convert(tz)

        rec=record32()
        data=rec["evidence31"]
        symbol="FUND-1"
        market=data["market32"]
        market.attrs["source32"]["symbol"]=symbol
        display=pd.DataFrame({"Ticker":["ISSUER"],"Portfolio Weight":[.4],"Total Shares":[1e6]})
        factors=pd.DataFrame({"Ticker":["ISSUER"]})
        factors.attrs["sources31"]={"ISSUER":ISSUER}
        prices=rec["returns_df"].rename(columns={"Fund-1":symbol})
        client=app.server.test_client()
        self.assertEqual(client.get("/_dash-layout").status_code,200)
        name=next(k for k in app.app.callback_map if "combined-chart-output.children" in k)
        cb=app.app.callback_map[name]
        values={"load-button":1,"time-period":"1Y","cum-method":"cumprod","corr-frequency-dropdown":"Daily",
                "etf-input":symbol,"stock-list-input":"","ui-state":None,"use-v321":True}
        payload=dict(output=name,outputs=[dict(id=o.component_id,property=o.component_property) for o in cb["output"]],
                     changedPropIds=["load-button.n_clicks"])
        for k in ("inputs","state"):
            payload[k]=[dict(item,value=values[item["id"]]) for item in cb[k]]
        with patch.dict(os.environ,{},clear=True), patch("data.market32.yahoo_market",return_value=market), \
             patch.object(app,"pd",wraps=pd) as pandas, patch.multiple(
                 app,SCORING=ScoreConfig(version="v3.1"),now=lambda:KNOWN,
                 validate_and_classify_ticker=lambda _:(True,True),
                 yahoo_top_ten=lambda _:pd.DataFrame({"Holding Percent":[.4]},index=["ISSUER"]),
                 get_top_holdings_with_performance=lambda *a,**kw:(display.copy(),[]),
                 get_fund_flows=lambda _:None, get_daily_returns=lambda *_:(prices,[]),
                 get_daily_prices=lambda *_:prices,get_expense_ratio=lambda _:.004,
                 run_factor_model=lambda _:factors,refresh_company_tickers=lambda:True,load_cik_key=lambda _:CIK,
                 collect=lambda *args:data["sec32"]["ISSUER"],cached_chart_filings=lambda _:[],
                 fetch_yoy_financials=lambda _:None):
            pandas.Timestamp=Clock
            resp=client.post("/_dash-update-component",json=payload)
        self.assertEqual(resp.status_code,200,resp.data[:500])
        scores=resp.get_json()["response"]["chart-data-store"]["data"]["etf_scores"]
        self.assertEqual(scores["Score Version"],STOCK_FLOW)
        self.assertAlmostEqual(scores["Insider Flow"],6.12)
        self.assertEqual(scores["v3.2.1 Liquidity Reliability"],.6)
