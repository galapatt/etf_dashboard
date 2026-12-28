"""Synthetic primary documents for strict cases absent from the public archive."""
from base64 import b64decode
from copy import deepcopy
from datetime import date, timedelta
from io import BytesIO
import json
import os
from pathlib import Path
from contextlib import contextmanager
from uuid import uuid4
from unittest import TestCase, skipUnless
from unittest.mock import Mock, patch

from openpyxl import load_workbook
import pandas as pd

import app
from components.clipboard import latest_report_row
from components.ui_layout import etf_score_section
from data.analytics import compute_etf_score, get_etf_trading_activity, score_funds
from data.insiders32 import collect, market32, supplements
from data.market32 import liquidity32, yahoo_market
from data.measurements import calendar
from data.prospective import store_capture
from data.scoring import ScoreConfig, V3, composite, configuration_hash
from data.sec32 import Documents, fetch
from data.snapshots import save_snapshot, supplemental_inputs
from tests.test_versioned_scoring import snapshot

CFG = ScoreConfig(version="v3.2")
DAY = date(2026, 12, 15)
KNOWN = "2026-12-15T21:30Z"
CUT = "2026-12-15T22:00Z"
CIK = "0000000001"
ACC = "0000000001-26-000001"
AMEND = "0000000001-26-000002"
VENUE = "This transaction was executed in the open market."
UNPLANNED = "This transaction was not made under a Rule 10b5-1 trading plan."
PLAN = "This transaction was effected pursuant to a Rule 10b5-1 trading plan."
VERIFIED = VENUE + " " + UNPLANNED
ISSUER = dict(quoteType="EQUITY", symbol="ISSUER", retrieved=KNOWN, split_history_complete=True, prices=[["2026-11-13", 11]],
              shares=[["2026-12-15", 1e6]], sharesOutstanding=1e6, splits={})


def transaction(code="P", age=2, amount=100, ref="F1"):
    return f"""<nonDerivativeTransaction>
      <securityTitle><value>Common Stock</value></securityTitle>
      <transactionDate><value>{DAY-timedelta(days=age)}</value></transactionDate>
      <transactionCoding><transactionCode>{code}</transactionCode><footnoteId id="{ref}"/></transactionCoding>
      <transactionAmounts><transactionShares><value>{amount}</value></transactionShares>
      <transactionPricePerShare><value>70</value></transactionPricePerShare>
      <transactionAcquiredDisposedCode><value>{'D' if code=='S' else 'A'}</value></transactionAcquiredDisposedCode>
      </transactionAmounts><ownershipNature><directOrIndirectOwnership><value>D</value></directOrIndirectOwnership>
      </ownershipNature></nonDerivativeTransaction>"""


def document(txs, note=VERIFIED, amended=False, checkbox=0):
    original = "<dateOfOriginalSubmission>2026-12-15</dateOfOriginalSubmission>" if amended else ""
    return f"""<ownershipDocument><documentType>{'4/A' if amended else '4'}</documentType>
      <periodOfReport>2026-12-13</periodOfReport>{original}<aff10b5One>{checkbox}</aff10b5One>
      <issuer><issuerCik>{CIK}</issuerCik><issuerTradingSymbol>ISSUER</issuerTradingSymbol></issuer>
      <reportingOwner><reportingOwnerId><rptOwnerCik>12</rptOwnerCik></reportingOwnerId></reportingOwner>
      <reportingOwner><reportingOwnerId><rptOwnerCik>13</rptOwnerCik></reportingOwnerId></reportingOwner>
      <nonDerivativeTable>{txs}</nonDerivativeTable>
      <footnotes><footnote id="F1">{note}</footnote><footnote id="F2">Unexplained</footnote></footnotes>
      <remarks>This amendment corrects the number of shares acquired.</remarks></ownershipDocument>""".encode()


def submissions(keys):
    rows = [("10-K", "0000000001-25-000001", "2025-01-01", "", "", "")]
    for k in keys:
        rows.append(("4/A" if k == AMEND else "4", k, str(DAY), "2026-12-15T21:15Z" if k == AMEND else
                     "2026-12-15T20:30Z", "xslF345X06/" + k + ".xml", "2026-12-13"))
    fields = ("form","accessionNumber","filingDate","acceptanceDateTime","primaryDocument","reportDate")
    return dict(cik=CIK, tickers=["ISSUER"], name="Synthetic",
                filings=dict(files=[], recent=dict(zip(fields, zip(*rows)))))


@contextmanager
def scratch():
    # Inherit the workspace ACL on Windows, as in the historical snapshot tests.
    parent = Path(__file__).resolve().parent / "__pycache__"
    folder = parent / ("review32-" + uuid4().hex)
    folder.mkdir(parents=True)
    try:
        yield folder
    finally:
        if folder.resolve().parent != parent.resolve():
            raise ValueError("unexpected_test_path")
        for item in sorted(folder.rglob("*"), reverse=True):
            if item.is_file():
                item.unlink()
            else:
                item.rmdir()
        folder.rmdir()


def synthetic(txs=None, note=VERIFIED, amendment=None, checkbox=0):
    docs = {ACC: document(txs, note, checkbox=checkbox)} if txs is not None else {}
    if amendment is not None:
        docs[AMEND] = document(amendment, amended=True)
    def get(url):
        if url.endswith(".json"):
            return json.dumps(submissions(docs)).encode(), KNOWN
        return docs[Path(url).stem], KNOWN
    with scratch() as folder:
        return collect("ISSUER", CIK, DAY, Documents(folder, getter=get))


def result(window, issuer=ISSUER, **kw):
    return market32("ISSUER", window, issuer, CUT, CFG, **kw)


class StrictFilings(TestCase):
    def test_calendar_boundaries_and_direction(self):
        for age, score in [(0,6.4),(89,6.4),(90,5.6),(179,5.6),(180,5.)]:
            with self.subTest(age=age):
                obs = result(synthetic(transaction(age=age)))
                self.assertAlmostEqual(obs["score"], score)
        obs = result(synthetic(transaction("S")))
        self.assertEqual(obs["recent_bp"], -1.)
        self.assertAlmostEqual(obs["score"], 3.6)
        self.assertEqual(result(synthetic(transaction("S",amount=500)))["score"], 0.)

    def test_identical_execution_values_two_owners_and_replayed_source(self):
        window = synthetic(transaction()*2)
        record = window["records"][0]
        self.assertEqual(len(record["owners"]), 2)
        self.assertEqual(record["non_deriv_trades"][1]["row"], 2)
        window["records"].append(deepcopy(record))
        self.assertEqual(result(window)["recent_bp"], 2.)
        window["records"][1]["non_deriv_trades"][0]["amount"] = "3"
        self.assertEqual(result(window)["reason"], "conflicting_accession")

    def test_unresolved_amendments_and_unaffected_rows(self):
        w = synthetic(transaction()+transaction("S"), amendment=transaction(amount=200))
        obs = result(w)
        self.assertEqual(obs["recent_bp"], 1)
        self.assertEqual(obs["amendments"][0]["parent"], ACC)
        self.assertEqual(obs["amendments"][0]["original_row"], 1)
        w["records"][1]["owners"] = ["9"]
        self.assertEqual(result(w)["reason"], "amendment_unresolved")
        self.assertIsNone(result(synthetic(transaction()*2, amendment=transaction()))["score"])

    def test_zero_activity_is_distinguishable(self):
        cases = [(synthetic(), "verified_empty"), (synthetic(transaction("F")), "excluded_only"),
                 (synthetic(transaction()+transaction("S")), "market"),
                 (synthetic(transaction(), PLAN), "excluded_only"),
                 (synthetic(transaction(), "Shares were purchased in a private transaction."), "excluded_only"),
                 (synthetic(transaction("S"), "Shares sold to cover tax withholding obligations."), "excluded_only")]
        for window, status in cases:
            obs = result(window)
            self.assertEqual((obs["score"], obs["status"]), (5., status))
        self.assertEqual(result(cases[2][0])["counts"]["verified_P"], 1)

    def test_venue_plan_and_failure_isolation(self):
        for note, reason in [(VENUE,"plan_unknown"),(UNPLANNED,"venue_unknown"),
                             (VERIFIED + " " + PLAN,"conflicting_plan"),
                             (VERIFIED + " Shares were purchased in a private transaction.","conflicting_venue")]:
            obs = result(synthetic(transaction(), note))
            self.assertIsNone(obs["score"])
            self.assertIn(reason, obs["reason"])
        for flag in (0,1):
            obs = result(synthetic(transaction(), VENUE, checkbox=flag))
            self.assertIsNone(obs["score"])
        self.assertIsNone(result(synthetic(transaction()+transaction(ref="F2")))["score"])
        self.assertIsNone(result(synthetic(transaction(), "No price commentary."))["score"])
        self.assertIsNone(result(synthetic(""))["score"])

    def test_explicit_tax_sale_does_not_clear_other_sales(self):
        note = "The reported sale was to cover tax withholding obligations upon the vesting of restricted stock units."
        excluded = result(synthetic(transaction("S"), note))
        self.assertEqual(excluded["counts"]["tax_withholding"], 1)
        self.assertEqual(excluded["status"], "excluded_only")
        mixed = result(synthetic(transaction("S") + transaction("S", ref="F2"), note))
        self.assertEqual(mixed["counts"]["tax_withholding"], 1)
        self.assertIsNone(mixed["score"])
        self.assertIn("venue_unknown", mixed["reason"])
        self.assertIsNone(result(synthetic(transaction("S"), note.replace("was to", "was not to")))["score"])

    def test_dated_row_supplement(self):
        window = synthetic(transaction(), UNPLANNED)
        row = dict(Accession=ACC, Row=1, Source="Synthetic row proof", Venue="open market", Available=KNOWN)
        def apply(rows):
            return result(window, overrides=supplements({"ISSUER":window},rows,CUT).get("ISSUER"))
        self.assertAlmostEqual(apply([row])["score"], 6.4)
        for wrong in (dict(Source=""),dict(Row=2),dict(Available="2026-12-15T22:05Z")):
            self.assertIsNone(apply([dict(row, **wrong)])["score"])
        self.assertIsNone(apply([row, dict(row, Venue="private")])["score"])

    def test_dates_incomplete_and_corrupt_evidence(self):
        w = synthetic(transaction())
        for field, value in [("accepted","2026-12-15T22:01Z"),("accepted","2026-12-15"),
                             ("date","2026-02-30"), ("filing_date","2026-12-16")]:
            broken = deepcopy(w)
            broken["records"][0][field] = value
            self.assertIsNone(result(broken)["score"])
        for changes in [dict(records=[]), dict(index=[]), dict(complete=False), dict(symbol="OTHER"),
                        dict(index_from="2026-12-01"), dict(through="2026-12-14")]:
            self.assertIsNone(result(dict(w, **changes))["score"])
        w["records"][0]["source"]["retrieved"] = "2026-12-15T23:00Z"
        self.assertIsNone(result(w)["score"])

    def test_share_basis_and_splits(self):
        window = synthetic(transaction(age=9))
        for changes in [dict(quoteType="ETF"),dict(sharesOutstanding=1),dict(shares=[["2025-12-15",1e6]]),
                        dict(splits={"2026-12-06":2}),dict(splits={"2026-12-15":2}),
                        dict(splits={"2026-12-11":0}),dict(splits={"bad":2}),dict(splits={"2026-12-12":True})]:
            self.assertIsNone(result(window,dict(ISSUER,**changes))["score"])
        self.assertEqual(result(window,dict(ISSUER,splits={"2024-07-15":10}))["recent_bp"],1)
        self.assertEqual(result(window,dict(ISSUER,splits={"2026-12-11":2}))["recent_bp"],2)
        self.assertEqual(result(window,dict(ISSUER,splits={"2026-12-11":.5}))["recent_bp"],.5)
        self.assertEqual(result(synthetic(transaction(age=1)),dict(ISSUER,shares=[["2026-12-09",1e6]],
                         splits={"2026-12-11":2}))["recent_bp"],.5)

    def test_older_page_missing_retry_and_cache_integrity(self):
        index = submissions([])
        page = submissions([ACC])["filings"]["recent"]
        index["filings"]["files"] = [dict(name="CIK"+CIK+"-submissions-001.json",filingTo=str(DAY),filingCount=2)]
        replies = {"older":False, "xml":False, "calls":0}
        def get(url):
            if url.endswith("001.json") and "-submissions-" in url:
                if not replies["older"]:
                    raise OSError("missing_page")
                return json.dumps(page).encode(), KNOWN
            if url.endswith(".json"):
                return json.dumps(index).encode(), KNOWN
            self.assertNotIn("xsl",url)
            replies["calls"] += 1
            if not replies["xml"]:
                raise OSError("missing_doc")
            return document(transaction()), KNOWN
        with scratch() as folder:
            store = Documents(folder,getter=get)
            def read():
                return result(collect("ISSUER",CIK,DAY,store))
            self.assertIsNone(read()["score"])
            replies["older"] = True
            self.assertIsNone(read()["score"])
            replies["xml"] = True
            self.assertAlmostEqual(read()["score"], 6.4)
            self.assertAlmostEqual(read()["score"], 6.4)
            self.assertEqual(replies["calls"],2)
            for item in Path(folder).glob("*.gz"):
                item.write_bytes(b"bad cache")
            self.assertAlmostEqual(read()["score"], 6.4)
            self.assertEqual(replies["calls"],3)
            replies["older"] = False
            self.assertIsNone(read()["score"])

    def test_sec_throttle_retries(self):
        session = Mock()
        session.get.side_effect = [Mock(status_code=429, headers={"Retry-After":"7"}),
                                   Mock(status_code=200, content=b"ok")]
        with patch("data.sec32.time.sleep") as sleep:
            self.assertEqual(fetch(session,"https://data.sec.gov/example")[0], b"ok")
            sleep.assert_any_call(7)


def record32(index=0):
    rec = snapshot(index)
    symbol = rec["etf"]
    window = synthetic(transaction())
    days = calendar().sessions_window(pd.Timestamp(DAY), -80)
    market = pd.DataFrame({"Close":100., "Volume":100000., "Adj Close":13.}, index=days)
    daily = pd.DataFrame({"Ending AUM":1e9,"Net Flows":0.,"Price Impact":0.}, index=days)
    for frame, source, units in [(market,"Yahoo","USD/shares"), (daily,"ETFdb","USD")]:
        frame.attrs["source32"] = dict(source=source, symbol=symbol, units=units, basis="split_consistent",
                                       retrieved=KNOWN, sha256="e"*64)
    rec.update(evidence31=dict(cutoff=CUT, daily=daily, market32=market, sec32={"ISSUER": window},
                               basis32={"ISSUER": ISSUER}))
    return rec


class Integration(TestCase):
    def test_preview_is_local_to_one_load(self):
        base = ScoreConfig(version="v3.1", factor_multiplier=9)
        with patch.object(app, "SCORING", base):
            self.assertEqual(app.etf_score_config(True), ScoreConfig(version="v3.2.1", factor_multiplier=9))
            self.assertEqual(app.etf_score_config(False), base)
            self.assertIs(app.etf_score_config("false"), base)
            self.assertIs(app.SCORING, base)
        with patch.object(app, "SCORING", ScoreConfig(version="v2")):
            self.assertEqual(app.etf_score_config(True).version, "v2")

    def test_registration_and_one_application(self):
        with patch.dict(os.environ, {"ETF_SCORE_VERSION":"v3.2"}, clear=True):
            # The retired dashboard slot migrates. The historical API must still replay v3.2.
            with self.assertLogs(app.app.logger, level="WARNING"):
                self.assertEqual(app.dashboard_score_config().version, "v3.2.1")
        for field in [dict(include_planned=True),dict(max_flow_lag=5),dict(review_threshold=.5),dict(volume_sessions=15)]:
            with self.assertRaises(ValueError):
                ScoreConfig(version="v3.2", **field)
        score = composite({"Insider Flow":8., "Liquidity":7.}, {"Insider Flow":.2,"Liquidity":.6}, config=CFG)
        self.assertAlmostEqual(score["effective_coverage"],.058)
        self.assertAlmostEqual(score["composite"],5.144)
        self.assertEqual(list(score["components"].Component), list(V3))
        self.assertNotEqual(configuration_hash(CFG), configuration_hash(ScoreConfig(version="v3.1")))
        real = compute_etf_score(**record32(),config=CFG)
        self.assertEqual(real["version"], "v3.2")
        self.assertEqual(real["formula"], "experimental-v3.2")
        part = real["components"].set_index("Component").loc["Insider Flow"]
        self.assertAlmostEqual(part["Score"], 5.56)
        self.assertAlmostEqual(part["Contribution"], .14*.4*1.4)

    def test_isolation_and_yahoo_only(self):
        rec = record32()
        evidence = rec["evidence31"]
        def parts():
            return compute_etf_score(**rec, config=CFG)["components"].set_index("Component")
        evidence["provider"] = {"rows":[{"Ticker":"OTHER","Portfolio Weight":.99}]}
        evidence["daily"] = None
        scored = parts()
        self.assertEqual(scored.at["Liquidity","Reliability"], .6)
        self.assertAlmostEqual(scored.at["Insider Flow","Reliability"],.4)
        market = evidence.pop("market32")
        self.assertIsNone(parts().at["Liquidity","Score"])
        self.assertAlmostEqual(parts().at["Insider Flow","Score"],5.56)
        evidence["market32"] = market
        evidence["sec32"] = {}
        self.assertEqual(parts().at["Insider Flow","Reliability"],0)
        self.assertEqual(parts().at["Liquidity","Reliability"],.6)
        rec["holdings_df"] = pd.DataFrame(columns=["Ticker","Portfolio Weight"])
        self.assertEqual(parts().at["Liquidity","Reliability"],.6)
        other = record32()
        daily = other["evidence31"]["daily"]
        evidence["daily"] = pd.concat([daily,daily.tail(1)])
        self.assertEqual(parts().at["Liquidity","Reliability"],.6)

    def test_no_replacement_or_renormalization(self):
        rec = record32()
        rec["holdings_df"] = pd.DataFrame({"Ticker":["Issuer"] + [str(i) for i in range(10)],
                                           "Portfolio Weight":[.018]+[.05]*10})
        model = compute_etf_score(**rec,config=CFG)
        self.assertAlmostEqual(model["v3.2"]["quality"]["constituent_weight"],.50)
        self.assertNotIn("ISSUER",model["v3.2"]["insiders"])

    def test_batch_order(self):
        a,b = record32(),record32(1)
        key = ("FUND-1", "2026-12-15")
        alone = score_funds([a],config=CFG)[key]
        for records in ([b,a],[a,b]):
            scored = score_funds(records,config=CFG)[key]
            self.assertEqual(scored["composite"],alone["composite"])
            pd.testing.assert_frame_equal(alone["components"],scored["components"])

    def test_daily_availability_and_session_end(self):
        evidence = record32()["evidence31"]
        m,d = evidence["market32"], evidence["daily"]
        def run(t=CUT):
            return liquidity32("Fund-1",m,d,t,"XNYS")
        self.assertEqual(run()["score"],5.)
        m.loc[m.index[-1],"Volume"] = None
        self.assertEqual(run()["reliability"],0)
        m.attrs["source32"]["retrieved"] = d.attrs["source32"]["retrieved"] = "2026-12-15T16:00Z"
        self.assertEqual(run("2026-12-15T17:00Z")["as_of"],"2026-12-14")
        self.assertEqual(run("2026-12-15T17:00Z")["reliability"],1.)
        self.assertEqual(run("2026-12-13T17:00Z")["as_of"],"2026-12-11")
        self.assertEqual(run("2026-12-13T17:00Z")["reliability"],0)
        m.attrs["source32"]["retrieved"] = d.attrs["source32"]["retrieved"] = KNOWN
        m["Volume"] = 0
        self.assertEqual(run()["adjusted"],0.)
        d.iloc[-2,0] += .02
        self.assertEqual(run()["adjusted"],2.)
        d.attrs["source32"]["symbol"] = "DIFFERENT"
        self.assertEqual(run()["reliability"],.6)
        m.attrs["source32"]["units"] = "CAD"
        self.assertIsNone(run()["score"])

    def test_daily_feed_null_vs_zero(self):
        payload = dict(meta=dict(symbol="FUND", instrumentType="ETF",currency="USD",
                                 exchangeTimezoneName="America/New_York",dataGranularity="1d"),
                       timestamp=[1797258600,1797345000],
                       indicators=dict(quote=[dict(close=[1,2],volume=[None,0])]))
        reply = Mock(content=b"synthetic")
        reply.json.return_value = {"chart":{"result":[payload]}}
        with patch("data.market32.requests.get", return_value=reply):
            args = ("FUND",pd.Timestamp("2026-12-01"),pd.Timestamp("2026-12-16"))
            values = yahoo_market(*args)
            self.assertTrue(pd.isna(values.Volume.iloc[0]))
            self.assertEqual(values.Volume.iloc[1],0.)
            for key, value in {"currency":"CAD","instrumentType":"EQUITY","symbol":"OTHER"}.items():
                with patch.dict(payload["meta"],{key:value}), self.assertRaises(ValueError):
                    yahoo_market(*args)

    def test_legacy_files_and_quarterly_failure(self):
        from tests.test_versioned_scoring import reference
        rec = record32()
        broken = pd.concat([reference(),reference()])
        self.assertEqual(compute_etf_score(**rec,config=CFG,reference=broken)["v3.2"]["liquidity"]["score"],5.)
        m = record32()["evidence31"]["market32"]
        with patch("data.market32.yahoo_market",return_value=m), \
             patch("data.analytics.quarterly_activity",side_effect=ValueError("quarter")), \
             patch.dict(os.environ,{"ETF_LIQUIDITY_REFERENCE":"missing.csv","ETF_SPREAD_HISTORY":"bad.csv"},clear=True):
            activity = get_etf_trading_activity("Fund-1",as_of=DAY,activity32=True)
            self.assertTrue(activity.empty)
            self.assertIs(activity.attrs["market32"],m)
            supplement = supplemental_inputs("Fund-1",activity,DAY,activity32=True)
            self.assertIsNone(supplement["reference"])
            self.assertEqual(len(supplement["liquidity_history"]),len(m))

    def test_export_and_reproducibility(self):
        rec = record32()
        result = compute_etf_score(**rec,config=CFG)
        table = etf_score_section(result,stocks={})
        records = next(x.data for x in table.children if getattr(x,"id","")=="etf-score-table")
        exported = latest_report_row(rec["activity_df"],rec["flows"],result,rec["holdings_df"],etf=rec["etf"])
        chart = dict(prices_json=rec["returns_df"].to_json(orient="split",date_format="iso"),
                     holdings_json=rec["holdings_df"].to_json(orient="records"),factor_json="[]",
                     tickers=[rec["etf"]],etf_scores=exported)
        workbook = load_workbook(BytesIO(b64decode(app.export_excel(1,chart,"daily")["content"])),read_only=True)
        rows = workbook.active.values
        cells = dict(zip(next(rows),next(rows)))
        workbook.close()
        self.assertEqual(cells["Score Version"],"v3.2")
        for row in records:
            key = row["Component"]
            self.assertEqual(row["Notes"],cells["Score notes · "+key])
            for field in ("Score","Contribution","Reliability","Observed score"):
                self.assertEqual(cells["v3.2 "+key+" "+field],row[field])
        with scratch() as tmp:
            self.assertTrue(save_snapshot(tmp,"FUND",result,captured_at=CUT))
            self.assertFalse(save_snapshot(tmp,"FUND",result,captured_at=CUT))
            saved = json.loads(next(Path(tmp).rglob("*.json")).read_text())
            self.assertEqual(saved["version"],"v3.2")
            self.assertEqual(saved["versions"]["v3.2"]["components"],result["components"].to_dict("records"))
            self.assertEqual(saved["liquidity"],result["v3.2"]["liquidity"])
            self.assertTrue(store_capture(tmp,"FUND",result,rec["evidence31"],["FUND"],captured_at=CUT))
            self.assertFalse(store_capture(tmp,"FUND",result,rec["evidence31"],["FUND"],captured_at=CUT))
            self.assertTrue((Path(tmp)/"evidence32"/str(DAY)/result["config_hash"]/"FUND.json").exists())

    def test_live_callback_source_failures(self):
        class Clock(pd.Timestamp):
            @classmethod
            def now(cls, tz=None):
                return pd.Timestamp(CUT).tz_convert(tz)

        rec = record32()
        symbol = "FUND-1"
        data = rec["evidence31"]
        market = data["market32"]
        market.attrs["source32"]["symbol"] = symbol
        factors = pd.DataFrame({"Ticker":["ISSUER"]})
        factors.attrs["sources31"] = {"ISSUER":ISSUER}
        display = pd.DataFrame({"Ticker":["ISSUER"], "Portfolio Weight":[.4],"Total Shares":[1e6]})
        disclosure = pd.DataFrame({"Holding Percent":[.4]}, index=["ISSUER"])
        prices = rec["returns_df"].rename(columns={"Fund-1":symbol})
        for outage in ("market", "sec", "holdings", "none", "unverified"):
            preview = False  # Explicit v3.2 replay after its dashboard slot moved to v3.2.1.
            filings = synthetic(transaction("S"), "Price range only.") if outage == "unverified" else data["sec32"]["ISSUER"]
            def fetch_market(*args):
                if outage == "market":
                    raise OSError("test outage")
                return market
            with self.subTest(outage=outage), patch.dict(os.environ, {
                    "ETF_LIQUIDITY_REFERENCE":"missing.csv", "ETF_SPREAD_HISTORY":"missing.csv",
                    "ETF_TRADE_VENUES":"missing.csv","ETF_FILING_WINDOWS":"missing.json"},clear=True), \
                 patch("data.market32.yahoo_market",side_effect=fetch_market), \
                 patch.object(app,"pd",wraps=pd) as pandas, patch.multiple(
                     app, SCORING=CFG,
                     now=lambda:KNOWN, validate_and_classify_ticker=lambda _: (True,True),
                     yahoo_top_ten=lambda _: disclosure.iloc[:0] if outage=="holdings" else disclosure,
                     get_top_holdings_with_performance=lambda *a,**kw:(display.copy(), []),
                     get_fund_flows=Mock(side_effect=OSError("ETFdb")),
                     get_daily_returns=lambda *_:(prices,[]),get_daily_prices=lambda *_:prices,
                     get_expense_ratio=lambda _: .004,run_factor_model=lambda _:factors,
                     refresh_company_tickers=lambda:outage!="sec",load_cik_key=lambda _:CIK,
                     collect=lambda *a:filings,cached_chart_filings=lambda _:[],
                     fetch_yoy_financials=lambda _:None):
                pandas.Timestamp = Clock
                output = app.update_chart(1,symbol,"","1Y","cumprod","daily",use_v321=preview)
                row = output[-1]["etf_scores"]
                self.assertEqual(row["Score Version"], "v3.2")
                self.assertEqual(row["v3.2 Liquidity Reliability"],0 if outage=="market" else .6)
                self.assertEqual(row["v3.2 Insider Flow Reliability"],.4 if outage in ("market","none") else 0)
                if outage in ("none", "unverified"):
                    panel = output[0].children[1]
                    table = next(x.data for x in panel.children if getattr(x, "id", "") == "etf-score-table")
                    parts = {entry["Component"]:entry for entry in table}
                    self.assertEqual(parts["Liquidity"]["Score"], 5.)
                    self.assertNotIn("spread", parts["Liquidity"]["Notes"])
                    self.assertEqual(parts["Insider Flow"]["Score"], row["Insider Flow"])
                    if outage == "none":
                        self.assertAlmostEqual(row["Insider Flow"], 5.56)
                    else:
                        self.assertIsNone(row["Insider Flow"])
                        self.assertIn("0 qualifying trades", parts["Insider Flow"]["Notes"])
                        self.assertIn("open-market execution unverified", parts["Insider Flow"]["Notes"])

    @skipUnless(Path("outputs/etf-v32").is_dir(), "Requires local v3.2 audit evidence")
    def test_revised_replay_hashes_and_issuer_reasons(self):
        root = Path("outputs/etf-v32")
        prior = json.loads((root / "before.json").read_text())
        for version, key in prior["hashes"].items():
            self.assertEqual(key, configuration_hash(ScoreConfig(version=version)))
        import gzip
        with gzip.open(root / "issuer_audit.json.gz") as stream:
            review = json.load(stream)
        for name in ("TXN","NVDA","AVGO","RLMD","ORA"):
            observed = market32(name,review["windows"][name],review["basis"][name],review["refresh"]["cutoff"],CFG)
            self.assertEqual(observed,review["outcomes"][name])
            self.assertEqual(observed["counts"]["verified_P"] + observed["counts"]["verified_S"],0)
        self.assertEqual(len(review["outcomes"]["NVDA"]["amendments"]),1)
        self.assertEqual(review["outcomes"]["TXN"]["counts"]["S"],9)
        self.assertNotIn("basis_unknown",review["outcomes"]["AVGO"]["reason"])
        self.assertIn("plan_unknown",review["outcomes"]["RLMD"]["reason"])
        self.assertEqual(review["outcomes"]["ORA"]["counts"]["tax_withholding"],1)

    def test_evidence_freshness_and_conflict(self):
        window = synthetic(transaction())
        for changes in (dict(split_history_complete=False),dict(split_retrieved="2026-12-15T22:01Z"),
                        dict(retrieved="2026-12-14T20:00Z"),dict(symbol="OTHER")):
            self.assertIsNone(result(window,dict(ISSUER,**changes))["score"])
        self.assertIsNone(result(synthetic(transaction(),checkbox=1))["score"])
        with scratch() as folder:
            store = Documents(folder)
            store.reconcile(CIK,{ACC:str(DAY)}, DAY-timedelta(days=179),DAY)
            with self.assertRaisesRegex(ValueError,"cached_index_conflict"):
                store.reconcile(CIK,{},DAY-timedelta(days=179),DAY)
