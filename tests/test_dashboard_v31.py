"""Offline dashboard and export checks against the original December 19 capture."""
import csv
import os
import unittest
from base64 import b64decode
from dataclasses import replace
from io import BytesIO, StringIO
from math import fsum
from unittest.mock import patch

import pandas as pd
from openpyxl import load_workbook

import app
from components.clipboard import latest_report_row
from components.score_view import selected_score
from components.score_notes import component_notes, quality_points, score_snapshot
from components.ui_layout import etf_score_section, fund_flow_section
from data.analytics import compute_etf_score, score_funds
from data.scoring import FORMULAS, V3, ScoreConfig, composite
from tests.test_versioned_scoring import snapshot
from validation.records import real_inputs
from validation.records31 import CAPTURE, DAY, ROOT, daily, load, new_data, population


CONFIG = ScoreConfig(version="v3.1")


def report(record, scores):
    return latest_report_row(record["activity_df"], record["flows"], scores,
                             record["holdings_df"], etf=record["etf"])


def dashboard_response(record, scores, previous=None):
    data = dashboard_outputs(record, scores, previous)
    return data["combined-chart-output"]["children"]["props"]["children"], data["chart-data-store"]["data"]


def dashboard_outputs(record, scores, previous=None, *, filings=None, cache=None):
    """Drive the registered Dash callback with a frozen result and no provider calls."""
    client = app.server.test_client()
    assert client.get("/_dash-layout").status_code == 200
    name = next(k for k in app.app.callback_map if "combined-chart-output.children" in k)
    callback = app.app.callback_map[name]
    holdings = record["holdings_df"].assign(**{"Total Shares": 100})
    inputs = {"load-button": 1, "time-period": "3Y", "cum-method": "cumprod", "ui-state": previous,
              "corr-frequency-dropdown": "daily", "etf-input": record["etf"], "stock-list-input": "", "use-v321": False}
    payload = dict(output=name, outputs=[dict(id=o.component_id, property=o.component_property)
                                        for o in callback["output"]], changedPropIds=["load-button.n_clicks"])
    for key in ("inputs", "state"):
        payload[key] = [dict(item, value=inputs[item["id"]]) for item in callback[key]]
    with patch.dict(os.environ, {"ETF_SNAPSHOT_DIR": "", "ETF_FILING_WINDOWS": ""}), patch.multiple(
        app, SCORING=CONFIG, validate_and_classify_ticker=lambda _: (True, True),
        get_top_holdings=lambda _: holdings.Ticker.tolist(),
        get_top_holdings_with_performance=lambda *_: (holdings, []),
        get_etf_trading_activity=lambda _: record["activity_df"],
        get_daily_returns=lambda *_: (record["returns_df"], []),
        get_daily_prices=lambda *_: record["returns_df"],
        get_expense_ratio=lambda _: record["expense_ratio"],
        run_factor_model=lambda _: record["factor_df"],
        refresh_company_tickers=lambda: filings is not None, get_fund_flows=lambda _: record["flows"],
        get_insider_trades=lambda tick: (tick, filings.get(tick)),
        cached_chart_filings=lambda tick: (cache or {}).get(tick, []),
        supplemental_inputs=lambda *_: {}, compute_etf_score=lambda *a, **kw: scores,
    ):
        response = client.post("/_dash-update-component", json=payload)
    assert response.status_code == 200, response.data[:500]
    return response.get_json()["response"]


def top_holdings():
    """Replay the original top feed and quote data without loading SEC or optional files."""
    funds = load(CAPTURE / "funds.json.gz")
    names = load(CAPTURE / "names.json.gz")
    needed = {h["Ticker"] for f in funds for h in f["holdings"]}
    issuers = {t: load(CAPTURE / f"issuer-{i}.json.gz") for i, t in enumerate(names) if t in needed}
    quotes = {t: {"Trailing PE": src.get("trailingPE"), "Forward PE": src.get("forwardPE"),
                  "shares": src.get("sharesOutstanding")} for t, src in issuers.items()}
    raw = dict(funds=funds, issuers=quotes, rates={})
    extra = dict(reference=[], rates={}, filings={}, counts={})
    cutoff = load(CAPTURE / "cutoff.json.gz")["cutoff"]
    for fund, (record, _) in zip(funds, real_inputs(DAY, raw, extra)):
        inputs = {t: issuers[t] for t in record["holdings_df"].Ticker if t in issuers}
        record.update(risk_free_history=None, reference=None, stocks={}, financial_growth_loader=None,
                      evidence31=dict(cutoff=cutoff, daily=daily(fund), issuers=inputs))
        yield record


class DashboardSelection(unittest.TestCase):
    def test_environment(self):
        self.assertEqual(ScoreConfig().version, "v1")
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(app.dashboard_score_config(), ScoreConfig(version="v3.2.1"))
            os.environ["ETF_SCORE_PARAMETERS"] = '{"flow_variant":"levels_score","factor_multiplier":12}'
            for version in FORMULAS:
                os.environ["ETF_SCORE_VERSION"] = version
                selected = "v3.2.1" if version=="v3.2" else version
                self.assertEqual(app.dashboard_score_config(),
                                 ScoreConfig(version=selected, flow_variant="levels_score", factor_multiplier=12))
            os.environ["ETF_SCORE_VERSION"] = "invalid"
            with self.assertRaisesRegex(ValueError, "unknown_version"):
                app.dashboard_score_config()
            os.environ["ETF_SCORE_VERSION"] = "v1"
            os.environ["ETF_SCORE_PARAMETERS"] = '{"review_threshold":1.01}'
            with self.assertRaisesRegex(ValueError, "invalid_scoring_config"):
                app.dashboard_score_config()

    def test_review_uses_unrounded_coverage(self):
        record = snapshot()
        scores = compute_etf_score(**record, config=CONFIG)
        for coverage, expected in ((.79999, True), (.80, False)):
            model = composite(dict.fromkeys(V3, 8.), dict.fromkeys(V3, coverage), config=CONFIG)
            model.update(attainable_coverage=1., evidence_state="Review" if expected else "Sufficient coverage")
            scores["versions"]["v3.1"] = model
            row = report(record, scores)
            self.assertEqual(row["Review Coverage"], expected)
            self.assertAlmostEqual(row["Effective Coverage"], coverage, places=14)
            panel = str(etf_score_section(scores).children[0])
            self.assertIn(f"Effective coverage {coverage:.3%}", panel)
            self.assertIn(model["evidence_state"], panel)

    def test_same_etf_change_attribution_is_display_only(self):
        record = snapshot()
        record["etf"] = "FUND-1"
        record["returns_df"] = record["returns_df"].rename(columns={"Fund-1": "FUND-1"})
        record["evidence31"] = {"qualified": True}
        first = compute_etf_score(**record, config=CONFIG)
        prior = score_snapshot(selected_score(first), record["etf"])
        record.update(expense_ratio=.003, financial_growth_loader=lambda _: pd.DataFrame({"Revenue": [-8.]}))
        current = compute_etf_score(**record, config=CONFIG)
        children, chart = dashboard_response(record, current, {"score": prior})
        panel = children[1]
        children = panel["props"]["children"]
        tables = {item["props"].get("id"): item["props"].get("data")
                  for item in [*children, *children[-1]["props"]["children"]] if item}
        delta = current["composite"] - first["composite"]
        self.assertIn(f"{delta:+.4f} points vs last load", str(panel))
        self.assertAlmostEqual(fsum(row["Δ vs last load"] for row in tables["etf-score-table"]), delta)
        growth = next(row for row in tables["etf-metric-score-table"] if row["Metric"] == "Revenue Growth")
        self.assertLess(growth["Δ vs last load"], 0)
        self.assertEqual(chart["etf_scores"]["Composite Score"], current["composite"])
        for mismatch in ({"ticker": "OTHER"}, {"config": "different"}):
            panel = dashboard_response(record, current, {"score": {**prior, **mismatch}})[0][1]
            self.assertNotIn("Δ vs last load", str(panel))
            self.assertIn("points vs Measured v1", str(panel))

    def test_zero_coverage_and_missing_daily_evidence(self):
        record = snapshot()  # Valid legacy flow windows must not leak into v3.1.
        record.update(holdings_df=pd.DataFrame(), returns_df=pd.DataFrame(),
                      expense_ratio=None, liquidity_history=None)
        scores = compute_etf_score(**record, config=CONFIG)
        view = selected_score(scores, record["flows"])
        self.assertIsNotNone(scores["flow"]["score"])
        self.assertIn("Unavailable", str(etf_score_section(view).children[0]))
        self.assertIn("Missing", str(fund_flow_section(record["etf"], view)))
        row = report(record, scores)
        self.assertEqual(row["Effective Coverage"], 0.)
        for field in ("Composite Score", "Observed Composite", "Quality Completeness (q/T)",
                      "Flow score", "Net Flow (1M) USD", "Inflow (1M) % of Beginning AUM"):
            self.assertIsNone(row[field])
        self.assertEqual((row["Flow reliability"], row["Flow contribution"]), (0., 0.))
        self.assertEqual(row["Flow Reason (1M)"], "missing_daily_evidence")


@unittest.skipUnless(CAPTURE.is_dir(), "Requires the local v3.1 capture")
class CaptureB(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records = {r["etf"]: r for r, _ in population("B", new_data())}
        cls.results = {t: compute_etf_score(**r, config=CONFIG) for t, r in cls.records.items()}

    @unittest.skipUnless((ROOT.parent / "outputs/etf-v31").is_dir(), "Requires local v3.1 exports")
    def test_frozen_composites_and_components(self):
        def baseline(name, index):
            df = pd.read_csv(ROOT.parent / "outputs/etf-v31" / f"ETF_{name}_COMPARISON_V31.csv", float_precision="round_trip")
            return df[df.Run == "B"].set_index(index)

        funds = baseline("SCORE", "ETF")
        parts = baseline("COMPONENT", ["ETF", "Model", "Component"]).sort_index()
        self.assertEqual(set(funds.index), set(self.results))
        self.assertEqual(len(funds), 15)
        for ticker, scores in self.results.items():
            model = selected_score(scores).model
            with self.subTest(etf=ticker):
                for key, col in (("composite", "v3.1 Score"), ("effective_coverage", "v3.1 Coverage"),
                                 ("observed_composite", "Observed"), ("attainable_coverage", "v3.1 Ceiling")):
                    self.assertAlmostEqual(model[key], funds.at[ticker, col], places=12)
                self.assertEqual(model["evidence_state"], funds.at[ticker, "State"])
                self.assertTrue(model["review"])
                self.assertEqual(model["composite"], 5 + fsum(model["components"]["Contribution"]))
                self.assertEqual(set(model["components"]["Component"]), set(V3))
                for part in model["components"].to_dict("records"):
                    expected = parts.loc[ticker, "v3.1", part["Component"]]
                    for field, col in (("Observed score", "Observed"), ("Score", "Adjusted"),
                                       ("Reliability", "Reliability"), ("Contribution", "Contribution"),
                                       ("Coefficient", "Coefficient")):
                        if pd.isna(expected[col]):
                            self.assertIsNone(part[field])
                        else:
                            self.assertAlmostEqual(part[field], expected[col], places=12)

    def test_independent_funds(self):
        batch = [self.records[t].copy() for t in ("SOXX", "CIBR", "QTUM", "ORBX")]
        reference = batch[0]["reference"]
        for record in batch:
            record.pop("reference")
        for sequence in (batch, batch[::-1]):
            results = score_funds(sequence, config=CONFIG, reference=reference)
            for ticker, day in results:
                for field in ("composite", "effective_coverage"):
                    self.assertEqual(results[ticker, day][field], self.results[ticker][field])

    def test_rendered_panel_copy_and_download(self):
        for ticker in ("SOXX", "CIBR", "ORBX", "QTUM"):
            with self.subTest(etf=ticker):
                scores = self.results[ticker]
                model = scores["versions"]["v3.1"]
                detail = scores["v3.1"]
                children, chart = dashboard_response(self.records[ticker], scores)
                controls, panel, cards = children[:3]
                for label in ("Provisional · v3.1", "Original v1", "Measured v1", "Experimental v2",
                              "Experimental v3", "Experimental v3.1", f"{model['composite']:.2f}",
                              f"Observed {model['observed_composite']:.2f}", f"{model['effective_coverage']:.3%}",
                              f"Window return {detail['history']['total_return']:+.2%}",
                              f"Ideal attainable ceiling {model['attainable_coverage']:.2%}", model["evidence_state"]):
                    self.assertIn(label, str(panel))
                table = next(item["props"] for item in panel["props"]["children"]
                             if item["props"].get("id") == "etf-score-table")
                view = selected_score(scores)
                notes = component_notes(view)
                expected = model["components"].to_dict("records")
                v1 = scores["versions"]["v1"]["components"].set_index("Component")["Contribution"]
                self.assertEqual(table["data"], [
                    {**r, "Notes": notes[r["Component"]],
                     "Δ vs Measured v1": r["Contribution"] - v1.get(r["Component"], 0.)}
                    for r in expected])
                self.assertTrue(all(r["Notes"] for r in table["data"]))
                self.assertIn("points vs Measured v1", str(panel))
                self.assertIn("Maximum drawdown", notes["Risk-Adj. Return"])
                self.assertIn("Annual fee", notes["Expense Ratio"])
                self.assertIn("issuers scored", notes["Insider Flow"])
                if ticker == "SOXX":
                    self.assertIn("16.48%", str(cards))
                    self.assertIn("Flow score 9.71/10", str(cards))
                copies = controls["props"]["children"][1]["props"]["children"]
                full, body = [item["props"]["content"] for item in copies]
                self.assertEqual(full.partition("\n")[2], body)
                copied, = csv.DictReader(StringIO(full), delimiter="\t")
                download = app.export_excel(1, chart, "daily")
                book = load_workbook(BytesIO(b64decode(download["content"])), read_only=True)
                rows = book.active.values
                headers = next(rows)
                cells = dict(zip(headers, next(rows)))
                self.assertIsNone(next(rows)[headers.index("Composite Score")])
                book.close()
                self.assertEqual(cells["Score Version"], "v3.1")
                self.assertEqual(cells["Score Cutoff"], detail["cutoff"])
                self.assertEqual(cells["Scored Period"], "1Y")
                self.assertEqual(cells["Requested Period"], "3Y")
                self.assertEqual(cells["Score notes · Return Trend"], notes["Return Trend"])
                self.assertEqual(cells["Score notes · Insider Flow"], notes["Insider Flow"])
                self.assertEqual(len(copied), 30)
                self.assertIn("Positive Net Flow Weeks (12W)", copied)
                self.assertNotIn("Score notes · Insider Flow", copied)
                self.assertEqual(copied["Composite Score"], f"{model['composite']:.4f}")
                self.assertEqual(copied["Effective Coverage %"], f"{100*model['effective_coverage']:.4f}")
                for m in (1,3):
                    pct = detail["flow"][f"r{m}_pct"]
                    self.assertEqual(copied[f"Net Flow ({m}M) % of Beginning AUM"],
                                     "" if pct is None else f"{pct:.4f}")
                for key, source in (("Expense Ratio %","Expense Ratio %"),
                                    ("Top Ten Concentration %","Top Ten Concentration")):
                    value = cells[source]
                    self.assertEqual(copied[key], "" if value is None else f"{100*value:.4f}")
                for part in expected:
                    if part["Component"] in ("Expense Ratio", "Return Trend", "Net Flows"):
                        continue
                    key = part["Component"] + " Score"
                    self.assertEqual(copied[key], "" if part["Score"] is None else f"{part['Score']:.4f}")
                self.assertAlmostEqual(fsum(quality_points(view).values()),
                                       cells["v3.1 Holdings Quality Contribution"], places=12)
                net = model["components"].set_index("Component").loc["Net Flows"]
                pct = detail["flow"]["r1_pct"]
                q = detail["quality"]["metric_weighted_coverage"]
                weight = detail["quality"]["constituent_weight"]
                for field, value in {
                    "Composite Score": model["composite"], "Observed Composite": model["observed_composite"],
                    "Effective Coverage": model["effective_coverage"], "Attainable Coverage": model["attainable_coverage"],
                    "Holdings Quality Coverage %": q, "Disclosed Holdings Weight (T)": weight,
                    "Quality Completeness (q/T)": q / weight, "Returns total_return": detail["history"]["total_return"],
                    "Chart Period Return": scores["history"]["total_return"], "Liquidity score": detail["liquidity"]["score"],
                    "ETF Activity": None, "Flow score": net["Score"], "Flow contribution": net["Contribution"],
                    "Flow reliability": net["Reliability"], "Flow r1_pct": pct,
                    "Inflow (1M) % of Beginning AUM": None if pct is None else pct / 100,
                }.items():
                    if value is None:
                        self.assertIsNone(cells[field], field)
                    else:
                        self.assertAlmostEqual(cells[field], value, places=12, msg=field)

    def test_flow_variant_and_absent_component(self):
        record = self.records["SOXX"]
        scores = compute_etf_score(**record, config=replace(CONFIG, flow_variant="levels_score"))
        flow = scores["v3.1"]["flow"]
        self.assertNotEqual(flow["levels_score"], flow["score"])
        view = selected_score(scores, record["flows"])
        self.assertEqual(report(record, view)["Flow score"], flow["levels_score"])
        self.assertIn(f"Flow score {flow['levels_score']:.2f}/10", str(fund_flow_section("SOXX", view)))
        self.assertIsNone(scores["flow"]["score"])
        with self.assertRaises(TypeError):
            view.flow["score"] = 0
        model = scores["versions"]["v3.1"]
        model["components"] = model["components"].query("Component != 'Net Flows'")
        self.assertIsNone(report(record, scores)["Flow score"])
        self.assertIn("Flow score unavailable", str(fund_flow_section("SOXX", selected_score(scores))))

    def test_verified_zero_and_quarantine(self):
        zero = report(self.records["ORBX"], self.results["ORBX"])
        self.assertEqual((zero["Flow score"], zero["Flow reliability"], zero["Flow contribution"]), (5., 1., 0.))
        self.assertEqual(zero["v3.1 Net Flows Coefficient"] * zero["Flow reliability"], .10)
        scores = self.results["CIBR"]
        row = report(self.records["CIBR"], scores)
        cards = str(fund_flow_section("CIBR", selected_score(scores)))
        self.assertEqual(cards.count("Quarantined"), 2)
        self.assertIn("Failed AUM reconciliation", cards)
        self.assertIsNone(row["Flow score"])
        self.assertEqual((row["Flow reliability"], row["Flow contribution"]), (0., 0.))
        for m in (1, 3):
            self.assertTrue(row[f"v3.1 {m}M published_ok"])
            self.assertFalse(row[f"v3.1 {m}M daily_ok"])
            self.assertEqual(row[f"Flow Reason ({m}M)"], "conflicting_evidence")
            self.assertEqual(row[f"Flow Status ({m}M)"], "Quarantined")
            self.assertIsNone(row[f"Net Flow ({m}M) USD"])
            self.assertIsNone(row[f"Beginning AUM ({m}M) USD"])
            self.assertIsNone(row[f"Inflow ({m}M) % of Beginning AUM"])
            self.assertIsNotNone(row[f"v3.1 {m}M raw unverified flow"])
        self.assertIn("Insufficient evidence at current depth", str(etf_score_section(self.results["QTUM"]).children[0]))

    def test_top_feed_without_optional_enrichment(self):
        seen = set()
        for record in top_holdings():
            ticker = record["etf"]
            seen.add(ticker)
            with self.subTest(etf=ticker):
                scores = compute_etf_score(**record, config=CONFIG)
                row = report(record, scores)
                self.assertIsNotNone(row["Composite Score"])
                self.assertIsNone(row["Liquidity score"])
                self.assertIsNone(row["Insider Flow"])
                self.assertEqual(row["Flow score"], self.results[ticker]["v3.1"]["flow"]["score"])
                self.assertEqual(row["Expense Ratio %"], self.records[ticker]["expense_ratio"])
                self.assertEqual(row["Returns total_return"], self.results[ticker]["v3.1"]["history"]["total_return"])
                self.assertLessEqual(len(record["holdings_df"]), 10)
                self.assertAlmostEqual(row["Disclosed Holdings Weight (T)"], record["holdings_df"]["Portfolio Weight"].sum())
                panel = str(etf_score_section(scores).children[0])
                for flag in ("Rate fallback", "Missing liquidity reference", "Unknown source vintages"):
                    self.assertIn(flag, panel)
                self.assertLess(row["Effective Coverage"], self.results[ticker]["effective_coverage"])
        self.assertEqual(seen, set(self.results))
