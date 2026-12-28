"""Offline SEC index, score eligibility and chart-activity reconciliation."""
import os
import unittest
from datetime import date, timedelta
from unittest.mock import patch

import pandas as pd

import app
from components.charts import rolling_insider_chart
from components.score_notes import insider_rows
from components.score_view import selected_score
from data.analytics import compute_etf_score, insider_totals
from data.insider_data import IndexedFilings, get_insider_trades, live_filing_window
from data.scoring import ScoreConfig
from tests.test_dashboard_v31 import dashboard_outputs
from tests.test_portfolio_coverage import walk
from tests.test_versioned_scoring import snapshot, END


class LiveInsiders(unittest.TestCase):
    def setUp(self):
        self.issuer = dict(quoteType="EQUITY", splits={}, prices=[["2026-11-15", 1.]])
        self.transaction = dict(date="12/01/2026", transaction_code="P", change="A", amount=10,
                                planned=False, market_verified=True)
        self.filing = dict(accession_number="a", date="12/01/2026", non_deriv_trades=[self.transaction])
        self.index = dict(files=[], recent=dict(
            accessionNumber=["a", "old"], form=["4", "10-K"], filingDate=["2026-12-02", "2026-01-01"],
            acceptanceDateTime=["2026-12-02T21:00Z", "2026-01-01T21:00Z"]))

    def fetch(self):
        with patch("data.insider_data.load_cik_key", return_value="1"), \
             patch("data.insider_data.load_saved_trades", return_value=[self.filing]), \
             patch("data.insider_data.safe_get_json", return_value={"filings": self.index}), \
             patch("data.insider_data.sec_get", side_effect=AssertionError("unexpected request")):
            _, records = get_insider_trades("ISSUER")
        if "retrieved" in records.index_frame.attrs:
            records.index_frame.attrs["retrieved"] = pd.Timestamp("2026-12-15T20:00Z")
        return records

    def score(self, filings):
        record = snapshot()
        record["stocks"] = {"ISSUER": filings}
        proof = live_filing_window("ISSUER", filings, self.issuer, END, 180)
        if proof:
            window, rows = proof
            record["evidence31"] = dict(filing_windows={"ISSUER": window}, indexed_filings={"ISSUER": rows})
        result = compute_etf_score(**record, config=ScoreConfig(version="v3.1"))
        return insider_rows(selected_score(result), record["stocks"])[0], result

    def test_complete_index_requires_every_form_and_no_overlapping_pages(self):
        filings = self.fetch()
        self.assertIsInstance(filings, IndexedFilings)
        self.assertIsNotNone(live_filing_window("ISSUER", filings, self.issuer, END, 180))
        for value in (list(filings), IndexedFilings([], filings.index_frame),
                      IndexedFilings([dict(self.filing, stale=True)], filings.index_frame)):
            self.assertIsNone(live_filing_window("ISSUER", value, self.issuer, END, 180))
        self.index["files"] = [{"filingTo": "2026-08-01"}]
        self.assertIsNone(live_filing_window("ISSUER", self.fetch(), self.issuer, END, 180))
        self.index["files"] = []
        self.index["recent"]["filingDate"][1] = "2026-11-01"
        self.assertIsNone(live_filing_window("ISSUER", self.fetch(), self.issuer, END, 180))

    def test_unverified_trade_stays_visible_without_scoring(self):
        self.transaction.update(planned=None, market_verified=False)
        row, scores = self.score(self.fetch())
        self.assertIsNone(row["Issuer score"])
        self.assertEqual(row["Reported net shares"], 10)
        self.assertIn("trading plan status unknown", row["Notes"])
        self.assertIn("open-market execution unverified", row["Notes"])
        component = scores["components"].set_index("Component").loc["Insider Flow"]
        self.assertEqual((component["Reliability"], component["Contribution"]), (0., 0.))

    def test_market_trade_excluded_only_and_unknown_basis(self):
        row, _ = self.score(self.fetch())
        self.assertAlmostEqual(row["Issuer score"], 6.4)
        self.issuer["splits"] = {"2026-10-01": 2}
        row, _ = self.score(self.fetch())
        self.assertIsNone(row["Issuer score"])
        self.assertIn("splits unverified", row["Notes"])
        self.transaction.update(transaction_code="A")
        row, _ = self.score(self.fetch())
        self.assertEqual((row["Rows"], row["Purchases"], row["Issuer score"]), (1, 0, 5.))

    def test_dashboard_uses_index_while_chart_keeps_history(self):
        filings = self.fetch()
        filings.append(dict(accession_number="prior", form="4/A", date="01/01/2025",
                            filing_date="2025-01-02", non_deriv_trades=[]))
        record = snapshot()
        holdings = pd.DataFrame([{"Ticker": "ISSUER", "Portfolio Weight": .4, "Total Shares": 100000}])
        factors = pd.DataFrame([{"Ticker": "ISSUER"}])
        factors.attrs["sources31"] = {"ISSUER": dict(self.issuer, retrieved="2026-12-15T20:00Z")}
        returns = record["returns_df"].rename(columns={"Fund-1": "FUND-1"})
        class Clock(pd.Timestamp):
            @classmethod
            def now(cls, tz=None):
                return pd.Timestamp("2026-12-15T22:00Z").tz_convert(tz)
        with patch.dict(os.environ, {"ETF_SNAPSHOT_DIR": "", "ETF_FILING_WINDOWS": ""}), \
             patch.multiple(app, SCORING=ScoreConfig(version="v3.1"),
                            validate_and_classify_ticker=lambda _: (True, True),
                            get_top_holdings=lambda _: ["ISSUER"],
                            get_top_holdings_with_performance=lambda *_: (holdings, []),
                            get_etf_trading_activity=lambda _: record["activity_df"],
                            get_daily_returns=lambda *_: (returns, []), get_daily_prices=lambda *_: returns,
                            get_expense_ratio=lambda _: .004, run_factor_model=lambda _: factors,
                            refresh_company_tickers=lambda: True, get_insider_trades=lambda _: ("ISSUER", filings),
                            fetch_yoy_financials=lambda _: None, get_fund_flows=lambda _: None,
                            supplemental_inputs=lambda *_: {}), patch.object(app, "pd", wraps=pd) as pandas:
            pandas.Timestamp = Clock
            output = app.update_chart(1, "FUND-1", "", "1Y", "cumprod", "daily")
        row = output[-1]["etf_scores"]
        self.assertEqual(row["v3.1 Insider Flow Reliability"], .4)
        self.assertAlmostEqual(row["v3.1 Insider Flow Contribution"], .14 * .4 * 1.4)
        table = next(c for c in walk(output[0]) if getattr(c, "id", None) == "insider-coverage-table")
        self.assertEqual(table.data[0]["Rows"], 1)
        self.assertEqual(len(filings), 2)


class InsiderCharts(unittest.TestCase):
    def setUp(self):
        self.today = date.today()
        self.blank = dict(date="", transaction_code="", amount="", change="", total_owned=200)
        self.filing = dict(
            date=self.day(105), accession_number="abc", reporter_name="Test", role=["Director"],
            url="https://www.sec.gov/Archives/example", non_deriv_trades=[
                self.blank,
                dict(date=self.day(90), transaction_code="S", change="D", amount=5.5),
                dict(date=self.day(89), transaction_code="P", change="A", amount=10.5),
                dict(date=self.day(2), transaction_code="S", change="D", amount=8,
                     ownership_type="I", indirect_nature="By Trust"),
            ])

    def day(self, age):
        return (self.today - timedelta(days=age)).strftime("%m/%d/%Y")

    def test_skip_bad_rows_without_relaxing_score_checks(self):
        self.filing["non_deriv_trades"].extend([
            dict(date=self.day(180), transaction_code="S", change="D", amount=100),
            dict(date=self.day(-1), transaction_code="S", change="D", amount=100),
            dict(date=self.day(1), transaction_code="P", change="A", amount="NaN"),
            dict(date="invalid", transaction_code="P", change="A", amount=100),
        ])
        self.assertIsNone(insider_totals([self.filing], 180, self.today))
        future = dict(self.filing, filing_date=self.day(-1))
        fig = rolling_insider_chart({"ISSUER": [self.filing, future], "EMPTY": [], "MISSING": None}, {}, 180)
        self.assertEqual(list(fig.data[0].x), ["ISSUER"])
        self.assertEqual([t.y[0] for t in fig.data], [-5.5, 15.])
        self.assertIs(self.filing["non_deriv_trades"][0], self.blank)
        fig = rolling_insider_chart({"ISSUER": [dict(self.filing, non_deriv_trades=[self.blank])]}, {}, 180)
        self.assertFalse(fig.data)
        self.assertIn("180 days", fig.layout.annotations[0].text)

    def test_registered_callback_renders_activity_with_incomplete_evidence(self):
        record = snapshot()
        record["etf"] = "FUND-1"
        record["holdings_df"]["Ticker"] = "ISSUER"
        record["returns_df"] = record["returns_df"].rename(columns={"Fund-1": "FUND-1"})
        scores = compute_etf_score(**record, config=ScoreConfig(version="v3.1"))
        cache = {"ISSUER": [self.filing]}
        for filings, warning in (
            (cache, None),
            ({"ISSUER": [self.filing, {"ERROR": "missing filing"}]}, "partial"),
            ({"ISSUER": [dict(self.filing, stale=True)]}, "Cached trades"),
            ({"ISSUER": [{"ERROR": "timed out"}]}, "cached"),
            (None, "cached"),
        ):
            with self.subTest(warning=warning):
                out = dashboard_outputs(record, scores, filings=filings, cache=cache)
                section = out["insider-output"]["children"]["props"]["children"]
                if warning:
                    self.assertIn(warning, str(section[-1]))
                graph = section[1]["props"]["children"][2]["props"]["children"]["props"]
                self.assertEqual(graph["id"], "insider-bar-chart")
                prior, recent = graph["figure"]["data"]
                self.assertEqual(prior["x"], ["ISSUER"])
                self.assertEqual((prior["y"], recent["y"]), ([-5.5], [15.]))
                self.assertAlmostEqual(recent["customdata"][0][1], 20.5)

    def test_click_quarter_and_filing_link_match_bar_transactions(self):
        filings = [self.filing, {"ERROR": "no date"}]
        bar = rolling_insider_chart({"ISSUER": filings}, {}, 180).to_plotly_json()
        click = {"points": [{"x": "ISSUER"}]}
        with patch.object(app, "cached_chart_filings", return_value=filings):
            line, style, _, _, options, default, _ = app.on_bar_click(click, bar)
            quarter = app.on_quarter_change(default, click, bar)
        self.assertEqual(style["display"], "block")
        self.assertEqual(default, options[0]["value"])
        self.assertEqual(line.data[0].y[-1], 9.5)
        self.assertEqual(quarter.data[0].y[-1], 9.5)
        self.assertEqual(list(line.data[1].x), [self.today - timedelta(days=n) for n in (90, 89, 2)])
        point = {"customdata": line.data[1].customdata[-1].tolist()}
        self.assertEqual(app.open_sec_filing({"points": [point]})[0], self.filing["url"])
