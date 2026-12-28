import json
import unittest
from io import StringIO
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
from dash import Dash, dcc

from components.clipboard import table_copy_tsv
from components.tables import fetch_yoy_financials, get_top_holdings_with_performance, latest_quarter_growth
from components.ui_layout import etf_score_section, holdings_chart, factor_model_section
from data.analytics import (
    FACTOR_WEIGHTS, canonical_ticker, compute_etf_score, compute_insider_flow_score,
    insider_holding_score, metric_coverage_result, prepare_scoring_holdings, run_factor_model,
)


def example_holdings():
    return pd.DataFrame({"Ticker": ["A", "B", "C"], "Portfolio Weight": [0.30, 0.15, 0.15],
                         "Weight": ["30.00%", "15.00%", "15.00%"]})


def example_growth(ticker):
    return pd.DataFrame({"Revenue": [24.0]}) if ticker in {"A", "B"} else pd.DataFrame()


def compute(holdings=None, factors=None, loader=example_growth, stocks=None, shares=None, expense=0.004372):
    return compute_etf_score(
        "TEST", example_holdings() if holdings is None else holdings,
        pd.DataFrame() if factors is None else factors,
        pd.DataFrame({"TEST": [0.001, -0.0002] * 90}), pd.DataFrame(), expense,
        {} if stocks is None else stocks, {} if shares is None else shares, 180, loader,
    )


def metric(result, name):
    return result["metrics"].set_index("Metric").loc[name]


def walk(component):
    if hasattr(component, "to_plotly_json"):
        yield component
        children = getattr(component, "children", None)
        for child in children if isinstance(children, (list, tuple)) else [children]:
            yield from walk(child)


class CoverageTests(unittest.TestCase):
    def test_example_and_single_adjustment(self):
        result = compute()
        revenue = metric(result, "Revenue Growth")
        self.assertAlmostEqual(result["coverage"]["top_ten_weight"], 0.60)
        self.assertAlmostEqual(revenue["Portfolio coverage"], 0.45)
        self.assertEqual(revenue["Observed score"], 8)
        self.assertAlmostEqual(revenue["Adjusted score"], 6.35)
        self.assertEqual(revenue["Effective allocation"], 1)
        quality = result["components"].set_index("Component").loc["Holdings Quality"]
        self.assertAlmostEqual(quality["Score"], 6.35)  # No second 60% multiplier.
        summary = result["coverage"]["holdings_quality"]
        self.assertEqual(summary["observed_score"], 8)
        self.assertAlmostEqual(summary["metric_weighted_coverage"], 0.45)

    def test_independent_metrics_neutral_and_invalid_pe(self):
        holdings = example_holdings()
        holdings["Trailing PE"] = [20, 0, np.inf]
        holdings["Forward PE"] = [16, 10, 10]
        def loader(ticker):
            return pd.DataFrame({"Revenue": [24 if ticker != "C" else np.inf],
                                 "Net Income": [0 if ticker == "A" else 8 if ticker == "C" else np.nan]})
        result = compute(holdings, loader=loader)
        self.assertAlmostEqual(metric(result, "Revenue Growth")["Portfolio coverage"], .45)
        self.assertAlmostEqual(metric(result, "Income Growth")["Portfolio coverage"], .45)
        self.assertAlmostEqual(metric(result, "Income Growth")["Observed score"], 16 / 3)
        self.assertAlmostEqual(metric(result, "PE Improvement")["Portfolio coverage"], .30)
        available = result["metrics"][result["metrics"]["Component"] == "Holdings Quality"]
        self.assertAlmostEqual(sum(available["Effective allocation"]), 1)
        self.assertAlmostEqual(metric(result, "Revenue Growth")["Effective allocation"], .5)

    def test_latest_three_finite_growth_values(self):
        result = compute(loader=lambda _: pd.DataFrame({"Revenue": [100, np.inf, 8, None, 16, 24, np.nan]}))
        self.assertAlmostEqual(metric(result, "Revenue Growth")["Observed score"], 7)
        shuffled = compute(loader=lambda _: pd.DataFrame({"Revenue": [24, 100, 16, 8]}, index=["2026", "2023", "2025", "2024"]))
        self.assertAlmostEqual(metric(shuffled, "Revenue Growth")["Observed score"], 7)

    def test_missing_raw_factors_not_fabricated_neutral(self):
        factors = pd.DataFrame({"Ticker": ["A", "B", "C"], "FCF Yield": [.015, np.nan, np.inf],
                                "Factor Score": [0, 0, 0]})
        result = compute(factors=factors, loader=None)
        row = metric(result, "FCF Yield")
        self.assertEqual(row["Observed score"], 5)
        self.assertAlmostEqual(row["Portfolio coverage"], .3)
        self.assertEqual(row["Adjusted score"], 5)
        self.assertIsNone(metric(result, "Shareholder Yield")["Adjusted score"])
        self.assertEqual(row["Effective allocation"], 1)

    def test_factor_clipping_signs_and_full_precision_blend(self):
        factors = pd.DataFrame({"Ticker": ["A"], "FCF Yield": [.035], "3Y Share Change": [-.03]})
        result = compute(factors=factors, loader=None)
        fcf, shares = metric(result, "FCF Yield"), metric(result, "3Y Share Change")
        self.assertEqual(fcf["Observed score"], 10)
        self.assertEqual(shares["Observed score"], 0)  # Preserve existing signed contributions.
        self.assertAlmostEqual(fcf["Adjusted score"], 6.5)
        self.assertAlmostEqual(shares["Adjusted score"], 3.5)
        expected = (6.5 * .21 + 3.5 * .06) / .27
        components = result["components"].set_index("Component")
        self.assertAlmostEqual(components.loc["Holdings Quality", "Score"], expected)
        self.assertAlmostEqual(components.loc["Expense Ratio", "Score"], 6.5024)
        expected_overall = sum(row["Score"] * row["Effective allocation"]
                               for row in result["components"].to_dict("records") if row["Score"] is not None)
        self.assertEqual(result["score"], round(expected_overall, 1))

    def test_all_quality_and_insider_unavailable_are_excluded(self):
        result = compute(loader=None)
        components = result["components"].set_index("Component")
        for name in ("Holdings Quality", "Insider Flow"):
            self.assertIsNone(components.loc[name, "Score"])
            self.assertEqual(components.loc[name, "Weight"], "Excluded")
        self.assertAlmostEqual(sum(components["Effective allocation"]), 1)
        self.assertIsNone(result["coverage"]["holdings_quality"]["adjusted_score"])
        row = metric(result, "Revenue Growth")
        self.assertEqual(row["Portfolio coverage"], 0)
        self.assertEqual(row["Status"], "Unavailable")

    def test_partial_weights_provisional_lower_bound(self):
        holdings = example_holdings()
        holdings.loc[1, "Portfolio Weight"] = np.nan
        result = compute(holdings)
        revenue = metric(result, "Revenue Growth")
        self.assertTrue(result["provisional"])
        self.assertAlmostEqual(result["coverage"]["top_ten_weight"], .45)
        self.assertAlmostEqual(revenue["Portfolio coverage"], .3)
        self.assertAlmostEqual(revenue["Adjusted score"], 5.9)
        self.assertEqual(revenue["Status"], "Provisional")
        self.assertIn("B", revenue["Notes"])
        self.assertIn("lower bound", revenue["Notes"])

    def test_absent_weights_observed_only_custom_list(self):
        holdings = pd.DataFrame({"Ticker": ["A", "B"], "Weight": [None, None]})
        result = compute(holdings)
        row = metric(result, "Revenue Growth")
        self.assertTrue(result["provisional"])
        self.assertEqual(row["Observed score"], 8)
        self.assertIsNone(row["Portfolio coverage"])
        self.assertIsNone(row["Adjusted score"])
        self.assertIn("Unweighted", row["Notes"])

    def test_zero_weights_and_unknown_observation_weights(self):
        for weights in ([0, 0, 0], [None, None, .15]):
            result = compute(example_holdings().assign(**{"Portfolio Weight": weights}))
            row = metric(result, "Revenue Growth")
            self.assertTrue(result["provisional"])
            self.assertEqual(row["Observed score"], 8)
            self.assertIsNone(row["Adjusted score"])
            self.assertIn("Unweighted observed mean", row["Notes"])

    def test_invalid_individual_weights_and_legacy_percent_units(self):
        holdings = pd.DataFrame({"Ticker": ["A", "B", "C", "D", "E"],
                                 "Weight": ["30%", "-1%", "101%", np.inf, None]})
        result = compute(holdings, loader=lambda _: pd.DataFrame({"Revenue": [24]}))
        self.assertAlmostEqual(metric(result, "Revenue Growth")["Portfolio coverage"], .3)
        self.assertTrue(result["provisional"])
        self.assertEqual(result["coverage"]["excluded_weight_tickers"], ["B", "C", "D", "E"])

    def test_overweight_total_rejected_and_tolerance(self):
        for weights, rejected in (([.7, .4], True), ([.7, .3000000001], False)):
            with self.subTest(weights=weights):
                result = compute(pd.DataFrame({"Ticker": ["A", "B"], "Portfolio Weight": weights}))
                row = metric(result, "Revenue Growth")
                self.assertEqual(result["coverage"]["invalid_total"], rejected)
                if rejected:
                    self.assertIsNone(row["Portfolio coverage"])
                    self.assertIsNone(row["Adjusted score"])
                    self.assertIsNone(result["coverage"]["top_ten_weight"])
                    self.assertEqual(row["Observed score"], 8)
                else:
                    self.assertEqual(row["Portfolio coverage"], 1)
                    self.assertEqual(row["Adjusted score"], 8)

    def test_alias_shuffled_and_duplicate_lookup_rows(self):
        holdings = pd.DataFrame({"Ticker": ["CCO.TO", "B"], "Portfolio Weight": [.3, .2]})
        factors = pd.DataFrame({"Ticker": ["B", "CCJ", "CCO.TO", "ETF"], "FCF Yield": [.015, .035, .035, .005]})
        first = compute(holdings, factors, loader=None)
        second = compute(holdings.iloc[::-1], factors.iloc[::-1], loader=None)
        for result in (first, second):
            row = metric(result, "FCF Yield")
            self.assertAlmostEqual(row["Portfolio coverage"], .5)
            self.assertAlmostEqual(row["Observed score"], 8)
            self.assertAlmostEqual(row["Adjusted score"], 6.5)
        conflicting = factors.copy()
        conflicting.loc[2, "FCF Yield"] = .005
        self.assertAlmostEqual(metric(compute(holdings, conflicting, loader=None), "FCF Yield")["Portfolio coverage"], .2)

    def test_duplicate_holdings_cannot_double_count(self):
        holdings = pd.concat([example_holdings(), example_holdings().iloc[[0]]], ignore_index=True)
        result = compute(holdings)
        self.assertAlmostEqual(result["coverage"]["top_ten_weight"], .6)
        self.assertAlmostEqual(metric(result, "Revenue Growth")["Portfolio coverage"], .45)
        self.assertTrue(result["provisional"])

    def test_empty_holdings_and_failed_financial_loader(self):
        self.assertIsNone(compute(pd.DataFrame(), loader=None)["coverage"]["top_ten_weight"])
        def failed(_):
            raise RuntimeError("fixture vendor failure")
        holdings = example_holdings()
        holdings["Trailing PE"] = 20
        holdings["Forward PE"] = 16
        result = compute(holdings, loader=failed)
        self.assertIsNone(metric(result, "Revenue Growth")["Adjusted score"])
        self.assertIsNotNone(metric(result, "PE Improvement")["Adjusted score"])


class InsiderTests(unittest.TestCase):
    today = pd.Timestamp("2026-10-11T12:00:00Z")

    def trade(self, age, amount=10, change="A"):
        return {"date": (self.today - pd.Timedelta(days=age)).isoformat(),
                "non_deriv_trades": [{"amount": amount, "change": change, "transaction_code": "S", "ownership_type": "D"}]}

    def test_own_share_denominators_portfolio_weights_and_alias(self):
        holdings = pd.DataFrame({"Ticker": ["CCO.TO", "B", "C"], "Portfolio Weight": [.2, .3, .1]})
        result = compute_insider_flow_score({"CCJ": [self.trade(10)], "B": [self.trade(10)], "C": None},
                                            {"CCO.TO": 100000, "B": 1000000, "C": 10}, 180, holdings, self.today)
        # A=7, B=5.2, portfolio-observed mean=5.92; no pooled share denominator.
        self.assertAlmostEqual(result["Observed score"], 5.92)
        self.assertAlmostEqual(result["Portfolio coverage"], .5)
        self.assertAlmostEqual(result["Adjusted score"], 5.46)
        self.assertEqual(result["Effective allocation"], 1)
        self.assertIn("CCJ +0.010% (+0.400 pts)", result["Notes"])
        self.assertIn("B +0.001% (+0.060 pts)", result["Notes"])
        self.assertIn("Unavailable observations: C", result["Notes"])

    def test_insider_notes_rank_by_score_impact_and_limit_to_three(self):
        tickers = ["SMALL", "SELL", "BUY", "OTHER", "UNKNOWN"]
        holdings = pd.DataFrame({"Ticker": tickers, "Portfolio Weight": [.01, .3, .2, .1, None]})
        trades = {t: [self.trade(10, change="D" if t == "SELL" else "A")] for t in tickers}
        result = compute_insider_flow_score(trades, dict.fromkeys(tickers, 100000), 180, holdings, self.today)
        note = result["Notes"]
        self.assertIn("SELL -0.010% (-0.600 pts), BUY +0.010% (+0.400 pts), OTHER +0.010% (+0.200 pts)", note)
        self.assertNotIn("SMALL", note)
        self.assertIn("weights excluded: UNKNOWN", note)
        self.assertAlmostEqual(result["Adjusted score"], 5.02)

    def test_empty_success_errors_missing_shares_and_malformed_transactions(self):
        holdings = pd.DataFrame({"Ticker": ["A", "B", "C", "D", "E"], "Portfolio Weight": [.1] * 5})
        malformed = self.trade(1)
        malformed["non_deriv_trades"][0]["amount"] = "bad"
        result = compute_insider_flow_score({"A": [], "B": [{"ERROR": "timeout"}], "C": [], "D": [malformed], "E": None},
                                            {"A": 100, "B": 100, "C": np.inf, "D": 100, "E": 100}, 180, holdings, self.today)
        self.assertEqual(result["Observed score"], 5)
        self.assertAlmostEqual(result["Portfolio coverage"], .1)
        self.assertEqual(result["Adjusted score"], 5)

    def test_time_window_split_future_and_old_trades(self):
        self.assertEqual(insider_holding_score([self.trade(-1), self.trade(180), self.trade(200)], 100, 180, self.today), 5)
        # Out-of-window malformed transactions are ignored.
        self.assertEqual(insider_holding_score([{"date": self.trade(200)["date"]}], 100, 180, self.today), 5)
        self.assertEqual(insider_holding_score([self.trade(90)], 100000, 180, self.today), 5)
        self.assertEqual(insider_holding_score([self.trade(89)], 100000, 180, self.today), 7)
        self.assertIsNone(insider_holding_score([{"date": "bad"}], 100, 180, self.today))

    def test_insider_adjusted_score_used_in_composite(self):
        result = compute(stocks={"A": [], "B": [], "C": None}, shares={"A": 100, "B": 100})
        row = metric(result, "Insider Flow")
        components = result["components"].set_index("Component")
        self.assertAlmostEqual(row["Portfolio coverage"], .45)
        self.assertEqual(row["Adjusted score"], components.loc["Insider Flow", "Score"])
        self.assertEqual(components.loc["Insider Flow", "Weight"], "14%")
        self.assertIn("No net weighted insider flow", components.loc["Insider Flow", "Notes"])
        self.assertEqual(row["Notes"], components.loc["Insider Flow", "Notes"])


class SourceAndDisplayTests(unittest.TestCase):
    def test_turnover_uses_same_day_assets_for_each_issuer(self):
        from data.analytics import get_etf_trading_activity
        dates = pd.to_datetime(["2025-09-29", "2025-09-30"])
        market = pd.DataFrame({"Close": [10, 20], "Adj Close": [9, 10], "Volume": [100, 100]}, index=dates)
        for symbol, assets in [("SOXX", [10000, 40000]), ("VTI", [10000, 40000]), ("QQQ", [10000, 0])]:
            with patch("data.analytics.yf.download", return_value=market), patch(
                "data.analytics.get_daily_aum", return_value=pd.Series(assets, index=dates)
            ):
                activity = get_etf_trading_activity(symbol)
            row = activity.iloc[-1]
            self.assertAlmostEqual(row["Quarter Return %"], 100 / 9)
            self.assertEqual(row["Total Dollar Volume"], 3000)
            if assets[-1]:
                self.assertAlmostEqual(row["Quarterly Turnover % of AUM"], 15)
                self.assertAlmostEqual(row["Avg Daily Turnover % of AUM"], 7.5)
            else:
                self.assertTrue(pd.isna(row["Quarterly Turnover % of AUM"]))
                self.assertTrue(pd.isna(row["Avg Daily Turnover % of AUM"]))

    def test_latest_report_clipboard(self):
        from components.ui_layout import latest_report_controls
        holdings = example_holdings().assign(**{"Number of Holdings": 222})
        scores = compute(holdings)
        activity = pd.DataFrame([{"Quarter": "2026Q2"}, {"Quarter": "2026Q3",
                                 "Quarter Return %": 8.5, "Total Shares Traded": 12345}])
        flows = {"report_date": pd.Timestamp("2026-12-17"), "through": pd.Timestamp("2026-12-15"), "windows": {
            1: {"start": pd.Timestamp("2026-11-15"), "flow": -123, "aum": 1000, "rate": -.123},
            3: {"start": pd.Timestamp("2026-09-15"), "flow": 456, "aum": 2000, "rate": .228}},
            "partial": {1: {"flow": 999}}}
        controls = latest_report_controls("TEST", activity, flows, scores, holdings, expense_ratio=.004372)
        copies = {c.id: c.content for c in walk(controls) if isinstance(c, dcc.Clipboard)}
        header, row = copies["copy-latest-report"].splitlines()
        self.assertEqual(copies["copy-latest-row"].splitlines(), [row])
        self.assertEqual(header.split("\t")[:3], ["ETF", "Quarter", "Report Date"])
        self.assertEqual(header.split("\t")[11:22], [
            "Inflow (1M) % of Beginning AUM", "Inflow (3M) % of Beginning AUM",
            "Composite Score", "Holdings Quality", "Return Trend", "Insider Flow",
            "ETF Activity", "Expense Ratio Score", "Risk-Adjusted Return",
            "Top Ten Concentration", "Number of Holdings"])
        fields = row.split("\t")
        self.assertEqual(len(fields), len(header.split("\t")))
        self.assertEqual(fields[:3], ["TEST", "2026Q3", "2026-12-17"])
        self.assertEqual(list(map(float, fields[10:13])), [.085, -.123, .228])
        self.assertAlmostEqual(float(fields[14]), 6.35)
        self.assertEqual(fields[16], "")
        self.assertAlmostEqual(float(fields[20]), .6)
        self.assertEqual(fields[21], "222")
        values = dict(zip(header.split("\t"), fields))
        self.assertEqual(values["ETF"], "TEST")
        self.assertEqual(values["Report Date"], "2026-12-17")
        self.assertNotIn("Flows Through", values)
        self.assertNotIn("Flow Start (1M)", values)
        self.assertNotIn("Flow Start (3M)", values)
        self.assertNotIn("Provisional", values)
        self.assertNotIn("Return Period", values)
        self.assertEqual(len(fields), 29)
        self.assertEqual(float(values["Net Flow (1M) USD"]), -123)
        self.assertEqual(float(values["Beginning AUM (3M) USD"]), 2000)
        self.assertAlmostEqual(float(values["Holdings Quality Coverage %"]), .45)
        self.assertEqual(float(values["Expense Ratio %"]), .004372)
        missing = latest_report_controls("OTHER", activity, None, scores, holdings)
        missing_report = next(c.content for c in walk(missing) if getattr(c, "id", None) == "copy-latest-report")
        self.assertEqual(missing_report.splitlines()[0], header)
        self.assertEqual(missing_report.splitlines()[1].split("\t")[11:13], ["", ""])

    def test_comparison_with_missing_financial_columns(self):
        import app
        a = pd.DataFrame({"Net Income": [0]}, index=["2025"])
        b = pd.DataFrame({"Revenue": [12], "Net Income": [np.inf]}, index=["2025"])
        with patch.object(app, "fetch_yoy_financials", side_effect=[a, b]):
            fig, rows, *_ = app.update_financial_compare("A", "B")
        self.assertEqual(list(fig.data[0].y), [None, 0])
        self.assertEqual(list(fig.data[1].y), [12, None])
        metrics = {row["Metric"]: row for row in rows}
        self.assertIsNone(metrics["Revenue"]["A_Total"])
        self.assertIsNone(metrics["Net Income"]["B_Total"])
        self.assertEqual(metrics["Net Income"]["A_Total"], 0)

    def test_comparison_clears_stale_data_when_no_shared_years(self):
        import app
        a = pd.DataFrame({"Revenue": [10]}, index=["2025"])
        for b in (pd.DataFrame(), a.rename(index={"2025": "2024"})):
            with patch.object(app, "fetch_yoy_financials", side_effect=[a, b]):
                fig, *table = app.update_financial_compare("A", "B")
            self.assertTrue(fig.layout.annotations)
            self.assertEqual(table, [[], [], [], []])

    def test_missing_quarterly_revenue_keeps_holdings_visible(self):
        for values, expected in [
            ([], "N/A"), ([None], "N/A"), ([pd.NA, np.nan, np.inf], "N/A"),
            ([None, np.nan, 1250000], "1.25M"), ([0, 1250000], "0.0"),
        ]:
            with self.subTest(values=values):
                stock = SimpleNamespace(
                    quarterly_income_stmt=pd.DataFrame([values], index=["Total Revenue"]),
                    history=lambda **_: pd.DataFrame(), info={},
                )
                with patch("components.tables.yf.Ticker", return_value=stock), patch(
                    "components.tables.get_fund_holding_count", lambda _: None
                ):
                    display, _ = get_top_holdings_with_performance("", ["A"])
                self.assertEqual(display["Recent Revenue"].tolist(), [expected])

    def test_dashboard_callback_with_empty_factor_results(self):
        import app as dashboard
        from contextlib import ExitStack
        holdings = example_holdings().assign(**{"Total Shares": [100, 100, 100]})
        returns = pd.DataFrame({ticker: [0.001, -0.0002] * 90 for ticker in ["TEST", "A", "B", "C"]},
                               index=pd.date_range("2026-01-01", periods=180))
        factors = pd.DataFrame(columns=["Ticker", *FACTOR_WEIGHTS, "Factor Score", "Signal"])
        mocks = {
            # This fixture asserts Measured v1 activity, fallback scores and growth coverage.
            "SCORING": dashboard.ScoreConfig(version="v1"),
            "get_fund_flows": lambda _: None,
            "validate_and_classify_ticker": lambda _: (True, True),
            "get_top_holdings": lambda _: ["A", "B", "C"],
            "get_etf_trading_activity": lambda _: pd.DataFrame(),
            "get_expense_ratio": lambda _: .004,
            "get_daily_returns": lambda *_: (returns, []),
            "get_daily_prices": lambda *_: (1 + returns).cumprod() * 100,
            "get_top_holdings_with_performance": lambda *_: (holdings.copy(), []),
            "run_factor_model": lambda _: factors,
            "refresh_company_tickers": lambda: True,
            "get_insider_trades": lambda ticker: (ticker, []),
            "fetch_yoy_financials": example_growth,
        }
        with ExitStack() as context:
            for name, replacement in mocks.items():
                context.enter_context(patch.object(dashboard, name, replacement))
            result = dashboard.update_chart(1, "TEST", "", "1y", "equal", "daily")
        self.assertEqual(len(result), 6)
        self.assertEqual(result[2], {"inputs_disabled": False})
        report = next(c.content for c in walk(result[0]) if getattr(c, "id", None) == "copy-latest-report")
        fields = report.splitlines()[1].split("\t")
        self.assertEqual(fields[:2], ["TEST", ""])
        self.assertEqual(fields[3:13], [""] * 10)
        from base64 import b64decode
        from io import BytesIO
        from xml.etree import ElementTree
        from zipfile import ZipFile

        download = dashboard.export_excel(1, result[5], "daily")
        with ZipFile(BytesIO(b64decode(download["content"]))) as workbook:
            sheet = ElementTree.fromstring(workbook.read("xl/worksheets/sheet1.xml"))
        rows = sheet.findall(".//{*}row")
        headers = ["".join(cell.itertext()) for cell in rows[0]]
        copied = dict(zip(report.splitlines()[0].split("\t"), fields))
        for name in ("Composite Score", "Holdings Quality", "Return Trend", "Insider Flow",
                     "ETF Activity", "Expense Ratio Score", "Risk-Adjusted Return"):
            index = headers.index(name)
            self.assertAlmostEqual(float(rows[1][index].findtext("{*}v")), float(copied[name]))
            self.assertIsNone(rows[2][index].find("{*}v"))
        self.assertTrue(any(getattr(c, "id", None) == "etf-metric-score-table" for c in walk(result[0])))
        rows = next(c for c in walk(result[0]) if getattr(c, "id", None) == "etf-metric-score-table").data
        revenue = next(row for row in rows if row["Metric"] == "Revenue Growth")
        self.assertAlmostEqual(revenue["Adjusted score"], 6.35)

    def test_source_precision_and_alias_performance_lookup(self):
        source = pd.DataFrame({"Holding Percent": [.15000007, .45000123]}, index=pd.Index(["B", "CCO.TO"], name="Symbol"))
        stock = SimpleNamespace(
            get_funds_data=lambda: SimpleNamespace(top_holdings=source),
            history=lambda **_: pd.DataFrame({"Close": [100., 110.]}, index=pd.to_datetime(["2021-01-01", "2026-10-11"])),
            quarterly_income_stmt=pd.DataFrame({"2026": [1000.]}, index=["Total Revenue"]),
            info={"currentPrice": 110, "targetMeanPrice": 120, "trailingPE": 23.1234567, "forwardPE": 21.1234567, "sharesOutstanding": 100},
        )
        with patch("components.tables.yf.Ticker", return_value=stock) as ticker, patch("components.tables.get_fund_holding_count", return_value=20):
            display, _ = get_top_holdings_with_performance("ETF", ["ETF", "CCJ", "B"])
        self.assertEqual(display["Ticker"].tolist(), ["CCJ", "B"])
        self.assertIn(unittest.mock.call("CCJ"), ticker.call_args_list)
        self.assertEqual(display.iloc[0]["Portfolio Weight"], .45000123)
        self.assertEqual(display.iloc[0]["Weight"], "45.00%")
        self.assertEqual(display.iloc[0]["Trailing PE"], 23.1234567)
        result = compute(display)
        self.assertAlmostEqual(result["coverage"]["top_ten_weight"], .60000130)
        view = holdings_chart(display, [])
        table = next(c for c in walk(view) if getattr(c, "id", None) == "holdings-table")
        self.assertNotIn("Portfolio Weight", [column["id"] for column in table.columns])

    def test_growth_loader_does_not_round_scoring_inputs(self):
        financials = pd.DataFrame({pd.Timestamp("2024-12-31"): [100], pd.Timestamp("2025-12-31"): [123.456789]}, index=["Total Revenue"])
        with patch("components.tables.yf.Ticker", return_value=SimpleNamespace(financials=financials)):
            growth = fetch_yoy_financials("A")
        self.assertAlmostEqual(growth["Revenue"].iloc[0], 23.456789)

    def test_reconciled_annual_revenue_only_reaches_chart(self):
        import app
        statement = pd.DataFrame(
            [[80.,60.], [45.,40.], [125.,100.], [11.,10.]],
            index=["Gross Profit", "Cost Of Revenue", "Operating Revenue", "Net Income"],
            columns=pd.to_datetime(["2025-12-31", "2024-12-31"]))
        with patch("components.tables.yf.Ticker", return_value=SimpleNamespace(financials=statement)):
            bars = fetch_yoy_financials("A")
            fig, rows, *_ = app.update_financial_compare("A", "B")
            self.assertAlmostEqual(fig.data[0].y[0], 25.)
            self.assertIn("Revenue", {row["Metric"] for row in rows})
            self.assertIsNone(metric(compute(loader=lambda _: bars), "Revenue Growth")["Adjusted score"])
            statement.loc["Total Revenue"] = [140.,100.]
            direct = fetch_yoy_financials("A")
            self.assertAlmostEqual(direct["Revenue"].iloc[0], 40.)
            self.assertNotIn("Reconciled Revenue", direct)

    def test_holdings_reuse_quarterly_statement_and_compare_same_quarter(self):
        statement = pd.DataFrame(
            [[80.,55.,60.], [45.,40.,40.], [125.,95.,100.], [10.,500.,-20.]],
            index=["Gross Profit", "Cost Of Revenue", "Operating Revenue", "Net Income"],
            columns=pd.to_datetime(["2026-09-30", "2026-06-30", "2025-09-30"]))
        stock = SimpleNamespace(quarterly_income_stmt=statement, history=lambda **_: pd.DataFrame(), info={})
        with patch("components.tables.yf.Ticker", return_value=stock), patch(
            "components.tables.get_fund_holding_count", lambda _: None
        ):
            display, _ = get_top_holdings_with_performance("", ["A"])
        growth = display.drop(columns=["Total Shares"]).attrs["quarterly_growth"]["A"]
        self.assertIsNotNone(pd.Timestamp(growth.pop("retrieved")).tzinfo)
        self.assertEqual(growth, {"end":"2026-09-30", "prior":"2025-09-30",
                                  "Revenue":.25, "Net Income":1.5})
        statement.iloc[2,0] = 130.
        self.assertNotIn("Revenue", latest_quarter_growth(statement))
        statement.loc["Total Revenue"] = [140.,90.,100.]
        self.assertEqual(latest_quarter_growth(statement)["Revenue"], .4)
        statement.iloc[3,2] = 0
        self.assertNotIn("Net Income", latest_quarter_growth(statement))
        self.assertEqual(latest_quarter_growth(statement.iloc[:,:2]), {})

    def test_reconciled_revenue_needs_two_matching_consecutive_years(self):
        from data.measurements import display_growth
        for prior, operating in [("2024-12-31", 99.), ("2023-12-31", 100.)]:
            statement = pd.DataFrame(
                [[80.,60.], [45.,40.], [125.,operating], [11.,10.]],
                index=["Gross Profit", "Cost Of Revenue", "Operating Revenue", "Net Income"],
                columns=pd.to_datetime(["2025-12-31", prior]))
            with patch("components.tables.yf.Ticker", return_value=SimpleNamespace(financials=statement)):
                bars = display_growth(fetch_yoy_financials("A"))
            self.assertNotIn("Revenue", bars)
            self.assertAlmostEqual(bars["Net Income"].iloc[0], 10.)

    def test_empty_factor_results_reach_scoring_and_render(self):
        with patch("data.analytics.extract_factors", return_value=None):
            factors = run_factor_model(["A"])
        self.assertTrue(factors.empty)
        self.assertTrue(all(name in factors for name in FACTOR_WEIGHTS))
        factor_model_section(factors)
        result = compute(factors=factors)
        self.assertAlmostEqual(metric(result, "Revenue Growth")["Adjusted score"], 6.35)

    def test_dash_layout_unavailable_provisional_and_clipboard(self):
        holdings = example_holdings()
        holdings.loc[2, "Portfolio Weight"] = None
        result = compute(holdings)
        layout = etf_score_section(result)
        app = Dash(__name__)
        app.layout = layout
        response = app.server.test_client().get("/_dash-layout")
        self.assertEqual(response.status_code, 200)
        payload = json.loads(response.data)
        self.assertIn("Top-ten portfolio weight", str(payload))
        self.assertIn("known lower bound", str(payload))
        self.assertIn("Provisional", str(payload))
        self.assertIn("metric-weighted coverage", str(payload))
        tables = {c.id: c for c in walk(layout) if getattr(c, "id", None) in {"etf-score-table", "etf-metric-score-table"}}
        columns = {c["id"]: c for c in tables["etf-metric-score-table"].columns}
        self.assertEqual(columns["Adjusted score"]["format"].to_plotly_json()["nully"], "Unavailable")
        self.assertEqual(tables["etf-score-table"].columns[2]["name"], "Score used in composite")
        clipboard = next(c for c in walk(layout) if isinstance(c, dcc.Clipboard) and "Portfolio coverage" in c.content)
        copied = pd.read_csv(StringIO(clipboard.content), sep="\t")
        revenue = copied.set_index("Metric").loc["Revenue Growth"]
        self.assertAlmostEqual(revenue["Portfolio coverage"], .45)
        self.assertAlmostEqual(revenue["Adjusted score"], 6.35)
        self.assertTrue(pd.isna(copied.set_index("Metric").loc["FCF Yield", "Adjusted score"]))
        # API payload preserves nulls and is valid strict JSON, not NaN.
        json.dumps(result["metrics"].to_dict("records"), allow_nan=False)


if __name__ == "__main__":
    unittest.main()
