import json
import unittest
from unittest.mock import patch
from dataclasses import replace
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd

from components.clipboard import latest_report_row, latest_report_tsv
from components.charts import rolling_insider_chart
from components.ui_layout import etf_score_section
from data.analytics import compute_etf_score, score_funds
from data.etf_flows import flow_metrics, from_flow_columns, trailing_flows
from data.measurements import calendar, quarterly_activity, sessions
from data.scoring import composite, ScoreConfig, V1, V2


END = pd.Timestamp("2026-12-15")
CONFIG = ScoreConfig(version="v2")
CASES = (
    (0, 100, 0, 100, 0, 0, 0, 0, 5),
    (2, 100, 6, 100, 2, 6, 2, 0, 5.925),
    (-2, 100, -18, 100, -2, -18, -8, 6, 3.775),
    (-4, 100, 6, 100, -4, 6, 5, -9, 3.6),
    (4, 100, -6, 100, 4, -6, -5, 9, 6.4),
    (3, 150, 5, 100, 2, 5, 1, 1, 5.9625),
    (25, 100, 30, 100, 25, 30, 2.5, 22.5, 10),
    (-25, 100, -30, 100, -25, -30, -2.5, -22.5, 0),
)


def windows(f1=2, a1=100, f3=6, a3=100):
    row = {"Report Date": END, "Flow Available": END, "Flows Through": END, "Flow Method": "reported"}
    for months, flow, aum in [(1, f1, a1), (3, f3, a3)]:
        row.update({f"Net Flow ({months}M) USD": flow, f"Beginning AUM ({months}M) USD": aum,
                    f"Flow Start ({months}M)": END - pd.DateOffset(months=months),
                    f"Flow Verified ({months}M)": True})
    return from_flow_columns(row)


def reference():
    return pd.DataFrame({"ETF": [f"REF-{i}" for i in range(5)], "As Of": END, "Available": END,
                         "Median Spread": [.001, .002, .002, .003, .004],
                         "Median Dollar Volume": [10, 20, 30, 40, 50]})


def snapshot(i=0):
    ticker = f"Fund-{i+1}"
    dates = sessions("2026-03-31", "2026-09-30")
    market = pd.DataFrame({"Close": 10., "Adj Close": 100., "Volume": 100.}, index=dates)
    market.loc["2026-07-01", "Adj Close"] = 90
    market.iloc[-1, 1] = 99
    activity = quarterly_activity(market, pd.Series(1e6, index=dates), END)
    days = calendar().sessions_window(END, -126)
    returns = pd.DataFrame({ticker: [0.001 + .0001 * i, -.0005] * 63}, index=days)
    holdings = pd.DataFrame({"Ticker": ["Issuer"], "Portfolio Weight": [.4]})
    history = pd.DataFrame({"Spread": .002, "Dollar Volume": 40.}, index=days)
    return dict(etf=ticker, holdings_df=holdings, factor_df=pd.DataFrame(), returns_df=returns,
                activity_df=activity, expense_ratio=.0065, stocks={"Issuer": []},
                outstanding_shares={"Issuer": 100000}, days=180,
                financial_growth_loader=lambda _: pd.DataFrame({"Revenue": [24.]}),
                as_of=END, source_as_of=END, available=END, period="1Y",
                flows=windows(*CASES[i][:4]), liquidity_history=history)


def example_export():
    """A narrow slice of the dashboard's dated export plus sensitivity runs."""
    records = [snapshot(i) for i in range(len(CASES))]
    ref = reference()
    fields = ["ETF", "Report Date", "Quarter", "Activity Original Return", "Quarter Return %", "Flows Through",
              "Net Flow (1M) USD", "Beginning AUM (1M) USD", "Net Flow (3M) USD", "Beginning AUM (3M) USD",
              "Flow r1_pct", "Flow r3_pct", "Flow prior_pct", "Flow accel_pp", "Flow score", "Flow levels_score",
              "Flow change", "original_v1 composite", "v1 composite", "v2 composite", "v2 coverage",
              "v2 Net Flows Contribution", "Review Coverage"]
    rows = []
    for record in records:
        result = compute_etf_score(**record, config=CONFIG, reference=ref)
        exported = latest_report_row(record["activity_df"], record["flows"], result,
                                     record["holdings_df"], etf=record["etf"])
        row = {name: exported[name] for name in fields}
        for label, config in (("Half scales", replace(CONFIG, flow_scales=(1, 2, 1))),
                              ("Double scales", replace(CONFIG, flow_scales=(4, 8, 4))),
                              ("Levels only", replace(CONFIG, flow_variant="levels_score"))):
            row[label] = compute_etf_score(**record, config=config, reference=ref)["composite"]
        rows.append(row)
    return pd.DataFrame(rows)


class FlowTests(unittest.TestCase):
    def test_all_reference_cases(self):
        for case in CASES:
            with self.subTest(case):
                result = flow_metrics(windows(*case[:4]), END)
                self.assertEqual(result["method"], "nested approximation")
                for key, expected in zip(("r1_pct", "r3_pct", "prior_pct", "accel_pp", "score"), case[4:]):
                    self.assertAlmostEqual(result[key], expected, delta=.00001)
        for i, direction, change in [(0, "no net flow", "flat"), (1, "inflow", "flat"),
                                     (2, "outflow", "outflows slowed"), (3, "outflow", "reversal to outflow"),
                                     (4, "inflow", "reversal to inflow")]:
            result = flow_metrics(windows(*CASES[i][:4]), END)
            self.assertEqual((result["direction"], result["change"]), (direction, change))

    def test_non_positive_assets(self):
        for aum in (0, -1, np.inf):
            result = flow_metrics(windows(a1=aum), END)
            self.assertIsNone(result["r1_pct"])
            self.assertEqual(result["r3_pct"], 6.)
            self.assertIsNone(result["score"])

    def test_mismatched_dates_and_methods(self):
        for change in ({"start": "2026-09-14", "end": "2026-12-14"}, {"method": "other"}):
            data = windows()
            data["windows"][3].update(change)
            with self.assertLogs("data.etf_flows"):
                result = flow_metrics(data, END)
            self.assertEqual((result["r1_pct"], result["r3_pct"]), (2., 6.))
            self.assertIsNone(result["accel_pp"])
            self.assertIsNone(result["score"])

    def test_missing_and_future_windows(self):
        for value in (None, np.nan, np.inf):
            result = flow_metrics(windows(f3=value), END)
            self.assertEqual(result["r1_pct"], 2.)
            self.assertIsNone(result["score"])
        data = windows()
        data["available"] = END + pd.Timedelta(days=1)
        self.assertIsNone(flow_metrics(data, END)["r1_pct"])
        self.assertIsNone(flow_metrics(windows(), "2026-12-31")["r3_pct"])
        data = windows()
        del data["windows"][1]["start"]
        self.assertIn("1M_invalid_dates", flow_metrics(data, END)["flags"])

    def test_unverified_zero_preserves_original(self):
        data = windows(f1=0)
        data["windows"][1]["verified"] = False
        result = flow_metrics(data, END)
        self.assertIn("1M_unverified_zero", result["flags"])
        self.assertEqual(data["windows"][1]["flow"], 0)
        self.assertIsNone(result["r1_pct"])
        self.assertEqual(result["r3_pct"], 6.)

    def test_missing_trading_day_does_not_become_a_zero(self):
        days = sessions("2026-09-14", END)
        daily = pd.DataFrame({"Ending AUM": 100., "Price Impact": 0., "Net Flows": 0.}, index=days)
        result = trailing_flows(daily.drop(days[3]), END)
        self.assertEqual(result["windows"][3]["raw_flow"], 0.)
        self.assertEqual(result["windows"][3]["reason"], "missing_session")
        self.assertIsNone(flow_metrics(result, END)["r3_pct"])
        self.assertEqual(flow_metrics(result, END)["r1_pct"], 0.)

    def test_disjoint_months_have_independent_denominators(self):
        days = sessions("2026-09-14", END)
        daily = pd.DataFrame({"Price Impact": 0., "Net Flows": 0.}, index=days)
        daily.loc["2026-09-15", ["Price Impact", "Net Flows"]] = [90, 10]
        daily.loc["2026-10-15", "Net Flows"] = 4
        daily.loc["2026-11-16", "Net Flows"] = 2
        daily["Ending AUM"] = 100 + daily.sum(axis=1).cumsum()
        result = flow_metrics(trailing_flows(daily, END), END)
        self.assertEqual(result["method"], "monthly mean")
        self.assertEqual(result["prior_pct"], 6)
        self.assertAlmostEqual(result["accel_pp"], 200 / 204 - 6)
        self.assertNotEqual(result["score"], result["nested_score"])
        self.assertNotEqual(result["score"], result["disjoint_score"])
        self.assertAlmostEqual(result["levels_score"], (.4 * (5 + 100/204) + .35 * 9) / .75)


class CompositeTests(unittest.TestCase):
    def test_synthetic_export_matches_current_model(self):
        expected = pd.read_csv(Path(__file__).parent / "example_scores.tsv", sep="\t")
        pd.testing.assert_frame_equal(example_export(), expected, check_dtype=False, atol=1e-12, rtol=0)

    def test_neutral_flow_reliability_and_missing(self):
        inputs = dict.fromkeys(V2, 5.)
        for raw, rel, score, coverage in [(5, 1, 5., 1.), (8, 1, 5.3, 1.), (8, .5, 5.15, .95),
                                          (None, 1, 5., .9), (np.inf, .5, 5., .9)]:
            inputs["Net Flows"] = raw
            result = composite(inputs, {"Net Flows": rel}, config=CONFIG)
            self.assertAlmostEqual(result["composite"], score)
            self.assertAlmostEqual(result["effective_coverage"], coverage)
            row = result["components"].set_index("Component").loc["Net Flows"]
            if coverage == .9:
                self.assertIsNone(row["Observed score"])
                self.assertEqual(row["Contribution"], 0)
                self.assertEqual(row["Reliability"], 0)
        missing = composite({}, config=CONFIG)
        self.assertIsNone(missing["composite"])
        self.assertTrue(missing["review"])
        self.assertEqual(missing["effective_coverage"], 0)
        self.assertFalse(composite({"Net Flows": 8}, config=replace(CONFIG, review_threshold=.1))["review"])

    def test_weighted_mean_monotonicity_bounds(self):
        for weights, config in [(V1, ScoreConfig()), (V2, CONFIG)]:
            self.assertAlmostEqual(sum(weights.values()), 1.)
            values = {k: i for i, k in enumerate(weights)}
            result = composite(values, config=config)
            self.assertAlmostEqual(result["composite"], sum(weights[k] * values[k] for k in weights))
            for name, weight in weights.items():
                up = composite({**values, name: values[name]+1}, config=config)
                self.assertAlmostEqual(up["composite"] - result["composite"], weight)
            for limit in (0, 10):
                result = composite(dict.fromkeys(weights, limit), config=config)
                self.assertEqual(result["composite"], limit)

    def test_configuration_checks(self):
        for options in ({"version": "typo"}, {"max_flow_lag": -1}, {"flow_scales": (1, 0, 1)},
                        {"flow_weights": (.5, .5, .5)}, {"review_threshold": 2}, {"min_reference": 1}):
            with self.assertRaises(ValueError):
                ScoreConfig(**options)

    def test_original_penalty_and_current_reliability(self):
        record = snapshot()
        record["returns_df"] = record["returns_df"].iloc[-30:]
        result = compute_etf_score(**record)
        old = result["versions"]["original_v1"]["components"].set_index("Component")
        new = result["components"].set_index("Component")
        raw = result["history"]["trend_score"]
        self.assertAlmostEqual(old.at["Return Trend", "Score"], raw - .75)
        self.assertAlmostEqual(new.at["Return Trend", "Score"], 5 + 30 / 252 * (raw - 5))

    def test_all_constituents_and_concentration_are_separate(self):
        record = snapshot()
        record["holdings_df"] = pd.DataFrame({"Ticker": [f"Company{i}" for i in range(12)],
                                             "Portfolio Weight": [.05] * 12})
        result = compute_etf_score(**record, config=CONFIG)
        self.assertAlmostEqual(result["coverage"]["top_ten_weight"], .5)
        self.assertAlmostEqual(result["coverage"]["holdings_quality"]["metric_weighted_coverage"], .6)
        self.assertAlmostEqual(result["coverage"]["holdings_quality"]["adjusted_score"], 6.8)
        old = result["versions"]["original_v1"]["components"].set_index("Component")
        self.assertAlmostEqual(old.at["Holdings Quality", "Score"], 6.5)

    def test_coverage_applied_once_and_versions(self):
        record = snapshot()
        result = compute_etf_score(**record, reference=reference())
        self.assertEqual(result["version"], "v1")
        self.assertEqual(result["composite"], result["versions"]["v1"]["composite"])
        self.assertNotEqual(result["composite"], result["versions"]["original_v1"]["composite"])
        self.assertEqual(result["history"]["reliability"], .5)
        self.assertIsNone(result["history"]["horizon_return"])
        self.assertEqual(result["flow"]["r3_pct"], 0.)
        for version in ("original_v1", "v1", "v2"):
            model = result["versions"][version]
            quality = model["components"].set_index("Component").loc["Holdings Quality"]
            self.assertAlmostEqual(quality["Observed score"], 8)
            self.assertAlmostEqual(quality["Score"], 6.2)
            self.assertAlmostEqual(quality["Contribution"], .32 * 1.2)
            self.assertAlmostEqual(5 + model["components"]["Contribution"].sum(), model["composite"])
        v2 = result["versions"]["v2"]["components"].set_index("Component")
        self.assertEqual(v2.loc["ETF Activity", "Contribution"], 0.)
        self.assertEqual(v2.loc["Net Flows", "Reliability"], 1.)
        self.assertAlmostEqual(v2.loc["Expense Ratio", "Score"], 4.8)

    def test_standalone_shuffled_and_unique(self):
        one, other, third = snapshot(1), snapshot(6), snapshot(3)
        key = ("FUND-2", "2026-12-15")
        ref = reference()
        alone = score_funds([one], config=CONFIG, reference=ref)[key]
        for records in ([other, one], [third, other, one], [one, third, other]):
            result = score_funds(records, config=CONFIG, reference=ref.iloc[::-1])[key]
            for version in result["versions"]:
                self.assertEqual(result["versions"][version]["composite"], alone["versions"][version]["composite"])
                pd.testing.assert_frame_equal(result["versions"][version]["components"], alone["versions"][version]["components"])
        with self.assertRaisesRegex(ValueError, "duplicate_fund_date"):
            score_funds([one, one])
        with self.assertRaisesRegex(ValueError, "snapshot_unavailable"):
            compute_etf_score(**{**one, "available": END + pd.Timedelta(days=1)})

    def test_insider_filing_dates_and_transaction_dates(self):
        record = snapshot()
        tx = dict(date="2026-12-01", amount=10, change="A", transaction_code="S")
        trade = {"date": "2026-08-01", "filing_date": "2026-12-05", "non_deriv_trades": [tx]}
        for trades, expected in [([trade], 7), ([], 5), (None, None), ([dict(trade, stale=True)], None),
                                 ([dict(trade, filing_date=None)], None),
                                 ([dict(trade, filing_date="2026-12-16")], 5)]:
            result = compute_etf_score(**{**record, "stocks": {"Issuer": trades}})
            insider = result["metrics"].set_index("Metric").loc["Insider Flow"]
            self.assertEqual(insider["Observed score"], expected)
            if expected == 7:
                self.assertIn("2026-12-05", insider["Filing dates"])
            if trades == []:
                self.assertEqual(insider["Zero transactions"], "ISSUER")

    def test_chart_prior_bucket_is_complete_without_an_older_filing(self):
        trade = {"date": "2026-08-01", "filing_date": "2026-12-05",
                 "non_deriv_trades": [dict(date="2026-08-01", amount=5, change="D", transaction_code="S"),
                                      dict(date="2026-12-01", amount=10.5, change="A", transaction_code="S")]}
        with patch("components.charts.datetime") as time:
            time.now.return_value = END.to_pydatetime()
            chart = rolling_insider_chart({"Issuer": [trade]}, {"Issuer": 10000}, 180)
        self.assertEqual(list(chart.data[0].y), [-5])
        self.assertEqual(list(chart.data[1].y), [10.5])

    def test_missing_fund_does_not_borrow_peer_returns(self):
        record = snapshot()
        record.update(returns_df=pd.DataFrame({"Other": [.05] * 30}), holdings_df=pd.DataFrame(),
                      expense_ratio=None, flows=None, liquidity_history=None)
        result = compute_etf_score(**record, config=CONFIG)
        self.assertIsNone(result["score"])
        self.assertIsNone(result["history"]["total_return"])
        self.assertIn("Unavailable", str(etf_score_section(result)))
        json.dumps(result["components"].to_dict("records"), allow_nan=False)

    def test_dated_export_and_scenarios(self):
        record = snapshot(5)
        result = compute_etf_score(**record, config=CONFIG, fee_scenarios={"lower": .004})
        export = latest_report_tsv(record["activity_df"], record["flows"], result,
                                   record["holdings_df"], etf=record["etf"], expense_ratio=.0065)
        row = pd.read_csv(StringIO(export), sep="\t").iloc[0]
        self.assertEqual(row["Quarter"], "2026Q3")
        self.assertEqual(row["Flows Through"], "2026-12-15")
        self.assertEqual(row["Report Date"], "2026-12-15")
        self.assertEqual(row["Flow Start (3M)"], "2026-09-15")
        self.assertEqual(row["Flow r1_pct"], 2.)
        self.assertAlmostEqual(row["Quarter Return %"], -.01)
        self.assertAlmostEqual(row["Fee scenario score lower"], 6.8)
        self.assertAlmostEqual(row["Expense Ratio Score"], 4.8)
        self.assertAlmostEqual(row["v2 composite"], result["composite"], places=14)
        self.assertEqual(flow_metrics(from_flow_columns(row), END)["score"], result["flow"]["score"])

    def test_dashboard_v2_export_with_sec_unavailable(self):
        import app
        from dash import Dash
        from data.analytics import FACTOR_WEIGHTS
        record = snapshot()
        returns = record["returns_df"].rename(columns={"Fund-1": "FUND-1"})
        holdings = record["holdings_df"].assign(**{"Total Shares": 10000})
        days = sessions("2026-09-14", END)
        daily = pd.DataFrame({"Price Impact": 0., "Net Flows": 1., "Ending AUM": 100. + np.arange(len(days))}, index=days)
        summary = trailing_flows(daily, END)
        mocks = dict(
            SCORING=CONFIG, get_top_holdings=lambda _: ["Issuer"],
            validate_and_classify_ticker=lambda _: (True, True),
            get_etf_trading_activity=lambda _: record["activity_df"], get_expense_ratio=lambda _: .0065,
            get_daily_returns=lambda *_: (returns, []), get_daily_prices=lambda *_: returns,
            get_top_holdings_with_performance=lambda *_: (holdings, []),
            run_factor_model=lambda _: pd.DataFrame(columns=["Ticker", *FACTOR_WEIGHTS, "Factor Score", "Signal"]),
            refresh_company_tickers=lambda: False, get_fund_flows=lambda _: summary,
            fetch_yoy_financials=record["financial_growth_loader"],
        )
        with patch.multiple(app, **mocks):
            output = app.update_chart(1, "FUND-1", "", "1Y", "cumprod", "daily")
        dash = Dash(__name__)
        dash.layout = output[0]
        response = dash.server.test_client().get("/_dash-layout")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"etf-version-table", response.data)
        report = app.build_export_dataframe(output[-1], "daily").iloc[0]
        self.assertEqual(report["Score Version"], "v2")
        self.assertAlmostEqual(report["Composite Score"], report["v2 composite"])
        self.assertEqual(report["v2 Insider Flow Reliability"], 0.)
        self.assertEqual(report["v2 Liquidity Reliability"], 0.)
        with patch.multiple(app, **{**mocks, "SCORING": replace(CONFIG, version="v3")}):
            output = app.update_chart(1, "FUND-1", "", "1Y", "cumprod", "daily")
        dash.layout = output[0]
        response = dash.server.test_client().get("/_dash-layout")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Experimental v3", response.data)
        v3 = app.build_export_dataframe(output[-1], "daily").iloc[0]
        self.assertEqual(v3["Score Version"], "v3")
        self.assertAlmostEqual(v3["Composite Score"], v3["v3 composite"])
        self.assertAlmostEqual(v3["v2 composite"], report["v2 composite"])
        self.assertAlmostEqual(v3["Effective Coverage"], v3["v3 coverage"])
