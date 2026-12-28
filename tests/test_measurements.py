import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from components.clipboard import PERCENT_POINT_COLUMNS, table_copy_tsv
from data.analytics import fund_fees, get_daily_returns, get_etf_trading_activity
from data.measurements import (
    calendar, expense_decimal, fee_score, horizon_sessions, liquidity_metrics,
    quarterly_activity, return_metrics, sessions,
)


class ActivityTests(unittest.TestCase):
    def setUp(self):
        dates = sessions("2012-12-31", "2013-06-30")
        self.market = pd.DataFrame({"Close": 10., "Adj Close": 100., "Volume": 100.}, index=dates)
        self.market.iloc[1, 1] = 90
        self.market.iloc[60:, 1] = 99
        self.assets = pd.Series(10_000., index=dates)

    def test_prior_close_and_trading_day_counts(self):
        rows = quarterly_activity(self.market, self.assets, "2013-06-30")
        first, second = rows.iloc[-2], rows.iloc[-1]
        self.assertEqual([first["Sessions"], second["Sessions"]], [60, 64])
        self.assertEqual(first["Return Start"], "2012-12-31")
        self.assertAlmostEqual(first["Full Quarter Return"], -.01)
        self.assertAlmostEqual(first["Original Return"], .1)
        self.assertAlmostEqual(second["QoQ Volume Change %"], 0)
        self.assertAlmostEqual(second["QoQ Total Volume Change %"], 100 * (64 / 60 - 1))

    def test_loader_fetches_close_before_first_quarter(self):
        with patch("data.analytics.yf.download", return_value=self.market) as loader, patch(
                "data.analytics.get_daily_aum", return_value=self.assets):
            result = get_etf_trading_activity("FUND", years=1, as_of="2013-07-02")
        self.assertLess(loader.call_args.kwargs["start"], "2012-07-01")
        self.assertAlmostEqual(result.iloc[-2]["Full Quarter Return"], -.01)

    def test_launch_missing_observation_and_stale_end(self):
        for sample, flag in [(self.market.iloc[15:], "partial_start"),
                             (self.market.drop(self.market.index[22]), "missing_prices"),
                             (self.market.drop(self.market.index[60]), "stale_endpoint")]:
            with self.subTest(flag):
                rows = quarterly_activity(sample, self.assets, "2013-06-30")
                first = rows.iloc[-2]
                self.assertIn(flag, first["Flags"])
                self.assertFalse(first["Complete"])
                self.assertTrue(pd.isna(first["Full Quarter Return"]))
                self.assertTrue(pd.notna(first["Observed Return"]))
                self.assertTrue(pd.isna(rows.iloc[-1]["QoQ Volume Change %"]))

    def test_splits_and_same_session_denominators(self):
        shares = pd.Series(1000., index=self.market.index)
        market = self.market.copy()
        market["Stock Splits"] = 0.
        market.iloc[61, -1] = 2.
        market.iloc[61:, 0] /= 2
        market.iloc[61:, 2] *= 2
        shares.iloc[61:] *= 2
        rows = quarterly_activity(market, self.assets, "2013-06-30", shares=shares, split_basis="raw")
        last = rows.iloc[-1]
        self.assertEqual(last["QoQ Volume Change %"], 0.)
        self.assertEqual(last["Avg Daily Dollar Volume"], 1000.)
        self.assertAlmostEqual(last["Quarterly Share Turnover %"], 640.)
        rows = quarterly_activity(market, self.assets, "2013-06-30", shares=shares.iloc[:-1], split_basis="raw")
        self.assertTrue(pd.isna(rows.iloc[-1]["Quarterly Share Turnover %"]))
        self.assertAlmostEqual(rows.iloc[-1]["Quarterly Turnover % of AUM"], 640.)

    def test_decimal_turnover_round_trip(self):
        self.assets.iloc[-64:] = 64 * 1000 / 6.532
        last = quarterly_activity(self.market, self.assets, "2013-06-30").iloc[-1]
        name = "Quarterly Turnover % of AUM"
        self.assertAlmostEqual(last[name], 653.2)
        text = table_copy_tsv([{name: last[name]}], percent_point_columns=PERCENT_POINT_COLUMNS)
        self.assertAlmostEqual(float(text.splitlines()[1]), 6.532)


class HistoryTests(unittest.TestCase):
    end = pd.Timestamp("2026-12-15")

    def test_units_disclosures_and_rejection(self):
        for value, unit in [(.0065, "decimal"), (.65, "percent"), ("0.65%", None)]:
            self.assertAlmostEqual(fee_score(expense_decimal(value, unit)), 4.8)
        with self.assertLogs("data.measurements"):
            for value, unit in [(.65, None), (np.inf, "percent"), ("0.65%", "decimal"), (-1, "decimal")]:
                self.assertIsNone(expense_decimal(value, unit))
        details = fund_fees({"annualReportExpenseRatio": .0065, "managementFee": .004,
                             "exceptionalExpenses": .001})
        self.assertEqual(details, dict(total=.0065, management=.004, exceptional=.001))

    def test_drawdown_starts_at_one_and_risk_free_rate_is_daily(self):
        values = pd.Series([-.2, .1, .01])
        result = return_metrics(values, self.end, risk_free_annual=.04)
        self.assertAlmostEqual(result["drawdown"], -.2)
        sharpe = (values.mean() - (1.04 ** (1/252) - 1)) / values.std() * np.sqrt(252)
        self.assertAlmostEqual(result["sharpe"], sharpe)
        self.assertAlmostEqual(result["risk_score"], .6 * np.clip(5 + 1.8 * sharpe, 0, 10) + .4 * 5)
        constant = return_metrics(pd.Series([.01] * 126), self.end)
        self.assertIsNone(constant["sharpe"])
        self.assertIsNone(constant["risk_score"])

    def test_partial_history_is_not_a_named_return(self):
        grid = horizon_sessions("1Y", self.end)
        series = pd.Series(.001, index=grid[1:])
        result = return_metrics(series.iloc[-126:], self.end, period="1Y")
        self.assertEqual(result["reliability"], .5)
        self.assertIsNone(result["horizon_return"])
        self.assertEqual(result["start"], str(grid[-127].date()))
        self.assertAlmostEqual(result["total_return"], 1.001 ** 126 - 1)
        complete = return_metrics(series, self.end, period="1Y")
        self.assertEqual(complete["reliability"], 1)
        self.assertAlmostEqual(complete["horizon_return"], 1.001 ** len(series) - 1)
        stale = return_metrics(series.iloc[:-1], self.end, period="1Y")
        self.assertIsNone(stale["total_return"])
        self.assertIn("stale_endpoint", stale["flags"])
        series.iloc[-4] = np.inf
        partial = return_metrics(series, self.end, period="1Y")
        self.assertIn("missing_session", partial["flags"])
        self.assertEqual(partial["observations"], 3)

    def test_price_ingestion_is_independent_no_fee_drag_or_fill(self):
        days = horizon_sessions("1Y", self.end)
        source = pd.DataFrame({"symbol": ["SHORT"] * 2 + ["FUND"] * len(days),
                               "date": list(days[-2:]) + list(days),
                               "adjclose": [100, 110] + list(100 + np.arange(len(days)))})
        source.loc[5, "adjclose"] = np.nan
        with patch("data.analytics.Ticker") as client:
            client.return_value.history.return_value = source.set_index(["symbol", "date"])
            client.return_value.fund_profile = {"FUND": {"feesExpensesInvestment": {"annualReportExpenseRatio": .0065}}}
            frame, _ = get_daily_returns(["SHORT", "FUND"], "1Y", as_of=self.end)
            single, _ = get_daily_returns(["FUND"], "1Y", as_of=self.end)
        pd.testing.assert_series_equal(frame["FUND"], single["FUND"])
        self.assertAlmostEqual(frame["FUND"].iloc[0], .01)
        self.assertEqual(frame["FUND"].isna().sum(), 2)
        self.assertEqual(frame["SHORT"].count(), 1)
        self.assertEqual(client.return_value.history.call_args.kwargs["start"], str(days[0].date()))

    def test_liquidity_medians_ties_and_frozen_universe(self):
        days = calendar().sessions_window(self.end, -35)
        history = pd.DataFrame({"Spread": .002, "Dollar Volume": 40.}, index=days)
        history.iloc[:12] = [1., 1.]
        ref = pd.DataFrame({"ETF": list("ABCDE"), "As Of": self.end, "Available": self.end,
                            "Median Spread": [.001, .002, .002, .003, .004],
                            "Median Dollar Volume": [10, 20, 30, 40, 50]})
        result = liquidity_metrics(history, ref, self.end)
        self.assertEqual(result["spread_percentile"], .4)
        self.assertEqual(result["volume_percentile"], .7)
        self.assertAlmostEqual(result["score"], 6.4)
        self.assertIsNone(liquidity_metrics(history.iloc[:-1], ref, self.end)["score"])
        ref.loc[0, "Available"] = self.end + pd.Timedelta(days=1)
        self.assertIsNone(liquidity_metrics(history, ref, self.end)["score"])
        self.assertIsNone(liquidity_metrics(history, None, self.end)["score"])
