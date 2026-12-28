import json
import unittest
from unittest.mock import patch

import pandas as pd
import requests

from components.ui_layout import fund_flow_section
from data.etf_flows import get_fund_flows, parse_flows, trailing_flows


class FlowTests(unittest.TestCase):
    def test_qtum_price_impact_mismatch_requires_matching_published_flow(self):
        dates = pd.bdate_range("2026-09-14", "2026-12-15")
        def points(values):
            return [[day.value // 10**6, values.get(day.date().isoformat(), 0)] for day in dates]

        series = [points({"2026-12-03": -.20592}),
                  points({"2026-10-01": -.1201395, "2026-12-04": -.075136}),
                  [[day.value // 10**6, 4.830775] for day in dates]]
        html = f"""<div id="aumcontainer" data-series='{json.dumps(series)}'></div>
            <span class="net-fund-flow 1-month"><b>1 Month Net Flows:</b> -75.14 M</span>
            <span class="net-fund-flow 3-month"><b>3 Month Net Flows:</b> -195.28 M</span>"""
        result = trailing_flows(parse_flows(html), "2026-12-17")
        self.assertAlmostEqual(result["windows"][1]["flow"], -75136000)
        self.assertAlmostEqual(result["windows"][1]["rate"], -75136000 / 4830775000)
        self.assertAlmostEqual(result["windows"][3]["flow"], -195275500)
        self.assertIsNone(result["partial"][1]["flow"])
        wrong = parse_flows(html.replace("-75.14 M", "-75.15 M"))
        self.assertIsNone(trailing_flows(wrong, "2026-12-17")["windows"][1]["flow"])

    def test_report_date_and_lag(self):
        dates = pd.date_range("2026-09-14", "2026-12-15")
        daily = pd.DataFrame({"Price Impact": 0, "Net Flows": 1,
                              "Ending AUM": range(100, 100 + len(dates))}, index=dates)
        summary = trailing_flows(daily, "2026-12-17")
        one, three = summary["windows"].values()
        self.assertEqual(one["flow"], 31)
        self.assertEqual(three["flow"], 92)
        self.assertEqual(three["rate"], .92)
        self.assertEqual(one["aum"], daily.loc["2026-11-14", "Ending AUM"])
        self.assertEqual(one["status"], "Available")
        one, three = summary["partial"].values()
        self.assertEqual(one["flow"], 29)
        self.assertEqual(three["flow"], 90)
        self.assertEqual(three["rate"], 90 / 102)
        self.assertEqual(one["aum"], daily.loc["2026-11-16", "Ending AUM"])
        self.assertEqual(one["status"], "Partial")
        view = str(fund_flow_section("TEST", summary))
        for label in ("Net inflow (1M)", "Net inflow (3M)", "Dec 15, 2026", "Dec 17, 2026", "Partial"):
            self.assertIn(label, view)

    def test_soxx_weekend_boundary_includes_monday_outflow(self):
        dates = pd.bdate_range("2026-11-13", "2026-12-15")
        daily = pd.DataFrame({"Price Impact": 0., "Net Flows": 0.}, index=dates)
        daily.loc["2026-11-16", ["Price Impact", "Net Flows"]] = [-1.54e9, -3.16e9]
        daily.loc["2026-11-17", "Net Flows"] = 5.54e9
        daily["Ending AUM"] = 42.76e9 + daily.sum(axis=1).cumsum()
        result = trailing_flows(daily, "2026-12-17")
        self.assertEqual(result["windows"][1]["flow"], 2.38e9)
        self.assertEqual(result["windows"][1]["aum"], 42.76e9)
        self.assertEqual(result["partial"][1]["flow"], 5.54e9)
        self.assertEqual(result["partial"][1]["aum"], 38.06e9)

    def test_short_history_and_future_rows(self):
        dates = pd.date_range("2026-11-01", "2026-12-18")
        daily = pd.DataFrame({"Price Impact": 0, "Net Flows": -1,
                              "Ending AUM": range(100, 100 - len(dates), -1)}, index=dates)
        summary = trailing_flows(daily, "2026-12-17")
        one, three = summary["windows"].values()
        self.assertEqual(one["flow"], -31)
        self.assertEqual(one["status"], "Available")
        self.assertIsNone(three["flow"])
        self.assertIsNone(trailing_flows(daily.drop(pd.Timestamp("2026-12-01")), "2026-12-17")["windows"][1]["flow"])

    def test_failed_source(self):
        with patch("data.etf_flows.requests.get", side_effect=requests.Timeout), self.assertLogs("data.etf_flows"):
            self.assertIsNone(get_fund_flows("TEST"))
        self.assertIn("unavailable", str(fund_flow_section("TEST", None)))
