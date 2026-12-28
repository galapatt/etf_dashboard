"""Check published, dated evidence without using a vendor connection."""
import json
from math import fsum
from pathlib import Path
import unittest

import openpyxl
import pandas as pd

from data.analytics import compute_etf_score
from data.scoring import ScoreConfig, classification
from validation.records import real_inputs


ROOT = Path(__file__).resolve().parents[1]
DAY = "2026-12-19"
REPORT = ROOT / "outputs" / f"etf-v3-{DAY}"
VERSIONS = {"original_v1":"Original v1", "v1":"Measured v1", "v2":"v2", "v3":"v3"}


@unittest.skipUnless(REPORT.is_dir(), "Requires local v3 validation exports")
class PublishedEvidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.funds = pd.read_csv(REPORT/"ETF_SCORE_COMPARISON.csv",float_precision="round_trip")
        cls.parts = pd.read_csv(REPORT/"ETF_COMPONENT_COMPARISON.csv",float_precision="round_trip")
        cls.book = REPORT/"ETF_SCORE_VALIDATION.xlsx"

    def test_every_contribution_and_delta(self):
        keys = ["Sample","Report Date","ETF"]
        self.assertFalse(self.funds.duplicated(keys).any())
        self.assertFalse(self.parts.duplicated(keys+["Component"]).any())
        self.assertEqual(len(self.parts),8*len(self.funds))
        parts = self.parts.groupby(keys)
        for key, fund in self.funds.set_index(keys).iterrows():
            items = parts.get_group(key)
            for label in VERSIONS.values():
                self.assertAlmostEqual(5+fsum(items[label+" Contribution"]),fund[label+" Score"],places=12)
                coverage = fsum(items[label+" Coefficient"]*items[label+" Reliability"])
                column = "v3 Effective Coverage" if label=="v3" else label+" coverage"
                self.assertAlmostEqual(coverage,fund[column],places=12)
                if label!="v3":
                    self.assertAlmostEqual(fsum(items["Delta vs "+label]),fund["v3 Score"]-fund[label+" Score"],places=12)
            self.assertEqual(classification(fund["v3 Score"]),fund["Revised Classification"])
            observed = fsum((items["v3 Observed score"].fillna(0)*items["v3 Coefficient"]*items["v3 Reliability"]))
            self.assertAlmostEqual(observed/fund["v3 Effective Coverage"],fund["v3 Observed Composite"],places=12)

    def test_real_replay_matches_archive_and_csv(self):
        funds = self.funds.loc[self.funds.Sample.eq("Real")].set_index("ETF")
        captured = set()
        for inputs,_ in real_inputs(DAY):
            symbol = inputs["etf"]
            captured.add(symbol)
            result = compute_etf_score(**inputs,config=ScoreConfig(version="v3"))
            path = ROOT/"validation"/"snapshots"/DAY/f"{symbol}-3Y.json"
            archive = json.loads(path.read_text())
            self.assertEqual(set(archive["universe"]),set(funds.index))
            for key,label in VERSIONS.items():
                model = result["versions"][key]
                self.assertAlmostEqual(model["composite"],funds.at[symbol,label+" Score"],places=12)
                for field in ("composite","observed_composite","effective_coverage"):
                    self.assertAlmostEqual(model[field],archive["versions"][key][field],places=12)
        self.assertEqual(captured,set(funds.index))

    def test_workbook_values_and_formulas(self):
        with self.book.open("rb") as handle:
            book = openpyxl.load_workbook(handle,read_only=True,data_only=True)
            try:
                for name, frame in [("Comparison",self.funds),("Components",self.parts)]:
                    values = book[name].iter_rows(min_row=5,min_col=2,values_only=True)
                    self.assertEqual(list(next(values)),list(frame))
                    rows = list(values)
                    self.assertEqual(len(rows),len(frame))
                    for published,source in zip(rows,frame.itertuples(index=False,name=None)):
                        for x,y in zip(published,source):
                            if pd.isna(y):
                                self.assertIsNone(x)
                            elif isinstance(y,str) and hasattr(x,"date"):
                                self.assertEqual(str(x.date()),y)
                            elif isinstance(y,str):
                                self.assertEqual(x,y)
                            else:
                                self.assertAlmostEqual(x,y,places=12)
                for sheet in book:
                    self.assertFalse(any(c.data_type=="e" for row in sheet for c in row),sheet.title)
            finally:
                book.close()
        with self.book.open("rb") as handle:
            book = openpyxl.load_workbook(handle,read_only=True)
            try:
                self.assertEqual(book["Comparison"]["K6"].value,"=H6-F6")
                self.assertEqual(book["Comparison"]["P6"].value,"=M6-O6")
            finally:
                book.close()
