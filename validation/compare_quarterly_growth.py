"""Offline sensitivity test. Keep the Dec 20 non-growth components fixed.

Run with python -m validation.compare_quarterly_growth from the project root.
Quarterly statements were collected on Dec 28 and never scored as Dec 20 data.
"""
from math import fsum, isclose

import pandas as pd

from components.tables import latest_quarter_growth
from components.score_notes import component_notes
from components.score_view import selected_score
from data.analytics import compute_etf_score
from data.scoring import STOCK_FLOW, ScoreConfig
from validation.compare32 import archived_frames
from validation.compare321 import OLD, OUT
from validation.records31 import load, new_data, population


def compare():
    data = load(OUT / "quarterly_statements_2026-12-28.json.gz")
    audit = load(OLD / "issuer_audit.json.gz")
    assert len(data) == 128 and set(data) == set(audit["windows"])
    quarters = {}
    for ticker, raw in data.items():
        if "error" in raw:
            continue
        frame = pd.DataFrame(**raw["statement"])
        frame.columns = pd.to_datetime(frame.columns)
        pair = latest_quarter_growth(frame)
        # The capture keeps just the five relevant rows. Other line items can
        # establish a period but cannot supply a missing growth observation.
        assert all(pair.get(k) == raw["quarter"].get(k) for k in ("Revenue", "Net Income")), ticker
        if any(k in pair for k in ("Revenue", "Net Income")):
            assert pair == raw["quarter"], ticker
        quarters[ticker] = dict(pair, retrieved=raw["retrieved"])
    cutoff = max(q["retrieved"] for q in quarters.values())
    annual = ScoreConfig(version=STOCK_FLOW, legacy_growth=True)
    quarterly = ScoreConfig(version=STOCK_FLOW)
    bundle = new_data(yahoo_only=True)
    results = []
    seen = set()
    for fund, (record, _) in zip(bundle[0]["funds"], population("B", bundle), strict=True):
        holdings = record["holdings_df"]
        names = list(holdings.Ticker)
        seen.update(names)
        evidence = record["evidence31"]
        evidence.update(cutoff=audit["refresh"]["cutoff"],
                        sec32={k:audit["windows"][k] for k in names},
                        basis32={k:audit["basis"][k] for k in names},
                        market32=archived_frames(fund, evidence["daily"]))
        record.update(as_of="2026-12-20", available="2026-12-20")
        frozen = compute_etf_score(**record, config=annual)
        record.update(as_of="2026-12-28", available="2026-12-28")
        evidence["cutoff"] = cutoff
        evidence["sources"]["fundamentals"] = {"retrieved":cutoff}
        holdings.attrs["quarterly_growth"] = {t:quarters.get(t,{}) for t in names}
        before = compute_etf_score(**record, config=annual)
        after = compute_etf_score(**record, config=quarterly)
        assert before["config_hash"] != after["config_hash"]
        old, new = [r["components"].set_index("Component") for r in (before, after)]
        name = "Holdings Quality"
        pd.testing.assert_frame_equal(old.drop(name), new.drop(name))
        assert old.at[name,"Score"] == frozen["components"].set_index("Component").at[name,"Score"]
        delta = new.at[name,"Contribution"] - old.at[name,"Contribution"]
        assert isclose(after["composite"] - before["composite"], delta, abs_tol=1e-12)
        row = {"ETF":record["etf"], "Annual quality":old.at[name,"Score"],
               "Quarterly quality":new.at[name,"Score"], "Annual quality coverage":old.at[name,"Reliability"],
               "Quarterly quality coverage":new.at[name,"Reliability"], "Baseline composite":frozen["composite"],
               "Quarterly scenario composite":frozen["composite"]+delta, "Change":delta}
        metrics = after[STOCK_FLOW]["metrics"].set_index("Metric")
        for key, label in [("Revenue","Revenue Growth"), ("Net Income","Income Growth")]:
            pairs = [(w,quarters[t][key]) for t,w in zip(names,holdings["Portfolio Weight"])
                     if quarters.get(t,{}).get(key) is not None]
            mass = fsum(w for w,_ in pairs)
            assert isclose(metrics.at[label,"Portfolio coverage"], mass, abs_tol=1e-12)
            if mass:
                score = fsum(w*max(0,min(10,5+100*g/8)) for w,g in pairs)/mass
                assert isclose(metrics.at[label,"Observed score"],score,abs_tol=1e-12)
            else:
                assert metrics.at[label,"Observed score"] is None
            row.update({key+" count":len(pairs), key+" asset coverage":mass,
                        key+" YoY":after[STOCK_FLOW]["report_growth"][f"Weighted {key} Growth %"]})
        row["Notes"] = component_notes(selected_score(after))[name]
        results.append(row)
    assert len(results) == 15 and seen == set(data)
    frame = pd.DataFrame(results)
    for col, name in [("Baseline composite","Before rank"), ("Quarterly scenario composite","After rank")]:
        frame[name] = frame[col].rank(ascending=False,method="min").astype(int)
    frame.sort_values("After rank",inplace=True)
    frame.to_csv(OUT/"quarterly_growth_impact.csv",index=False,float_format="%.10f")
    print(frame[["ETF","Baseline composite","Quarterly scenario composite","Change","Before rank","After rank"]])


if __name__ == "__main__":
    compare()
