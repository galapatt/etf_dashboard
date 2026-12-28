"""Rebuild the one Yahoo-only comparison from dated inputs and immutable primary documents."""
import csv
from datetime import date
import gzip
from hashlib import sha256
import json
from math import fsum, isclose
from pathlib import Path
import zipfile

import pandas as pd

from components.clipboard import latest_report_row
from components.ui_layout import etf_score_section
from data.analytics import compute_etf_score
from data.insiders32 import collect
from data.measurements import dated, number, sessions
from data.prospective import encoded
from data.scoring import ScoreConfig, configuration_hash
from data.sec32 import Documents
from validation.records31 import CAPTURE, ROOT, load, new_data, population

OUT = ROOT.parent / "outputs/etf-v32"
CFG = ScoreConfig(version="v3.2")
I, L = "Insider Flow", "Liquidity"


def archived_frames(fund, daily):
    """Descriptive replay only. The December capture records completion, not publication."""
    symbol = fund["etf"]
    if fund.get("venue") not in {"NGM", "NMS", "BTS", "PCX", "NYQ", "NCM"} or "actions" not in fund:
        raise ValueError("missing_exchange_or_actions")
    for event in fund["actions"].values():
        if "Stock Splits" in event and (number(event["Stock Splits"]) or 0) <= 0:
            raise ValueError("invalid_split")
    market = dated(pd.DataFrame(**fund["market"]))
    for frame, field, provider, units in ((market, "market", "Yahoo", "USD/shares"),
                                          (daily, "daily", "ETFdb", "USD")):
        raw = json.dumps(fund[field], sort_keys=True, allow_nan=False).encode()
        frame.attrs["source32"] = dict(symbol=symbol, source=provider, units=units, basis="split_consistent",
                                       retrieved=fund["complete_at"], sha256=sha256(raw).hexdigest())
    return market


def checked_basis(symbol, issuer, actions):
    """Do not backdate a split cross-check or substitute a new shares denominator."""
    row = actions["observations"].get(symbol, {})
    source = dict(issuer, symbol=symbol, split_history_complete=False, split_retrieved=row.get("retrieved"),
                  split_hash=sha256(encoded(row)).hexdigest())
    if "quote" not in row:
        return source
    q = row["quote"]
    meta = q["meta"]
    grid = sessions(actions["from_date"], actions["through"])
    dates = pd.to_datetime(q["timestamp"], unit="s", utc=True).tz_convert("America/New_York").date
    prices = pd.Series(q["indicators"]["quote"][0]["close"], index=pd.to_datetime(dates))
    observed = {}
    for event in q.get("events", {}).get("splits", {}).values():
        d = str(pd.Timestamp(event["date"], unit="s", tz="UTC").tz_convert("America/New_York").date())
        if d in observed or event["denominator"] <= 0 or event["numerator"] <= 0:
            return source
        observed[d] = event["numerator"]/event["denominator"]
    prior = {k:v for k,v in issuer.get("splits", {}).items() if k >= actions["from_date"]}
    source["split_history_complete"] = bool(
        meta["symbol"] == symbol and meta["instrumentType"] == "EQUITY" and meta["currency"] == "USD"
        and meta["exchangeTimezoneName"] == "America/New_York" and not prices.index.has_duplicates
        and prices.reindex(grid).gt(0).all() and prior == observed)
    return source


def components(model):
    return {x["Component"]: x for x in model["components"].to_dict("records")}


def match(old, new):
    for name, part in components(old).items():
        if name not in (I, L):
            assert part == components(new)[name], (name, part, components(new)[name])


def check_baseline(fund, base, frozen, saved):
    assert saved["holdings"] == fund["holdings"]
    for k, v in saved["versions"].items():
        actual = base["versions"][k]
        assert dict(actual, components=actual["components"].to_dict("records")) == v, (fund["etf"], k)
    old, paired = components(base["versions"]["v3.1"]), components(base)
    assert paired[I]["Reliability"] == 0 and paired[I]["Score"] is None  # no primary XML at the old cutoff
    assert len(fund["holdings"]) == int(frozen["yahoo_names"])
    for part, field in [(old[I], "insider"), (paired[L], "liquidity")]:
        for value, suffix in ((part["Score"], "_adjusted"), (part["Contribution"], "_contribution"),
                              (100 * part["Effective allocation"], "_coverage_pp")):
            key = "insider_baseline_adjusted" if field == "insider" and suffix == "_adjusted" else field + suffix
            assert (value is None and frozen[key] == "") or isclose(value, float(frozen[key]), abs_tol=1e-9, rel_tol=0)
    assert base["v3.2"]["liquidity"]["flag"] == frozen["liquidity_status"]
    match(base["versions"]["v3.1"], base)


def summary(row, prefix, model):
    row.update({prefix + "_composite": model["composite"],
                prefix + "_coverage_pct": 100 * model["effective_coverage"],
                prefix + "_review": model["review"], prefix + "_formula": model["formula"],
                prefix + "_config_hash": model["config_hash"]})


def compare(fund, doc, base, result, frozen, audit):
    symbol = fund["etf"]
    prev = base["versions"]["v3.1"]
    match(prev, result)
    before, after = components(prev), components(result)
    detail = result["v3.2"]
    liquid = detail["liquidity"]
    market = detail["insiders"]
    covered = [t for t, v in market.items() if v["score"] is not None]
    weights = {h["Ticker"]: h["Portfolio Weight"] for h in fund["holdings"]}
    assert set(weights) == set(market)
    assert fsum(weights[t] for t in covered) == after[I]["Reliability"]
    for k, v in market.items():
        assert audit.setdefault(k, v) == v
    row = dict(ETF=symbol, old_version="v3.1", new_version="v3.2",
               old_cutoff=base["v3.1"]["cutoff"], new_cutoff=detail["cutoff"],
               sec_index_through=doc["as_of"], sec_last_retrieved=detail["sources"]["filings"]["retrieved"],
               sec_required=sum(len(w["required"]) for w in detail["sec32"].values()),
               sec_complete=sum(w["complete"] for w in detail["sec32"].values()),
               yahoo_retrieved=fund["retrieved"], activity_known=fund["complete_at"],
               price_through=liquid["as_of"], aum_through=doc["evidence31"]["daily"].index.max().date(),
               turnover_through=liquid["turnover_through"], market_hash=liquid["market_hash"],
               aum_hash=liquid["aum_hash"], old_composite=prev["composite"], new_composite=result["composite"],
               composite_delta=result["composite"]-prev["composite"],
               coverage_delta_pp=100*(result["effective_coverage"]-prev["effective_coverage"]))
    summary(row, "old", prev)
    summary(row, "new", result)
    # A strict replay at the original cutoff cannot use next-day XML.
    summary(row, "matched", base)
    row.update(matched_insider_status="primary_xml_unavailable", matched_insider_coverage_pp=0,
               matched_composite_delta=base["composite"]-prev["composite"],
               refresh_composite_delta=result["composite"]-base["composite"],
               refresh_coverage_delta_pp=100*(result["effective_coverage"]-base["effective_coverage"]),
               new_covered_names=len(covered), new_names_with_trades=sum(market[t]["status"] == "market" for t in covered),
               new_covered_assets_pct=100*after[I]["Reliability"],
               new_verified_purchases=sum(market[t]["counts"]["verified_P"] for t in covered),
               new_verified_sales=sum(market[t]["counts"]["verified_S"] for t in covered),
               new_issuer_states=" | ".join(k+" "+(market[k]["reason"] or market[k]["status"]) for k in weights),
               new_pair_coverage_pp=100*fsum(after[k]["Effective allocation"] for k in (I,L)),
               new_pair_contribution=fsum(after[k]["Contribution"] for k in (I,L)),
               median_usd=liquid["median_dollars"], daily_turnover_fraction=liquid["turnover_fraction"],
               yahoo_weights=json.dumps(weights, separators=(",", ":")), unchanged_five=True)
    for key, short in [(I, "insider"), (L, "liquidity"), ("Holdings Quality", "quality"),
                       ("Return Trend", "trend"), ("Expense Ratio", "expense"), ("Net Flows", "flow"),
                       ("Risk-Adj. Return", "risk")]:
        for group, part in (("old", before[key]), ("new", after[key])):
            for col, tag in (("Score","adjusted"), ("Observed score","observed"), ("Reliability","reliability"),
                             ("Contribution","contribution"), ("Notes","reason")):
                row[f"{group}_{short}_{tag}"] = part[col]
            row[f"{group}_{short}_coverage_pp"] = 100*part["Effective allocation"]
        row[short+"_contribution_delta"] = after[key]["Contribution"] - before[key]["Contribution"]
    assert isclose(row["composite_delta"], row["insider_contribution_delta"]+row["liquidity_contribution_delta"], abs_tol=1e-12)
    assert after[L] == components(base)[L]
    # Verbatim reference fields describe the frozen two-component bridge only.
    row.update(frozen)
    row["bridge_composite"] = prev["composite"] + row["liquidity_contribution_delta"]
    row["bridge_coverage_pct"] = row["old_coverage_pct"] + row["new_liquidity_coverage_pp"] - row["old_liquidity_coverage_pp"]
    return row


def run():
    baseline = json.loads((OUT/"before.json").read_text(encoding="utf8"))
    refresh = json.loads((OUT/"refresh.json").read_text())
    ids = json.loads((OUT/"directory.json").read_text())
    day = date.fromisoformat(refresh["day"])
    for file, checksum in baseline["inputs"].items():
        assert sha256((CAPTURE/file).read_bytes()).hexdigest() == checksum
    for key, checksum in baseline["hashes"].items():
        assert configuration_hash(ScoreConfig(version=key)) == checksum
    with (ROOT/"brief32/Frozen_Baseline.csv").open(encoding="utf8") as stream:
        frozen = {row["ETF"]: row for row in csv.DictReader(stream)}
    bundle = new_data(yahoo_only=True)
    names = load(CAPTURE/"names.json.gz")
    actions = load(ROOT/f"actions32-{day}.json.gz")
    assert actions["through"] == refresh["day"]
    refresh["sec_collected"] = refresh["cutoff"]
    refresh["cutoff"] = max(refresh["cutoff"], actions["cutoff"])
    basis = {s: checked_basis(s, load(CAPTURE/f"issuer-{names.index(s)}.json.gz"), actions) for s in ids}
    audit, rows, examples = {}, [], {}
    with zipfile.ZipFile(ROOT/f"sec32-{day}.zip") as archive:
        source = Documents(zipfile.Path(archive), offline=True)
        windows = {s: collect(s, cik, day, source) for s, cik in ids.items()}
    for fund, (record, _) in zip(bundle[0]["funds"], population("B", bundle), strict=True):
        symbol = fund["etf"]
        evidence = record["evidence31"]
        evidence["market32"] = archived_frames(fund, evidence["daily"])
        base = compute_etf_score(**record, config=CFG)
        check_baseline(fund, base, frozen[symbol], baseline["funds"][symbol])
        tickers = record["holdings_df"].Ticker
        selected = {s: windows[s] for s in tickers}
        stamps = {**evidence["sources"], "filings": {"retrieved": max(
            (x["retrieved"] for w in selected.values() for x in w["index"] + [f["source"] for f in w["records"]]), default=None)}}
        updated = dict(record, as_of=refresh["day"], available=refresh["day"],
                       evidence31=dict(evidence, cutoff=refresh["cutoff"], sources=stamps,
                                       basis32={s:basis[s] for s in tickers}, sec32=selected))
        result = compute_etf_score(**updated, config=CFG)
        row = compare(fund, updated, base, result, frozen[symbol], audit)
        rows.append(row)
        print(symbol, row["old_composite"], row["new_composite"], row["new_coverage_pct"],
              row["new_covered_assets_pct"], flush=True)
        if symbol in ("SOXX", "EUV"):
            panel = etf_score_section(result, stocks=record["stocks"])
            examples[symbol] = {"dashboard": next(x.data for x in panel.children if getattr(x, "id", "") == "etf-score-table"),
                                "clipboard": latest_report_row(record["activity_df"], record["flows"], result,
                                                               record["holdings_df"], etf=symbol)}
    assert len(rows) == len(frozen) == 15 and set(audit) == set(ids)
    with (OUT/"ETF_COMPARISON_V32.csv").open("w", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (OUT/"dashboard_examples.json").write_bytes(encoded(examples))
    (OUT/"issuer_audit.json.gz").write_bytes(gzip.compress(encoded(dict(
        refresh=refresh, outcomes=audit, windows=windows, basis=basis)), mtime=0))
    print("PASS all historical hashes, 75 historical results, frozen reference, five unchanged components and deltas")


if __name__ == "__main__":
    run()
