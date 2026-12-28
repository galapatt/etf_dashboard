"""First-observed, immutable local ETF score snapshots for future validation."""
import json
import os
from pathlib import Path
import re
import tempfile

import pandas as pd

from data.measurements import date_only, dated
from data.scoring import ACTIVITY_VERSIONS, STOCK_FLOW, classification


def supplemental_inputs(etf, activity, day, *, activity32=False):
    """User-supplied public market data. No credentials or investor inputs."""
    volume = activity.attrs.get("dollar_volume", pd.Series(dtype=float))
    history = pd.DataFrame({"Dollar Volume": volume})
    reference = rates = None
    if not activity32 and os.getenv("ETF_LIQUIDITY_REFERENCE"):
        reference = pd.read_csv(os.environ["ETF_LIQUIDITY_REFERENCE"],dtype={"ETF":str})
        reference["ETF"] = reference["ETF"].str.strip().str.upper()
        reference["As Of"] = pd.to_datetime(reference["As Of"],errors="coerce")
        reference = reference.loc[pd.to_datetime(reference["Available"],errors="coerce") <= date_only(day)]
        if reference.duplicated(["ETF","As Of"]).any():
            raise ValueError("duplicate_reference_fund_date")
    if not activity32 and os.getenv("ETF_SPREAD_HISTORY"):
        spreads = pd.read_csv(os.environ["ETF_SPREAD_HISTORY"], parse_dates=["Date"])
        spreads = spreads.loc[spreads.ETF == etf].set_index("Date")
        if "Available" in spreads:
            spreads = spreads.loc[pd.to_datetime(spreads.Available, errors="coerce") <= date_only(day)]
        history = history.join(dated(spreads[["Spread"]]), how="outer")
    if os.getenv("ETF_RISK_FREE_HISTORY"):
        rates = dated(pd.read_csv(os.environ["ETF_RISK_FREE_HISTORY"], parse_dates=["Date"], index_col="Date"))
    venues = None
    if not activity32 and os.getenv("ETF_TRADE_VENUES"):
        venues = venue_evidence(pd.read_csv(os.environ["ETF_TRADE_VENUES"],dtype={"Accession":str}),day)
    return dict(liquidity_history=history, reference=reference, risk_free_history=rates, trade_venues=venues)


def venue_evidence(frame, day):
    """Explicitly sourced venue by accession and one-based non-derivative row."""
    known = pd.to_datetime(frame["Available"],errors="coerce").le(date_only(day))
    eligible = frame.loc[known].dropna(subset=["Accession","Row","Source","Venue"])
    result = {}
    for _, row in eligible.iterrows():
        venue = str(row["Venue"]).strip().lower()
        if not str(row["Source"]).strip() or venue not in ("open market","private"):
            continue
        index = int(row["Row"])
        key = (str(row["Accession"]).strip(),index)
        if key in result or index <= 0 or index != float(row["Row"]):
            raise ValueError("duplicate_or_invalid_venue_row")
        result[key] = venue
    return result


def save_snapshot(directory, etf, result, *, captured_at=None, universe=None):
    """Write once per fund, date and display horizon. A replay cannot backdate availability."""
    if not re.fullmatch(r"[A-Z0-9.-]+", etf) or etf in (".", ".."):
        raise ValueError("invalid_snapshot_fund")
    day = date_only(result["report_date"])
    stamp = pd.Timestamp.now(tz="America/New_York") if captured_at is None else pd.Timestamp(captured_at)
    if stamp.tzinfo is None:
        raise ValueError("timezone_required")
    local = stamp.tz_convert("America/New_York")
    from data.measurements import calendar, last_session
    exchange = result["config"]["exchange"]
    if stamp < calendar(exchange).session_close(last_session(day,exchange)):
        raise ValueError("capture_before_close")
    if date_only(local) != day or date_only(result["available"]) > day:
        raise ValueError("snapshot_date_mismatch")
    period = str(result["period"] or "observed").upper()
    if not re.fullmatch(r"[A-Z0-9]+", period):
        raise ValueError("invalid_snapshot_period")
    folder = Path(directory)/str(day.date())
    if result["version"] in ACTIVITY_VERSIONS:
        folder = folder / result["version"]
        if result["version"] == STOCK_FLOW:
            folder = folder / result["config_hash"] / result[STOCK_FLOW]["evidence_key"]
    folder.mkdir(parents=True, exist_ok=True)
    target = folder/f"{etf}-{period}.json"
    payload = {"schema": 1, "ETF": etf, "report_date": str(day.date()), "captured_at": stamp.isoformat(),
               "source_as_of": result["source_as_of"], "available": result["available"], "period": period,
               "universe": universe, "config": result["config"], "flow": result["flow"], "fees": result["fees"],
               "quality": result["v3"]["quality"], "history": result["v3"]["history"],
               "liquidity": result["v3"]["liquidity"], "versions": {}}
    if result["version"] in ACTIVITY_VERSIONS:
        from data.prospective import clean
        detail = result[result["version"]]
        if pd.Timestamp(detail["cutoff"]) > stamp:
            raise ValueError("future_cutoff")
        payload.update(clean({key: detail[key] for key in ("quality", "history", "liquidity", "flow",
                             "insiders", "cutoff", "sources", "statuses", "missing", "sec32", "basis32",
                             "overrides32", "activity32")}))
        payload["version"] = result["version"]
        if result["version"] == STOCK_FLOW:
            payload.update(clean({key: detail[key] for key in ("stock_policy", "evidence_key", "insider_periods")}))
            if "quarterly_growth" in detail:
                payload["quarterly_growth"] = clean(detail["quarterly_growth"])
                payload["report_growth"] = clean(detail.get("report_growth", {}))
    for key, model in result["versions"].items():
        payload["versions"][key] = {**model, "classification": classification(model["composite"]),
                                    "components": model["components"].to_dict("records")}
    data = json.dumps(payload, allow_nan=False, default=lambda v: v.item(), sort_keys=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=folder, delete=False, encoding="utf-8") as temp:
        temp.write(data)
    try:
        # Publishing by hard link prevents a racing request from replacing earlier evidence.
        os.link(temp.name, target)
    except FileExistsError:
        return False
    finally:
        Path(temp.name).unlink()
    return True
