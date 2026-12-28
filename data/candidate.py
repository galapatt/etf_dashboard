"""V3 measurements independent of the request universe and legacy stock signals."""
from collections import Counter
import math

import pandas as pd

from data.measurements import calendar, date_only, dated, last_session, number, numeric, sessions


def decay_score(recent_bp, prior_bp, config):
    weight = config.insider_recent_weight
    return max(0., min(10., 5 + config.insider_scale * (weight * recent_bp + (1 - weight) * prior_bp)))


def market_observation(filings, shares, end, days, config, venues=None):
    """SEC P/S alone includes private trades. A verified venue is required."""
    end = date_only(end)
    shares = number(shares)
    counts = Counter()
    result = dict(score=None, recent_bp=None, prior_bp=None, acceleration_bp=None, counts=counts,
                  filing_dates=[], reason="missing_filings")
    if not isinstance(filings, list):
        return result
    if shares is None or shares <= 0:
        return dict(result, reason="invalid_shares")
    recent = prior = 0.
    seen = set()
    reasons = set()
    for filing in filings:
        if not isinstance(filing, dict) or "ERROR" in filing or filing.get("stale"):
            reasons.add("failed_or_stale")
            continue
        try:
            report = date_only(filing.get("date"))
            if report > end:
                continue
            filed = date_only(filing.get("filing_date"))
        except (ValueError, TypeError):
            if isinstance(filing.get("date"), str):
                stamp = pd.to_datetime(filing["date"], errors="coerce", utc=True)
                if pd.notna(stamp) and (end - date_only(stamp)).days >= days:
                    continue
            reasons.add("missing_or_invalid_date")
            continue
        if filed > end or (end - filed).days >= days:
            continue
        if report > filed:
            reasons.add("invalid_chronology")
            continue
        key = filing.get("accession_number")
        if key and key in seen:
            reasons.add("duplicate_filing")
            continue
        if key:
            seen.add(key)
        result["filing_dates"].append(str(filed.date()))
        transactions = filing.get("non_deriv_trades")
        if not isinstance(transactions, list):
            reasons.add("incomplete_filing")
            continue
        for position, tx in enumerate(transactions,1):
            if not isinstance(tx, dict):
                reasons.add("invalid_transaction")
                continue
            try:
                day = date_only(tx.get("date"))
            except (ValueError, TypeError):
                reasons.add("missing_transaction_date")
                continue
            age = (end-day).days
            if day > filed:
                reasons.add("invalid_chronology")
                continue
            if age >= days:
                continue
            code = str(tx.get("transaction_code") or "").strip().upper()
            if not code:
                reasons.add("unknown_code")
                continue
            if code not in ("P", "S"):
                counts["awards" if code == "A" else "compensation" if code in ("F", "M") else "other"] += 1
                continue
            if tx.get("planned") or filing.get("planned"):
                counts["planned"] += 1
                if not config.include_planned:
                    continue
            venue = (venues or {}).get((key,position))
            if tx.get("private") or str(tx.get("venue", "")).lower() == "private" or venue == "private":
                counts["private"] += 1
                continue
            if tx.get("market_verified") is not True and venue != "open market":
                counts["unverified"] += 1
                reasons.add("unverified_venue")
                continue
            amount = number(tx.get("amount"))
            if amount is None or amount < 0 or tx.get("change") != ("A" if code == "P" else "D"):
                reasons.add("invalid_market_trade")
                continue
            counts["purchases" if code == "P" else "sales"] += 1
            signed = amount if code == "P" else -amount
            if age < days // 2:
                recent += signed
            else:
                prior += signed
    if reasons:
        return dict(result, reason=", ".join(sorted(reasons)))
    r, p = recent * 10000 / shares, prior * 10000 / shares
    if not math.isfinite(r-p):
        return dict(result, reason="invalid_basis_points")
    return dict(result, recent_bp=r, prior_bp=p, acceleration_bp=r-p, score=decay_score(r, p, config), reason="")


def partial_liquidity(history, reference, as_of, config):
    """Each median needs its own complete price window and independent reference."""
    end = last_session(as_of, config.exchange)
    hist = dated(history) if history is not None and not history.empty else pd.DataFrame()
    ref = pd.DataFrame()
    if reference is not None and {"ETF", "Available", "As Of"} <= set(reference):
        ref = reference.loc[(pd.to_datetime(reference["As Of"], errors="coerce") == end) &
                            (pd.to_datetime(reference["Available"], errors="coerce") <= date_only(as_of))].copy()
        names = ref["ETF"].fillna("").str.strip().str.upper()
        ref = ref[names.ne("")]
        if names[names.ne("")].duplicated().any():
            raise ValueError("duplicate_reference_fund_date")
    result = {"score": None, "reliability": 0., "flags": [], "as_of": str(end.date())}
    points = 0.
    for field, key, days, weight in (
        ("Spread", "spread", sessions(end-pd.Timedelta(days=config.spread_days-1), end, config.exchange),
         config.spread_weight),
        ("Dollar Volume", "volume", calendar(config.exchange).sessions_window(end, -config.volume_sessions),
         1-config.spread_weight),
    ):
        sample = numeric(hist.get(field, pd.Series(dtype=float))).reindex(days)
        peers = numeric(ref.get("Median " + field, pd.Series(dtype=float)))
        peers = peers[peers.ge(0)]
        result[key + "_reference_n"] = len(peers)
        valid = len(days) and sample.ge(0).all()
        result[key + "_median"] = float(sample.median()) if valid else None
        result[key + "_percentile"] = None
        if not valid:
            result["flags"].append(key + "_history_incomplete")
        if len(peers) < config.min_reference:
            result["flags"].append(key + "_reference_missing")
        if not valid or len(peers) < config.min_reference:
            continue
        median = result[key + "_median"]
        pct = float(((peers < median).sum() + .5 * (peers == median).sum()) / len(peers))
        result[key + "_percentile"] = pct
        result["reliability"] += weight
        points += weight * (1-pct if key == "spread" else pct)
    if result["reliability"]:
        result["score"] = min(10., 10 * points / result["reliability"])
    return result


def annualized_return(history, period):
    if not period or history["horizon_return"] is None:
        return None
    years = int(period[:-1])
    return (1 + history["horizon_return"]) ** (1 / years) - 1 if years >= 1 else None
