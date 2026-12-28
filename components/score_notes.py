"""Explain the selected result without modifying its measurements."""
from collections import Counter
from math import fsum

import pandas as pd

from data.scoring import ACTIVITY_VERSIONS, STOCK_FLOW
from data.measurements import number


INSIDER_REASONS = {
    "missing_filings": "filings unavailable",
    "window_unverified": "full filing window unverified",
    "incomplete_window": "filing index does not cover the report date",
    "future_retrieval": "filings retrieved after the cutoff",
    "invalid_shares": "shares outstanding unavailable",
    "share_notice_unverified": "SEC share count could not be verified",
    "share_notice_class_unverified": "SEC share class unmatched",
    "invalid_filing": "stale or invalid filing",
    "acceptance_unknown": "filing acceptance time missing",
    "amendment_unresolved": "amendment could not be matched",
    "basis_unknown": "share units or splits unverified",
    "plan_unknown": "trading plan status unknown",
    "venue_unknown": "open-market execution unverified",
    "conflicting_venue": "conflicting venue evidence",
    "verified_empty": "verified window with no transactions",
    "excluded_only": "only excluded transactions",
    "market": "verified market activity",
}


def insider_reason(entry):
    codes = entry["reason"] or entry.get("status", "")
    return ", ".join(INSIDER_REASONS.get(code, code.replace("_", " ")) for code in codes.split(", "))


def insider_notes32(issuers, covered):
    """Summarize reconciled Table I decisions separately from scored trades."""
    notes = [f"{covered} of {len(issuers)} issuers scored"]
    if not issuers:
        return notes + ["No usable Yahoo holdings"]
    counts = Counter()
    gaps = Counter()
    qualifying = 0
    unresolved = Counter()
    for item in issuers.values():
        counts.update(item["counts"])
        for row in item["rows"]:
            missing = [INSIDER_REASONS[code] for code in ("plan_unknown", "venue_unknown") if code in row["reason"]]
            if missing:
                unresolved[" and ".join(missing)] += 1
        if item["score"] is not None:
            qualifying += item["counts"].get("verified_P", 0) + item["counts"].get("verified_S", 0)
        elif item["reason"]:
            gaps.update(item["reason"].split(", "))
    if counts["P"] or counts["S"]:
        notes.append(f"{counts['P'] + counts['S']} purchase/sale rows checked")
        for key, label in (("planned", "planned"), ("tax_withholding", "tax withholding"), ("private", "private")):
            if counts[key]:
                notes.append(f"{counts[key]} {label}")
        if unresolved:
            notes.extend(f"{n} with {why}" for why, n in unresolved.most_common())
            gaps.pop("plan_unknown", None)
            gaps.pop("venue_unknown", None)
    notes.append(f"{qualifying} qualifying trades")
    notes.extend(f"{count} issuer{'s' if count != 1 else ''} with {INSIDER_REASONS.get(code, code.replace('_', ' '))}"
                 for code, count in gaps.most_common())
    return notes


def insider_rows(view, stocks):
    """Raw transaction rows are for inspection only, including when scoring stops early."""
    metric = view.detail["metrics"].set_index("Metric").loc["Insider Flow"]
    start, end = (pd.Timestamp(metric[key]) for key in ("Transaction start", "Transaction end"))
    rows = []
    for ticker, entry in view.detail["insiders"].items():
        if view.version == STOCK_FLOW:
            complete = entry["score"] is not None
            note = insider_reason(entry)
            if complete and entry.get("share_notices"):
                note += f" · Shares outstanding confirmed by SEC Form 144 on {entry['shares_date']}"
            rows.append({"Ticker": ticker, "Rows": len(entry["rows"]) if complete or entry["rows"] else None,
                         "Purchases": entry["counts"].get("P", 0) if complete else None,
                         "Sales": entry["counts"].get("S", 0) if complete else None,
                         "Weighted net shares": fsum([entry["recent_shares"], entry["prior_shares"]]) if complete else None,
                         "Recent bp": entry["recent_bp"], "Prior bp": entry["prior_bp"],
                         "Issuer score": entry["score"], "Notes": note})
            continue
        filings = stocks.get(ticker)
        if view.version in ACTIVITY_VERSIONS:
            source = view.detail["sec32"].get(ticker) or {}
            filings = source.get("records") if source.get("complete") else None
        counts = Counter()
        amounts = []
        stale = False
        for filing in filings or []:
            stale |= bool(filing.get("stale"))
            for trade in filing.get("non_deriv_trades") or []:
                if not isinstance(trade, dict):
                    continue
                date = pd.to_datetime(trade.get("date"), errors="coerce", utc=True)
                if pd.isna(date) or not start <= date.tz_localize(None).normalize() <= end:
                    continue
                code = str(trade.get("transaction_code", "")).strip().upper()
                counts[code] += 1
                if code in ("P", "S"):
                    amount = number(trade.get("amount"))
                    if amount is None or amount <= 0 or trade.get("change") != ("A" if code == "P" else "D"):
                        amounts.append(None)
                    else:
                        amounts.append(amount if code == "P" else -amount)
        rows.append({
            "Ticker": ticker, "Rows": sum(counts.values()) if filings is not None else None,
            "Purchases": counts["P"] if filings is not None else None,
            "Sales": counts["S"] if filings is not None else None,
            "Reported net shares": fsum(amounts) if amounts and None not in amounts else None,
            "Recent bp": entry["recent_bp"], "Prior bp": entry["prior_bp"],
            "Issuer score": entry["score"],
            "Notes": "Stale cache" if stale else insider_reason(entry),
        })
    return rows


def quality_points(view):
    """The metric's adjusted score already incorporates portfolio coverage."""
    parts = view.model["components"].set_index("Component")
    if "Holdings Quality" not in parts.index:
        return {}
    weight = parts.at["Holdings Quality", "Coefficient"]
    return {
        row["Metric"]: weight * row["Effective allocation"] * (row["Adjusted score"] - 5)
        if row["Adjusted score"] is not None else 0.
        for row in view.detail["metrics"].to_dict("records") if row["Component"] == "Holdings Quality"
    }


def score_snapshot(view, ticker):
    """Small, browser-local comparison baseline, never an input to scoring."""
    return dict(ticker=ticker, config=view.model["config_hash"], composite=view.model["composite"],
                points=view.model["components"].set_index("Component")["Contribution"].to_dict(),
                quality=quality_points(view))


def largest_moves(points, limit=3):
    ranked = sorted(points.items(), key=lambda p: -abs(p[1]))
    return " · ".join(f"{name} {value:+.4f}" for name, value in ranked[:limit] if abs(value) >= .00005)


def growth_notes(detail):
    quarters = detail.get("quarterly_growth")
    if quarters is None:
        return []
    result = ["Quarterly YoY"]
    ends = set()
    for metric in ("Revenue", "Net Income"):
        rows = [row for row in quarters.values() if number(row.get(metric)) is not None]
        ends.update(pd.Timestamp(row["end"]) for row in rows)
        rate = detail.get("report_growth", {}).get(f"Weighted {metric} Growth %")
        label = f"{rate:+.2%}" if rate is not None else "unavailable"
        result.append(f"{metric} {label} ({len(rows)}/{len(quarters)})" if quarters else f"{metric} unavailable")
    if ends:
        first, last = min(ends), max(ends)
        period = last.strftime("%b %Y")
        if first.to_period("M") != last.to_period("M"):
            period = first.strftime("%b" if first.year == last.year else "%b %Y") + "–" + period
        result.append("Quarter ends " + period)
    return result


def component_notes(view):
    history = view.detail["history"]
    liquidity = view.detail["liquidity"]
    issuers = view.detail["insiders"]
    covered = sum(item["score"] is not None for item in issuers.values())
    reasons = Counter(insider_reason(item) for item in issuers.values() if item["reason"])
    fee = view.result["fees"]["total"]
    flow = view.flow
    drivers = largest_moves(quality_points(view))
    notes = {
        "Holdings Quality": [f"Joint coverage {view.quality['metric_weighted_coverage']:.2%}",
                             *growth_notes(view.detail), drivers],
        "Insider Flow": [f"{covered} of {len(issuers)} issuers scored",
                         *(f"{count} with {why}" for why, count in reasons.most_common(3))],
        "Return Trend": [],
        "Risk-Adj. Return": [],
        "Expense Ratio": [f"Annual fee {fee:.3%}" if fee is not None else "Annual fee missing"],
        "Net Flows": [],
        "Liquidity": [],
    }
    if history["total_return"] is not None:
        notes["Return Trend"].append(f"{history['total_return']:+.2%} over {history['observations']} sessions")
    if history["sharpe"] is not None:
        notes["Risk-Adj. Return"].append(f"Sharpe {history['sharpe']:.2f}")
    if history["drawdown"] is not None:
        notes["Risk-Adj. Return"].append(f"Maximum drawdown {history['drawdown']:.2%}")
    for label in ("Return Trend", "Risk-Adj. Return"):
        notes[label].extend(flag.replace("_", " ") for flag in history["flags"]
                            if label == "Risk-Adj. Return" or "rate_fallback" not in flag)
    if view.detail["statuses"]["fees"] != "verified":
        notes["Expense Ratio"].append(view.detail["statuses"]["fees"].replace("_", " "))
    for months, window in view.flows["windows"].items():
        value = (f"{window['rate']:+.2%}" if window["verified"] else
                 f"{window['status'].lower()} ({window['reason'].replace('_', ' ')})")
        notes["Net Flows"].append(f"{months}M {value}")
    if flow["accel_pp"] is not None and view.result["config"]["flow_variant"] == "score":
        notes["Net Flows"].append(f"Acceleration {flow['accel_pp']:+.2f} pp")
    if "aum_discrepancy" in flow["flags"]:
        notes["Net Flows"].append("ETFdb asset changes differ from flows plus price impact")
    if "published_daily_difference" in flow["flags"]:
        notes["Net Flows"].append("ETFdb published total differs from daily sum")
    for key in ("volume", "spread"):
        pct = liquidity.get(key + "_percentile")
        if pct is not None and not liquidity.get(key + "_outside"):
            notes["Liquidity"].append(f"{key.title()} percentile {pct:.1%}")
    if view.version in ACTIVITY_VERSIONS:
        notes["Liquidity"].append(liquidity["note"])
        if view.version == STOCK_FLOW:
            mass = view.model["components"].set_index("Component").at["Insider Flow", "Reliability"]
            notes["Insider Flow"] = ["Weighted reported insider activity over 180 days",
                                     f"{covered} of {len(issuers)} issuers scored", f"{mass:.2%} of assets",
                                     *(f"{n} with {why}" for why,n in reasons.most_common())]
            if not issuers:
                notes["Insider Flow"].append("No usable Yahoo holdings")
        else:
            notes["Insider Flow"] = insider_notes32(issuers, covered)
    else:
        notes["Liquidity"].extend(flag.replace("_", " ") for flag in liquidity["flags"])
    for row in view.model["components"].to_dict("records"):
        if row["Score"] is None:
            notes[row["Component"]].append("Unavailable · adds 0 points")
    return {key: " · ".join(filter(None, items)) for key, items in notes.items()}
