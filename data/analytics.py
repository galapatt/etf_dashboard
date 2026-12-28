# -----------------------------
# File: data.py
# -----------------------------

import logging
import re
from dataclasses import asdict, replace
from functools import lru_cache
from math import fsum
from data.etf_flows import get_daily_aum, flow_metrics, from_flow_columns
from data.measurements import (
    date_only, dated, expense_decimal, fee_score, horizon_sessions, last_session,
    liquidity_metrics, number, numeric, quarterly_activity, return_metrics,
)
from data.scoring import (ACTIVITY_VERSIONS, FIXED_V3, ScoreConfig, activity_inputs, composite,
                          original_history, classification)
from data.candidate import annualized_return, market_observation, partial_liquidity

import numpy as np
from yahooquery import Ticker
import yfinance as yf
import pandas as pd
from datetime import datetime

from src.config import TRADE_WEIGHTS


USD_EQUIVALENT_MAP = {
    "CCO.TO": "CCJ",
    "NXE.TO": "NXE",
    "SU.TO": "SU",
    "CNQ.TO": "CNQ",
    "SHOP.TO": "SHOP",
}

PLAN_KEYWORDS = ['savings', '401k', '401(k)', 'retirement', 'deferred compensation', 'pension', 'plan', 'ira']
TRUST_KEYWORDS = ['trust', 'llc', 'lp', 'holding', 'family']
SPOUSE_KEYWORDS = ['spouse', 'husband', 'wife', 'child', 'son', 'daughter']
INDIRECT_RULES = (("plan", PLAN_KEYWORDS, 0.), ("spouse", SPOUSE_KEYWORDS, .4),
                  ("trust", TRUST_KEYWORDS, .75))
INDIRECT_FALLBACK = .25
DIRECT_FALLBACK = 1.


def stock_weight_policy():
    """Serializable, ordered stock policy for versioned ETF snapshots."""
    return dict(direct=dict(sorted(TRADE_WEIGHTS.items())), direct_default=DIRECT_FALLBACK,
                indirect=[(name, list(words), weight) for name, words, weight in INDIRECT_RULES],
                indirect_default=INDIRECT_FALLBACK, ownership="replace_first_substring_lower_strip_footnote_v1",
                direction="A_positive_D_negative")


# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
# Weights sourced from:
#   FCF Yield:         Novy-Marx (2013) "The Other Side of Value"
#   Shareholder Yield: Faber (2013) "Shareholder Yield"
#   Momentum (12-1):   Jegadeesh & Titman (1993) "Returns to Buying Winners"
#   Share Issuance:    Pontiff & Woodgate (2008) "Share Issuance and Cross-sectional Returns"
#   Leverage:          Fama & French (2015) five-factor model
# Absolute weights sum to 1.0; sign encodes economic direction.
FACTOR_WEIGHTS = {
    "FCF Yield":          0.35, # strongest single value factor (Novy-Marx)
    "Shareholder Yield":  0.30, # dividends + buybacks - dilution (Faber)
    "Momentum (12-1)":    0.20, # 12-1 month price momentum (Jegadeesh & Titman)
    "3Y Share Change":   -0.10, # penalize share dilution (Pontiff & Woodgate)
    "Leverage (D/E)":    -0.05, # penalize high debt (Fama & French)
}

FACTOR_THRESHOLDS = {
    #                    (bad,   neutral, good)
    "FCF Yield":         (0.005, 0.015,  0.035),  # lowered: ~2% is now market avg
    "Shareholder Yield": (0.005, 0.015,  0.040),  # lowered accordingly
    "Momentum (12-1)":   (-0.10, 0.05,   0.20),   # unchanged — still valid
    "3Y Share Change":   (0.05,  0.00,  -0.03),   # unchanged
    "Leverage (D/E)":    (2.00,  1.00,   0.40),   # unchanged
}

BUY_THRESHOLD  =  0.15   # loosened slightly
SELL_THRESHOLD = -0.20
def clamp(value: float, low: float = 0.0, high: float = 10.0) -> float:
    return max(low, min(high, value))


def parse_percent_value(value) -> float | None:
    if value is None or pd.isna(value):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    cleaned = str(value).replace("%", "").replace(",", "").strip()
    if not cleaned or cleaned.upper() == "N/A":
        return None
    try:
        return float(cleaned)
    except ValueError:
        return None


def weighted_average(values: pd.Series, weights: pd.Series | None = None) -> float | None:
    values = pd.to_numeric(values, errors="coerce")
    if weights is None:
        clean = values.dropna()
        return float(clean.mean()) if not clean.empty else None

    weights = pd.to_numeric(weights, errors="coerce")
    valid = values.notna() & weights.notna() & (weights > 0)
    if not valid.any():
        clean = values.dropna()
        return float(clean.mean()) if not clean.empty else None
    return float((values[valid] * weights[valid]).sum() / weights[valid].sum())


def fund_fees(fields):
    """Provider contract: investment expense fields are decimal fractions."""
    def read(key):
        value = fields.get(key)
        if isinstance(value, dict):
            value = value.get("raw")
        return expense_decimal(value, None if isinstance(value, str) and "%" in value else "decimal")

    total = read("annualReportExpenseRatio")
    if total is None:
        # Alternative vendor fields are only usable with explicit units.
        for key in ("netExpenseRatio", "expenseRatio"):
            value = fields.get(key)
            if value is not None:
                total = expense_decimal(value, fields.get(key + "Unit"))
                if total is not None:
                    break
    return {"total": total, "management": read("managementFee"), "exceptional": read("exceptionalExpenses")}


def get_expense_ratio(ticker: str) -> float | None:
    """Return the annual expense as a fraction, never a magnitude-based guess."""
    try:
        fees = Ticker(ticker).fund_profile[ticker]["feesExpensesInvestment"]
        total = fund_fees(fees)["total"]
        if total is not None:
            return total
    except Exception as exc:
        logging.getLogger(__name__).info("profile_unavailable %s", exc)
    try:
        return fund_fees(yf.Ticker(ticker).info or {})["total"]
    except Exception as exc:
        logging.getLogger(__name__).warning("fee_unavailable %s", exc)
        return None


finite_number = number


def canonical_ticker(value) -> str:
    if value is None or pd.isna(value):
        return ""
    ticker = str(value).strip().upper()
    return USD_EQUIVALENT_MAP.get(ticker, ticker)


QUALITY_METRIC_WEIGHTS = {
    **{name: abs(weight) * 0.6 for name, weight in FACTOR_WEIGHTS.items()},
    "Revenue Growth": 0.20,
    "Income Growth": 0.10,
    "PE Improvement": 0.10,
}
WEIGHT_TOLERANCE = 1e-9


def prepare_scoring_holdings(holdings_df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Keep portfolio exposure independent of data availability and join order."""
    holdings = holdings_df.copy().reset_index(drop=True)
    holdings["Ticker"] = holdings.get("Ticker", pd.Series(index=holdings.index, dtype=object)).map(canonical_ticker)
    duplicates = holdings.loc[holdings["Ticker"].duplicated(), "Ticker"].tolist()
    holdings = holdings.drop_duplicates("Ticker", keep="first").reset_index(drop=True)
    if "Portfolio Weight" in holdings:
        weights = holdings["Portfolio Weight"].map(finite_number)
    else:
        weights = holdings.get("Weight", pd.Series(index=holdings.index, dtype=object)).map(parse_percent_value).map(
            lambda value: value / 100 if finite_number(value) is not None else None
        )
    valid = weights.map(lambda value: finite_number(value) is not None and 0 <= value <= 1)
    holdings["Portfolio Weight"] = weights.where(valid, np.nan)
    excluded = holdings.loc[~valid | holdings["Ticker"].eq(""), "Ticker"].tolist()
    holdings.loc[holdings["Ticker"].eq(""), "Portfolio Weight"] = np.nan
    known = holdings["Portfolio Weight"].dropna()
    total = float(known.sum()) if not known.empty else None
    invalid_total = total is not None and total > 1 + WEIGHT_TOLERANCE
    provisional = bool(excluded or duplicates or invalid_total or holdings.empty or total == 0)
    reasons = []
    if excluded:
        reasons.append("Missing/invalid weights excluded: " + ", ".join(t or "unknown ticker" for t in excluded))
    if duplicates:
        reasons.append("Duplicate holding exposure counted once: " + ", ".join(duplicates))
    if invalid_total:
        reasons.append("Known portfolio weights exceed 100%; coverage and adjusted scores unavailable")
    if holdings.empty:
        reasons.append("No holdings available")
    elif total == 0:
        reasons.append("No positive portfolio weights available")
    metadata = {
        "top_ten_weight": min(float(known.nlargest(10).sum()), 1.) if total is not None and not invalid_total else None,
        "known_weight_total": total,
        "invalid_total": invalid_total,
        "provisional": provisional,
        "excluded_weight_tickers": excluded,
        "notes": "; ".join(reasons),
    }
    return holdings, metadata


def metric_coverage_result(name: str, scores, holdings: pd.DataFrame, metadata: dict,
                           component="Holdings Quality", base_allocation=0.0) -> dict:
    """Adjust one metric once, using absolute ETF weights (never normalized top-ten weights)."""
    scores = pd.Series(list(scores), index=holdings.index, dtype=object).map(finite_number)
    weights = holdings["Portfolio Weight"]
    observed = scores.notna()
    weighted = observed & weights.notna() & (weights > 0)
    covered = float(weights[weighted].sum())
    unweighted = float(scores[observed].mean()) if observed.any() else None
    observed_score = float((scores[weighted] * weights[weighted]).sum() / covered) if covered else unweighted
    coverage = min(covered, 1.0)
    adjusted = None
    status = "Provisional" if metadata["provisional"] else "Available"
    notes = [metadata["notes"]] if metadata["notes"] else []
    if metadata["invalid_total"]:
        coverage = None
        status = "Provisional / Unavailable"
        notes.append("Observed score only; invalid portfolio weight total")
    elif covered > 0:
        adjusted = 5.0 + coverage * (observed_score - 5.0)
        if metadata["provisional"]:
            notes.append("Coverage is a known lower bound; unknown weights are unexamined")
    else:
        status = "Provisional / Unavailable" if metadata["provisional"] else "Unavailable"
        if observed.any() and not (weights.notna() & (weights > 0)).any():
            coverage = None
            status = "Provisional / Unavailable"
            notes.append("Unweighted observed mean only; no usable positive portfolio weights")
        else:
            notes.append("No usable weighted observations; excluded from blend (no neutral substitution)")
            if observed.any():
                notes.append("Unweighted observed mean only; observed holdings have no usable positive weights")
    missing_data = holdings.loc[~observed, "Ticker"].tolist()
    if missing_data:
        notes.append("Unavailable observations: " + ", ".join(t or "unknown ticker" for t in missing_data))
    return {
        "Component": component, "Metric": name, "Observed score": observed_score,
        "Portfolio coverage": coverage, "Adjusted score": adjusted,
        "Base allocation": base_allocation, "Effective allocation": 0.0,
        "Status": status, "Notes": "; ".join(notes),
    }


def insider_totals(trades, days: int, today=None, *, audit=None, strict=False,
                   original=False, allow_cached=False) -> tuple[float, float] | None:
    """Use the same recent/prior transaction boundaries for the chart and score."""
    if not isinstance(trades, list):
        return None
    today = pd.Timestamp.now(tz="UTC") if today is None else pd.Timestamp(today)
    today = today.tz_localize("UTC") if today.tzinfo is None else today.tz_convert("UTC")
    recent = prior = 0.0
    for trade in trades:
        if not isinstance(trade, dict) or "ERROR" in trade or (trade.get("stale") and not allow_cached):
            return None
        trade_date = pd.to_datetime(trade.get("date"), errors="coerce", utc=True)
        if pd.isna(trade_date):
            return None
        age = (today - trade_date).total_seconds() / 86400
        if age < 0 or (original and age >= days):
            continue
        filing = pd.to_datetime(trade.get("filing_date"), errors="coerce", utc=True)
        if pd.isna(filing) and (strict or "filing_date" in trade):
            if age >= days:
                continue
            return None
        if pd.notna(filing):
            if filing > today:
                continue
            if audit is not None and age < days:
                audit["filings"].add(filing.date().isoformat())
        transactions = trade.get("non_deriv_trades")
        if age >= days and not isinstance(transactions, list):
            continue
        if not isinstance(transactions, list):
            return None
        for transaction in transactions:
            if not isinstance(transaction, dict):
                return None
            tx_date = trade_date if original else pd.to_datetime(transaction.get("date", trade_date), errors="coerce", utc=True)
            if pd.isna(tx_date):
                return None
            tx_age = (today - tx_date).total_seconds() / 86400
            if tx_age < 0 or tx_age >= days:
                continue
            if transaction.get("change") not in {"A", "D"}:
                return None
            amount = finite_number(transaction.get("amount"))
            if amount is None or amount < 0:
                return None
            try:
                signed, weight = get_weighted_shares(transaction)
            except (TypeError, ValueError, KeyError):
                return None
            weighted_amount = (int(signed) if original else signed) * weight
            if not np.isfinite(weighted_amount):
                return None
            if audit is not None:
                audit["transactions"] += 1
                if pd.notna(filing):
                    audit["filings"].add(filing.date().isoformat())
            if tx_age < days // 2:
                recent += weighted_amount
            else:
                prior += weighted_amount
    if not np.isfinite(recent + prior) or not np.isfinite(recent - prior):
        return None
    return recent, prior


def _insider_observation(trades, shares, days: int, today=None, **options) -> tuple[float, float] | None:
    """Return the holding score and signed weighted flow as a fraction of shares."""
    shares = finite_number(shares)
    if shares is None or shares <= 0:
        return None
    totals = insider_totals(trades, days, today, **options)
    if totals is None:
        return None
    recent, prior = totals
    net = (recent + prior) / shares
    score = clamp(5 + clamp(net * 10000, -2, 2)
                  + clamp((recent - prior) / shares * 10000, -1.5, 1.5))
    return score, net


def insider_holding_score(trades, shares, days: int, today=None) -> float | None:
    observation = _insider_observation(trades, shares, days, today)
    return observation[0] if observation is not None else None


def _insider_summary(holdings, observations, days, adjusted):
    if adjusted is None:
        return f"No portfolio-weighted Insider Flow score for the last {days} days."
    drivers = []
    for ticker, weight, observation in zip(holdings["Ticker"], holdings["Portfolio Weight"], observations):
        if observation is None or pd.isna(weight) or weight <= 0:
            continue
        score, net = observation
        # Contributions add up to the coverage-adjusted score minus neutral.
        impact = weight * (score - 5)
        if impact or net:
            drivers.append((ticker, impact, net))
    if not drivers:
        return f"No net weighted insider flow or trend among covered holdings in the last {days} days."
    drivers.sort(key=lambda item: (-abs(item[1]), -abs(item[2]), item[0]))
    details = []
    for ticker, impact, net in drivers[:3]:
        flow = f"{net:+.3%}" if abs(net) >= .00001 else f"{net * 100:+.2g}%" if net else "flat"
        points = f"{impact:+.3f}" if abs(impact) >= .001 else f"{impact:+.2g}" if impact else "0"
        details.append(f"{ticker} {flow} ({points} pts)")
    return (f"{days}-day weighted net flow as % of shares outstanding "
            f"(Insider Flow score impact incl. trend): {', '.join(details)}.")


def compute_insider_flow_score(stocks: dict, outstanding_shares: dict, days: int,
                              holdings_df: pd.DataFrame, today=None, *, strict=False, original=False) -> dict:
    holdings, metadata = prepare_scoring_holdings(holdings_df)
    stocks = {canonical_ticker(ticker): value for ticker, value in stocks.items()}
    outstanding_shares = {canonical_ticker(ticker): value for ticker, value in outstanding_shares.items()}
    end = pd.Timestamp.now(tz="UTC") if today is None else pd.Timestamp(today)
    observations, covered, filings, zero = [], [], [], []
    eligible = holdings.loc[holdings["Portfolio Weight"].gt(0), "Ticker"].tolist()
    for ticker in holdings["Ticker"]:
        audit = {"filings": set(), "transactions": 0}
        value = _insider_observation(stocks.get(ticker), outstanding_shares.get(ticker), days,
                                    end, audit=audit, strict=strict, original=original)
        observations.append(value)
        if value is not None and ticker in eligible:
            covered.append(ticker)
            filings.extend(f"{ticker} {date}" for date in sorted(audit["filings"]))
            if not audit["transactions"]:
                zero.append(ticker)
    scores = [item[0] if item is not None else None for item in observations]
    result = metric_coverage_result("Insider Flow", scores, holdings, metadata, "Insider Flow", 1.0)
    summary = _insider_summary(holdings, observations, days, result["Adjusted score"])
    result["Notes"] = f"{summary} {result['Notes']}".strip()
    result["Effective allocation"] = 1.0 if result["Adjusted score"] is not None else 0.0
    result.update({"Eligible issuers": ", ".join(eligible), "Covered issuers": ", ".join(covered),
                   "Zero transactions": ", ".join(zero), "Filing dates": ", ".join(filings),
                   "Transaction start": (end - pd.Timedelta(days=days)).isoformat(),
                   "Transaction end": end.isoformat()})
    return result


def score_growth_metric(value) -> float:
    if value is None or pd.isna(value):
        return 5.0
    value = float(value)
    return clamp(5.0 + value / 8.0)


def score_forward_pe_improvement(trailing_pe, forward_pe) -> float:
    if (
        trailing_pe is None
        or forward_pe is None
        or pd.isna(trailing_pe)
        or pd.isna(forward_pe)
        or float(trailing_pe) <= 0
        or float(forward_pe) <= 0
    ):
        return 5.0
    improvement = (float(trailing_pe) - float(forward_pe)) / float(trailing_pe) * 100
    return clamp(5.0 + improvement / 8.0)


def compute_quality_metrics(holdings: pd.DataFrame, factor_df: pd.DataFrame,
                            financial_growth_loader, metadata: dict, *, oriented=False,
                            multiplier=12., fixed=False, trace=None, quarterly_growth=None) -> list[dict]:
    observations = {name: [] for name in QUALITY_METRIC_WEIGHTS}
    factors = factor_df.copy()
    if oriented and factors.attrs.get("denominators"):
        evidence = pd.DataFrame(factors.attrs["denominators"]).drop_duplicates("Ticker")
        factors = factors.merge(evidence, on="Ticker", how="left", suffixes=("", "_source"))
    factors["Ticker"] = factors.get("Ticker", pd.Series(index=factors.index, dtype=object)).map(canonical_ticker)
    # Collapse duplicate lookup rows without multiplying their portfolio exposure.
    # Conflicting finite values are unavailable, rather than selected by row order.
    lookup = {}
    for ticker, rows in factors.groupby("Ticker"):
        lookup[ticker] = {}
        for name in FACTOR_WEIGHTS:
            values = rows.get(name, pd.Series(dtype=object)).map(finite_number).dropna().unique()
            lookup[ticker][name] = float(values[0]) if len(values) == 1 else None
        if oriented:
            if "Total Debt" in rows and rows["Total Debt"].map(number).eq(0).all():
                if {"Book Value", "Shares Outstanding"} <= set(rows):
                    lookup[ticker]["Leverage (D/E)"] = 0.
            # Explicit denominator data take precedence over a precomputed ratio.
            for field in ("Book Value", "Equity", "Shares Outstanding"):
                if field in rows and not all((number(x) or 0) > 0 for x in rows[field]):
                    lookup[ticker]["Leverage (D/E)"] = None
            if (lookup[ticker]["Leverage (D/E)"] or 0) < 0:
                lookup[ticker]["Leverage (D/E)"] = None

    for _, holding in holdings.iterrows():
        ticker = holding["Ticker"]
        for name, weight in FACTOR_WEIGHTS.items():
            raw = lookup.get(ticker, {}).get(name)
            signal = score_factor(raw, *FACTOR_THRESHOLDS[name]) if raw is not None else None
            direction = 1 if oriented else np.sign(weight)
            value = clamp(5 + multiplier * direction * signal) if signal is not None else None
            observations[name].append(value)
            if trace is not None and value is not None and (number(holding["Portfolio Weight"]) or 0) > 0:
                trace.append(dict(issuer=ticker, factor=name, raw=raw, signal=signal, score=value))
        growth = None
        if quarterly_growth is None and financial_growth_loader is not None and ticker:
            try:
                growth = financial_growth_loader(ticker)
            except Exception:
                pass
        for name, column in (("Revenue Growth", "Revenue"), ("Income Growth", "Net Income")):
            pct = None
            if quarterly_growth is not None:
                rate = number(quarterly_growth.get(ticker, {}).get(column))
                if rate is not None:
                    pct = 100 * rate
            elif isinstance(growth, pd.DataFrame) and column in growth:
                values = growth[column].sort_index().map(finite_number).dropna().tail(3)
                if not values.empty:
                    pct = float(values.mean())
            observations[name].append(score_growth_metric(pct) if pct is not None else None)
        trailing = finite_number(holding.get("Trailing PE"))
        forward = finite_number(holding.get("Forward PE"))
        observations["PE Improvement"].append(
            score_forward_pe_improvement(trailing, forward)
            if trailing is not None and forward is not None and trailing > 0 and forward > 0 else None
        )
    results = [metric_coverage_result(name, observations[name], holdings, metadata,
                                    base_allocation=weight)
               for name, weight in QUALITY_METRIC_WEIGHTS.items()]
    applicable = sum(row["Base allocation"] for row in results if row["Adjusted score"] is not None)
    for row in results:
        if fixed:
            row["Effective allocation"] = row["Base allocation"]
        elif row["Adjusted score"] is not None:
            row["Effective allocation"] = row["Base allocation"] / applicable
    return results


def format_score(value) -> str:
    if value is None or pd.isna(value):
        return "N/A"
    return f"{float(value):.1f}/10"


def top10_weight_pct(holdings_df: pd.DataFrame) -> float | None:
    _, metadata = prepare_scoring_holdings(holdings_df)
    value = metadata["top_ten_weight"]
    return value * 100 if value is not None else None


def _quality_summary(metrics):
    usable = [row for row in metrics if row["Adjusted score"] is not None]
    reliability = min(1., sum(row["Effective allocation"] * row["Portfolio coverage"] for row in usable))
    if not reliability:
        return None, 0.
    weighted = sum(row["Effective allocation"] * row["Portfolio coverage"] * row["Observed score"]
                   for row in usable)
    return clamp(weighted / reliability), reliability


def compute_etf_score(
    etf: str, holdings_df: pd.DataFrame, factor_df: pd.DataFrame, returns_df: pd.DataFrame,
    activity_df: pd.DataFrame, expense_ratio: float | None, stocks: dict, outstanding_shares: dict,
    days: int, financial_growth_loader=None, *, as_of=None, period=None, flows=None,
    liquidity_history=None, reference=None, config=ScoreConfig(), available=None, source_as_of=None,
    fee_details=None, fee_scenarios=None, custom_list=False, risk_free_history=None, adjusted_close=None,
    trade_venues=None, evidence31=None,
) -> dict:
    """Score a snapshot, retaining historical models plus the selected activity model.

    Callers supply point-in-time holdings, factors, growth and fees. Optional dates
    describe the supplied snapshot. Daily series are independently cut at as_of.
    """
    report = date_only(as_of if as_of is not None else pd.Timestamp.now(tz="America/New_York"))
    available = date_only(available) if available is not None else report
    source = date_only(source_as_of) if source_as_of is not None else None
    if available > report or (source is not None and source > available):
        raise ValueError("snapshot_unavailable_as_of")
    notes = []
    if config.version in ACTIVITY_VERSIONS:
        evidence31 = dict(evidence31 or {})
        # A malformed legacy comparison input cannot disable either v3.2 measurement.
        if isinstance(reference, pd.DataFrame) and {"ETF", "As Of"} <= set(reference):
            ids = reference["ETF"].astype(str).str.strip().str.upper()
            if pd.DataFrame({"ticker": ids, "day": reference["As Of"]}).duplicated().any():
                reference = None
        if isinstance(liquidity_history, pd.DataFrame) and liquidity_history.index.has_duplicates:
            liquidity_history = None
        if activity_df is not None:
            evidence31.setdefault("market32", activity_df.attrs.get("market32"))
        daily = evidence31.get("daily")
        if isinstance(daily, pd.DataFrame) and (daily.index.has_duplicates or daily.columns.has_duplicates):
            # The activity scorer reports its own duplicate-date failure.
            evidence31.update(daily32=daily, daily=None)
    holdings, coverage = prepare_scoring_holdings(holdings_df)
    growth_cache = {}

    def growth(ticker):
        if financial_growth_loader is not None and ticker not in growth_cache:
            growth_cache[ticker] = None
            growth_cache[ticker] = financial_growth_loader(ticker)
        return growth_cache.get(ticker)

    metrics = compute_quality_metrics(holdings, factor_df, growth, coverage)
    quality, quality_rel = _quality_summary(metrics)
    old_quality, old_quality_rel = quality, quality_rel
    if len(holdings_df) > 10:
        top, meta = prepare_scoring_holdings(holdings_df.head(10))
        old_quality, old_quality_rel = _quality_summary(compute_quality_metrics(top, factor_df, growth, meta))
    coverage["holdings_quality"] = {
        "observed_score": quality, "metric_weighted_coverage": quality_rel or None,
        "adjusted_score": 5 + quality_rel * (quality - 5) if quality is not None else None,
    }
    if coverage["provisional"]:
        logging.getLogger(__name__).info("provisional_weights %s %s", etf, coverage["notes"])
        notes.append("Provisional portfolio score. " + coverage["notes"])
    missing = [row["Metric"] for row in metrics if row["Adjusted score"] is None]
    if missing:
        notes.append("Unavailable quality metrics excluded from the blend — " + ", ".join(missing))

    insider_end = report + pd.Timedelta(days=1) - pd.Timedelta(microseconds=1)
    insider = compute_insider_flow_score(stocks, outstanding_shares, days, holdings_df,
                                         insider_end, strict=as_of is not None)
    metrics.append(insider)
    insider_rel = insider["Portfolio coverage"] or 0.
    if not insider_rel:
        notes.append("No verified weighted insider coverage.")

    if custom_list:
        returns = returns_df.mean(axis=1)
    elif etf in returns_df:
        returns = returns_df[etf]
    else:
        returns = pd.Series(dtype=float)
    if isinstance(returns, pd.DataFrame):
        raise ValueError("duplicate_fund_returns")
    price_end = report
    if returns_df.attrs.get("live_report_date") == report:
        price_end = min(report, date_only(returns_df.attrs["through"]))
    horizon = int(period[:-1]) if period else 1
    history = return_metrics(returns, price_end, period=period, exchange=config.exchange,
                             observations=horizon * config.observations_per_year,
                             risk_free_annual=config.risk_free_annual)
    if history["flags"]:
        logging.getLogger(__name__).info("history_validation %s %s", etf, history["flags"])
        notes.append("Return data — " + ", ".join(history["flags"]))
    duration = (period if history["horizon_return"] is not None else
                f"{history['observations']} observed sessions")
    if history["start"]:
        duration += f" ({history['start']} to {history['through']})"
    total, dd, sharpe = history["total_return"], history["drawdown"], history["sharpe"]
    trend_note = f"{total:+.2%} over {duration}" if total is not None else "No usable returns."
    risk_note = f"Sharpe-like {sharpe:.2f}, drawdown {dd:.2%}" if sharpe is not None else "Sharpe undefined."
    if dd is not None and dd <= -.25:
        notes.append(f"Large selected-period drawdown of {dd:.1%}.")

    fees = dict(fee_details or {})
    total_fee = expense_ratio if expense_ratio is not None else fees.get("total")

    def fee(value):
        return expense_decimal(value, None if isinstance(value, str) else "decimal")

    fees = {name: fee(value) for name, value in
            (("total", total_fee), ("management", fees.get("management")), ("exceptional", fees.get("exceptional")))}
    expense = fees["total"]
    if expense is None:
        notes.append("Expense ratio unavailable.")
    elif expense >= .0075:
        notes.append(f"Expense ratio is relatively high at {expense:.2%}.")
    scenarios = {key: fee_score(fee(value)) for key, value in (fee_scenarios or {}).items()}

    if flows is not None and "windows" not in flows:
        flows = from_flow_columns(flows)
    flow = flow_metrics(flows, report, scales=config.flow_scales, weights=config.flow_weights,
                        max_lag=config.max_flow_lag, exchange=config.exchange)
    liquidity = liquidity_metrics(liquidity_history, reference, report, minimum=config.min_reference,
                                  exchange=config.exchange)
    if liquidity["flag"]:
        logging.getLogger(__name__).info("%s %s", liquidity["flag"], etf)
    activity, activity_note = activity_inputs(activity_df, report)
    observed = {"Holdings Quality": quality, "Return Trend": history["trend_score"],
                "ETF Activity": activity, "Insider Flow": insider["Observed score"] if insider_rel else None,
                "Expense Ratio": fee_score(expense), "Risk-Adj. Return": history["risk_score"],
                "Net Flows": flow[config.flow_variant], "Liquidity": liquidity["score"]}
    reliability = {"Holdings Quality": quality_rel, "Insider Flow": insider_rel,
                   "Return Trend": history["reliability"], "Risk-Adj. Return": history["reliability"]}
    details = {"Holdings Quality": "Metric-weighted coverage applied once.",
               "Insider Flow": insider["Notes"], "Return Trend": trend_note,
               "ETF Activity": activity_note, "Risk-Adj. Return": risk_note,
               "Expense Ratio": f"{expense:.3%} annual expense" if expense is not None else "Missing disclosure.",
               "Net Flows": ", ".join(filter(None, [flow["method"], flow["direction"], flow["change"], *flow["flags"]])),
               "Liquidity": liquidity["flag"] or f"{liquidity['reference_count']} reference funds"}

    # Replay the original model on the available source history, without repeating I/O.
    old_returns = returns_df.attrs.get("original_returns", {}).get(etf)
    old_returns = pd.Series(old_returns, dtype=float) if old_returns is not None else returns
    if not old_returns.empty and not isinstance(old_returns.index, pd.RangeIndex):
        old_returns = dated(old_returns).loc[:price_end]
    old_trend, old_risk = original_history(old_returns)
    old_activity, old_note = activity_inputs(activity_df, report, original=True)
    old_insider = compute_insider_flow_score(stocks, outstanding_shares, days, holdings_df.head(10),
                                             insider_end, original=True)
    old_rel = old_insider["Portfolio coverage"] or 0.
    old_inputs = {**observed, "Holdings Quality": old_quality, "Return Trend": old_trend, "Risk-Adj. Return": old_risk,
                  "Insider Flow": old_insider["Observed score"] if old_rel else None, "ETF Activity": old_activity}
    old_notes = {**details, "ETF Activity": old_note, "Insider Flow": old_insider["Notes"],
                 "Return Trend": f"{old_returns.count()} sessions, legacy penalty below 60",
                 "Risk-Adj. Return": "Original drawdown starts after the first daily return."}
    versions = {"original_v1": composite(old_inputs, {"Holdings Quality": old_quality_rel, "Insider Flow": old_rel},
                                         notes=old_notes, config=replace(config, version="original_v1"))}
    for version in ("v1", "v2"):
        versions[version] = composite(observed, reliability, config=replace(config, version=version), notes=details)
    trace = []
    fixed_metrics = compute_quality_metrics(holdings, factor_df, growth, coverage, oriented=True,
                                            multiplier=config.factor_multiplier, fixed=True, trace=trace)
    fixed_quality, joint = _quality_summary(fixed_metrics)
    metric_weight = sum(row["Base allocation"] for row in fixed_metrics if row["Adjusted score"] is not None)
    quality_info = dict(observed_score=fixed_quality, metric_weighted_coverage=joint,
                        available_metric_weight=metric_weight, constituent_weight=coverage["known_weight_total"],
                        adjusted_score=5 + joint * (fixed_quality - 5) if joint else None)
    by_issuer = {canonical_ticker(t): value for t, value in stocks.items()}
    shares = {canonical_ticker(t): value for t, value in outstanding_shares.items()}
    market = {t: market_observation(by_issuer.get(t), shares.get(t), report, days, config, trade_venues)
              for t in holdings["Ticker"]}
    market_metric = metric_coverage_result("Insider Flow", [market[t]["score"] for t in holdings["Ticker"]],
                                           holdings, coverage, "Insider Flow", 1.)
    market_rel = market_metric["Portfolio coverage"] or 0.
    market_metric["Effective allocation"] = 1. if market_rel else 0.
    market_metric["Notes"] = "Verified open-market trades. " + market_metric["Notes"]
    market_metric.update({key: insider[key] for key in ("Eligible issuers", "Transaction start", "Transaction end")})
    covered = [t for t in holdings.loc[holdings["Portfolio Weight"].gt(0), "Ticker"] if market[t]["score"] is not None]
    market_metric["Covered issuers"] = ", ".join(covered)
    market_metric["Zero transactions"] = ", ".join(t for t in covered if not market[t]["counts"])
    market_metric["Filing dates"] = ", ".join(f"{t} {dt}" for t in covered for dt in sorted(set(market[t]["filing_dates"])))
    candidate_returns = returns
    if adjusted_close is None and activity_df is not None:
        adjusted_close = activity_df.attrs.get("adjusted_close")
    has_close = adjusted_close is not None and not adjusted_close.empty
    if has_close:
        close = numeric(dated(adjusted_close)).loc[:price_end]
        grid = horizon_sessions("1Y", last_session(price_end, config.exchange), config.exchange)
        candidate_returns = close.where(close > 0).reindex(grid).pct_change(fill_method=None).iloc[1:]
    v3_history = return_metrics(candidate_returns, price_end, period="1Y", exchange=config.exchange,
                                observations=config.observations_per_year, risk_free_annual=config.risk_free_annual,
                                candidate=config, risk_free_history=risk_free_history)
    if not has_close:
        v3_history["basis"] = returns_df.attrs.get("price_basis","Supplied daily returns")
    v3_liquidity = partial_liquidity(liquidity_history, reference, report, config)
    v3_observed = {**observed, "Holdings Quality": fixed_quality, "Return Trend": v3_history["trend_score"],
                   "Risk-Adj. Return": v3_history["risk_score"], "Liquidity": v3_liquidity["score"],
                   "Insider Flow": market_metric["Observed score"] if market_rel else None}
    v3_rel = {"Holdings Quality": joint, "Insider Flow": market_rel, "Liquidity": v3_liquidity["reliability"],
              "Return Trend": v3_history["reliability"], "Risk-Adj. Return": v3_history["reliability"]}
    period_note = (f"{v3_history['observations']} sessions, {v3_history['start']} to {v3_history['through']}"
                   if v3_history["observations"] else "No current adjusted returns")
    v3_notes = {**details, "Holdings Quality": f"Available metric weight {metric_weight:.1%}, joint coverage {joint:.1%}.",
                "Return Trend": period_note, "Risk-Adj. Return": period_note + ". " + ", ".join(v3_history["flags"]),
                "Liquidity": ", ".join(v3_liquidity["flags"]) or "Both reference distributions available.",
                "Insider Flow": market_metric["Notes"]}
    versions["v3"] = composite(v3_observed, v3_rel, config=replace(config, version="v3"), notes=v3_notes)
    from data.model31 import score31
    inputs31 = dict(
        config=config,evidence=evidence31,report=report,end=price_end,holdings=holdings_df,
        # Only v3.1 uses the reconciled filing window. Keep the full cache for historical models.
        factors=factor_df,growth=growth,
        stocks=(evidence31 or {}).get("indexed_filings", stocks),
        shares=outstanding_shares,days=days,
        returns=returns,close=adjusted_close,rates=risk_free_history,expense=expense,
        reference=reference,liquidity=liquidity_history,venues=trade_venues)
    versions["v3.1"], candidate31, meta31 = score31(**inputs31)
    details = {"v3.1": candidate31}
    if config.version in ACTIVITY_VERSIONS:
        versions[config.version], details[config.version], meta31 = score31(**inputs31, symbol32=etf)
    candidate_metrics = pd.DataFrame([*fixed_metrics, market_metric]).astype(object)
    candidate_metrics = candidate_metrics.where(candidate_metrics.notna(), None)
    if config.version == "v3":
        coverage["holdings_quality"] = quality_info
        notes = [note for note in notes if note.startswith(("Provisional", "Expense"))]
        if metric_weight < 1 - 1e-12:
            notes.append("Missing quality metrics retain their fixed weights and add no evidence.")
        if not market_rel:
            notes.append("No verified weighted open-market coverage.")
        notes.extend(v3_history["flags"] + v3_liquidity["flags"])
    if config.version in details:
        selected_detail = details[config.version]
        coverage={**meta31,"holdings_quality":selected_detail["quality"]}
        notes=[versions[config.version]["evidence_state"], *selected_detail["issues"]]
        notes.extend(f"{k} · {v}" for k,v in selected_detail["missing"].items() if v)
    selected = versions[config.version]
    overall = selected["composite"]
    if selected["review"]:
        notes.insert(0, f"Review coverage of {selected['effective_coverage']:.1%} (below {config.review_threshold:.0%}).")
    label = classification(overall)
    frame = pd.DataFrame(metrics).astype(object)
    return {
        **selected, "version": config.version, "versions": versions, "label": label, "config": asdict(config),
        # Undated API callers historically use score as a one-place display value.
        "score": round(overall, 1) if as_of is None and overall is not None and config.version not in FIXED_V3 else overall,
        "alerts": notes or ["No major watchouts from the first-pass score model."],
        "metrics": details[config.version]["metrics"] if config.version in details else (
            candidate_metrics if config.version == "v3" else frame.where(frame.notna(), None)),
        **details,
        "coverage": coverage,
        "v3": dict(history=v3_history, liquidity=v3_liquidity, quality=quality_info,
                   metrics=candidate_metrics, factors=trace, insiders=market, selected_cagr=annualized_return(history, period)),
        "provisional": coverage["provisional"], "history": history, "flow": flow, "liquidity": liquidity,
        "fees": fees, "fee_scenarios": scenarios, "period": period,
        "report_date": report.date().isoformat() if as_of is not None else None,
        "available": available.date().isoformat(), "source_as_of": source.date().isoformat() if source is not None else None,
    }


def score_funds(records, *, config=ScoreConfig(), reference=None):
    """Score independent snapshots with an external reference and unique fund/date keys."""
    results = {}
    for record in records:
        ticker = record["etf"].strip().upper()
        key = (ticker, date_only(record["as_of"]).date().isoformat())
        if key in results:
            raise ValueError("duplicate_fund_date")
        results[key] = compute_etf_score(**record, config=config, reference=reference)
    return results


def get_usd_fx_rate(currency: str) -> float:
    """Return 1.0 for USD, otherwise fetch live rate from yfinance."""
    if currency == "USD":
        return 1.0
    try:
        fx_ticker = f"{currency}USD=X"
        rate = yf.Ticker(fx_ticker).fast_info["lastPrice"]
        if rate and rate > 0:
            return float(rate)
    except Exception:
        pass
    print(f"[WARN] Could not fetch FX rate for {currency}, skipping ticker")
    return None   # type: ignore # caller should return None and skip the ticker

# ─────────────────────────────────────────────
# SINGLE TICKER EXTRACTION
# ─────────────────────────────────────────────
def extract_factors(ticker_symbol: str, *, capture31=False) -> dict | None:
    try:
        ticker = yf.Ticker(ticker_symbol)
        info   = ticker.info

        financial_currency = info.get("financialCurrency", "USD")
        fx_rate = get_usd_fx_rate(financial_currency)
        if fx_rate is None:
            return None

        market_cap = info.get("marketCap", 0) or 0
        if market_cap == 0:
            print(f"[SKIP] {ticker_symbol}: no market cap")
            return None

        sector = info.get("sector", "Unknown")

        # ── Dividend Yield ──────────────────────────────────────────────
        dividend_yield = (info.get("dividendYield", 0) or 0) / 100

# ── Cashflow: prefer quarterly (TTM), fall back to annual (1Y) ──
        cashflow_q = ticker.quarterly_cashflow
        cashflow_a = ticker.cashflow   # annual, fetched lazily only if needed

        # Determine which cashflow source to use
        use_quarterly = cashflow_q is not None and not cashflow_q.empty
        use_annual    = not use_quarterly and cashflow_a is not None and not cashflow_a.empty

        if use_quarterly:
            cf        = cashflow_q
            n_periods = 4       # sum 4 quarters = TTM
        elif use_annual:
            cf        = cashflow_a
            n_periods = 1       # take most recent annual year
        else:
            cf        = None
            n_periods = 0

        cf_source = "quarterly (TTM)" if use_quarterly else "annual (1Y fallback)" if use_annual else "unavailable"
        print(f"[INFO] {ticker_symbol}: cashflow source = {cf_source}")

        buyback_yield  = None
        dilution_yield = None
        fcf_yield      = None

        if cf is not None:

            def ttm_sum(df, rows, n):
                """
                Sum first n periods for any matched row labels.
                Returns None  if NO rows exist at all (truly missing data).
                Returns None  if rows exist but every cell is NaN (entirely empty).
                Returns float if at least one real value exists — remaining NaNs treated as 0.
                """
                matched = [r for r in rows if r in df.index]
                if not matched:
                    return None                      # no rows at all → NaN
                vals = df.loc[matched].iloc[:, :n]
                if vals.isna().all().all():
                    return None                      # rows present but all empty → NaN
                return float(vals.fillna(0).values.flatten().sum())

            # ── Buyback / Dilution ─────────────────────────────────────
            if "Net Common Stock Issuance" in cf.index:
                raw = cf.loc["Net Common Stock Issuance"].iloc[:n_periods] # type: ignore
                if raw.isna().all(): # type: ignore
                    buyback_sum  = None
                    dilution_sum = None
                else:
                    raw          = raw.fillna(0)
                    buyback_sum  = float(abs(raw[raw < 0].sum())) # type: ignore
                    dilution_sum = float(raw[raw > 0].sum()) # type: ignore
            else:
                buyback_rows  = ["Repurchase Of Capital Stock", "Repurchase Of Stock",
                                  "Purchase Of Stock"]
                issuance_rows = ["Issuance Of Capital Stock", "Common Stock Issuance"]
                buyback_sum   = ttm_sum(cf, buyback_rows, n_periods) # type: ignore
                if buyback_sum is None:
                        print(f"[MISSING] {ticker_symbol}: none of {buyback_rows} found in cashflow")
                else:
                    buyback_sum = abs(buyback_sum)
                dilution_sum  = ttm_sum(cf, issuance_rows, n_periods) # type: ignore
                if dilution_sum is None:
                    print(f"[MISSING] {ticker_symbol}: none of {issuance_rows} found in cashflow")
                else:
                    dilution_sum = abs(dilution_sum)

            if buyback_sum is not None:
                buyback_yield = (buyback_sum * fx_rate) / market_cap
            if dilution_sum is not None:
                dilution_yield = (dilution_sum * fx_rate) / market_cap

            # ── FCF Yield ──────────────────────────────────────────────
            if "Free Cash Flow" in cf.index:
                raw_fcf = cf.loc["Free Cash Flow"].iloc[:n_periods] # type: ignore
                if raw_fcf.isna().all(): #type: ignore
                    print(f"[MISSING] {ticker_symbol}: 'Free Cash Flow' row exists but all NaN")
                    fcf_yield = None
                else:
                    fcf_ttm   = float(raw_fcf.fillna(0).sum()) * fx_rate # type: ignore
                    fcf_yield = fcf_ttm / market_cap
            elif "Operating Cash Flow" in cf.index:
                raw_ocf = cf.loc["Operating Cash Flow"].iloc[:n_periods] # type: ignore
                if raw_ocf.isna().all(): # type: ignore
                    print(f"[MISSING] {ticker_symbol}: no FCF or Operating Cash Flow rows found")
                    fcf_yield = None
                else:
                    ocf   = float(raw_ocf.fillna(0).sum()) * fx_rate # type: ignore
                    capex = ttm_sum(cf, ["Capital Expenditure", "Purchase Of PPE"], n_periods) # type: ignore
                    fcf_yield = (ocf - abs((capex or 0) * fx_rate)) / market_cap

        # ── Shareholder Yield ──────────────────────────────────────────
        # Use 0 for missing buyback/dilution so a valid dividend still produces
        # a result. Only return None if ALL three components are absent.
        _bk = buyback_yield  or 0.0
        _dl = dilution_yield or 0.0
        if dividend_yield == 0 and buyback_yield is None and dilution_yield is None:
            shareholder_yield = None
        else:
            shareholder_yield = dividend_yield + _bk - _dl

        # ── Share Count Change (true 3-year) ───────────────────────────
        shares       = ticker.get_shares_full()
        share_factor = None
        if shares is not None and len(shares) >= 36:
            share_factor = float(shares.iloc[-1] / shares.iloc[-36] - 1)
        elif shares is not None and len(shares) >= 12:
            share_factor = float(shares.iloc[-1] / shares.iloc[-12] - 1)
        # print(f"{ticker_symbol} share count change: {share_factor:.2%} over {len(shares)} months")

        # ── Price Momentum (12-1 month) ────────────────────────────────
        hist     = ticker.history(period="13mo")
        momentum = None
        if hist is not None and len(hist) >= 252:
            price_12m_ago = hist["Close"].iloc[0]
            price_1m_ago  = hist["Close"].iloc[-21]
            if price_12m_ago > 0:
                momentum = float(price_1m_ago / price_12m_ago - 1)

        # ── Leverage (Debt / Equity) ───────────────────────────────────
        total_debt   = info.get("totalDebt", None)
        total_equity = info.get("bookValue", None)
        shares_out   = info.get("sharesOutstanding", None)
        leverage     = None
        if total_debt and total_equity and shares_out and total_equity > 0:
            equity_total = total_equity * shares_out
            leverage     = total_debt * fx_rate / equity_total

        evidence={}
        if capture31:
            from data.public31 import issuer
            try:
                evidence["_source31"]=issuer(ticker_symbol,ticker=ticker)[1]
            except Exception as exc:
                logging.getLogger(__name__).warning("issuer_evidence_missing %s %s",ticker_symbol,exc)
        return {
            **evidence,
            "Ticker":            ticker_symbol,
            "Sector":            sector,
            "Dividend Yield":    dividend_yield,
            "Buyback Yield":     buyback_yield,     # None = no data, not 0
            "Dilution Yield":    dilution_yield,    # None = no data, not 0
            "Shareholder Yield": shareholder_yield, # None = all components absent
            "FCF Yield":         fcf_yield,         # None = no data, not 0
            "3Y Share Change":   share_factor,
            "Momentum (12-1)":   momentum,
            "Leverage (D/E)":    leverage,
            "Total Debt": total_debt, "Book Value": total_equity, "Shares Outstanding": shares_out,
        }

    except Exception as e:
        print(f"[ERROR] {ticker_symbol}: {e}")
        return None

# ─────────────────────────────────────────────
# SCORING
# ─────────────────────────────────────────────
def score_factor(value: float, bad: float, neutral: float, good: float) -> float:
    """
    Map a raw factor value to [-1, +1] using fixed anchors.
    Clamps outside the bad/good range.
    """
    if value is None or np.isnan(value):
        return 0.0   # neutral for missing data

    if good > bad:   # higher is better (FCF yield, momentum)
        if value >= good:    return  1.0
        if value <= bad:     return -1.0
        if value >= neutral: return  (value - neutral) / (good - neutral)
        return                      -(neutral - value) / (neutral - bad)
    else:            # lower is better (leverage, share dilution)
        if value <= good:    return  1.0
        if value >= bad:     return -1.0
        if value <= neutral: return  (neutral - value) / (neutral - good)
        return                      -(value - neutral) / (bad - neutral)


def compute_factor_scores(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    for factor, (bad, neutral, good) in FACTOR_THRESHOLDS.items():
        if factor == "Shareholder Yield":
            df[f"s_{factor}"] = df.apply(
                lambda row: score_factor(
                    0.0 if (row["Shareholder Yield"] is None and row["Dividend Yield"] == 0)
                    else row["Shareholder Yield"],
                    bad, neutral, good
                ), axis=1
            )
        else:
            df[f"s_{factor}"] = df[factor].apply(
                lambda v: score_factor(v, bad, neutral, good)
            )

    df["Factor Score"] = sum(
        df[f"s_{factor}"] * weight
        for factor, weight in FACTOR_WEIGHTS.items()
    )

    return df

def get_signal(score: float) -> str:
    if score >  BUY_THRESHOLD:  return "BUY"
    if score < SELL_THRESHOLD:  return "SELL"
    return "HOLD"

# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
def run_factor_model(tickers: list[str]) -> pd.DataFrame:
    records = [extract_factors(t,capture31=True) for t in tickers]
    sources={r["Ticker"]:r.pop("_source31") for r in records if r and "_source31" in r}
    df = pd.DataFrame([r for r in records if r is not None])

    if df.empty:
        return pd.DataFrame(columns=["Ticker", "Sector", "Dividend Yield", "Buyback Yield",
                                     "Dilution Yield", *FACTOR_WEIGHTS, "Factor Score", "Signal"])

    df = compute_factor_scores(df)
    # Keep the extra source fields out of the legacy stock table and its export.
    evidence = ["Total Debt", "Book Value", "Shares Outstanding"]
    if set(evidence) <= set(df):
        df.attrs["denominators"] = df[["Ticker", *evidence]].to_dict("records")
        df = df.drop(columns=evidence)
    df["Signal"] = df["Factor Score"].apply(get_signal)
    df = df.sort_values("Factor Score", ascending=False).reset_index(drop=True)
    df.attrs["sources31"]=sources

    return df


def get_etf_trading_activity(etf: str, years: int = 2, *, as_of=None, exchange="XNYS",
                             shares=None, activity32=False, daily=None) -> pd.DataFrame:
    """Fetch an extra quarter for QoQ and its preceding exchange close."""
    etf = canonical_ticker(etf)
    end = last_session(as_of, exchange)
    report = date_only(as_of if as_of is not None else pd.Timestamp.now(tz="America/New_York"))
    first = (end.to_period("Q") - 4 * years - 1).start_time
    start = last_session(first - pd.Timedelta(days=1), exchange)
    if activity32:
        from data.market32 import yahoo_market
        try:
            market = yahoo_market(etf, start, end)
        except Exception as exc:
            logging.getLogger(__name__).warning("daily_market_unavailable %s %s", etf, exc)
            return pd.DataFrame()
        try:
            assets = daily["Ending AUM"] if daily is not None else pd.Series(dtype=float)
            result = quarterly_activity(market, assets, report, shares=shares, exchange=exchange)
            result = result.tail(years * 4).reset_index(drop=True)
        except Exception as exc:
            logging.getLogger(__name__).warning("quarterly_display_unavailable %s %s", etf, exc)
            result = pd.DataFrame()
        result.attrs.update(market32=market, adjusted_close=market["Adj Close"],
                            dollar_volume=market.Close * market.Volume)
        return result
    try:
        market = yf.download(etf, start=start.date().isoformat(),
                             end=(end + pd.Timedelta(days=1)).date().isoformat(),
                             auto_adjust=False, progress=False)
        if market.empty:
            return pd.DataFrame()
        if isinstance(market.columns, pd.MultiIndex):
            market = market.droplevel(1, axis=1)
        # Provider close and volume are already on a common split basis.
        result = quarterly_activity(dated(market).loc[:end], get_daily_aum(etf), report,
                                    shares=shares, exchange=exchange)
        result = result.tail(years * 4).reset_index(drop=True)
        # Reuse the same total-return series for v3 trend, risk and quarter diagnostics.
        result.attrs["adjusted_close"] = market["Adj Close"]
        result.attrs["dollar_volume"] = market["Close"] * market["Volume"]
        result.attrs["market32"] = dated(market).loc[:end]
        return result
    except Exception as exc:
        logging.getLogger(__name__).warning("activity_unavailable %s %s", etf, exc)
        return pd.DataFrame()


def yahoo_top_ten(etf):
    rows = yf.Ticker(etf).get_funds_data().top_holdings.copy()
    return rows.sort_index().sort_values("Holding Percent", ascending=False, kind="stable").head(10)


def known_etf(symbol):
    """Confirm ETF identity from Yahoo even if its daily history is temporarily unavailable."""
    try:
        info = yf.Ticker(symbol).info
        return info.get("symbol") == symbol and info.get("quoteType") == "ETF"
    except Exception:
        return False


def get_top_holdings(etf):
    """
    Get the top holdings for a given ETF.

    Args:
        etf (str): ETF ticker symbol
    Returns:
        holdings (list[str]): list of top ten holdings' ticker symbols
    """
    info = yf.Ticker(etf)
    holdings = info.get_funds_data().top_holdings # type: ignore
    holdings.sort_values(by='Holding Percent', ascending=False, inplace=True)
    return [canonical_ticker(holding) for holding in holdings.index.tolist()]

def get_daily_prices(tickers: list[str], period: str, freq: str) -> pd.DataFrame:
    """
    Get the top holdings for a given ETF.

    Args:
        etf (str): ETF ticker symbol
    Returns:
        holdings (list[str]): list of top ten holdings' ticker symbols
    """
    # Download adjusted close prices
    data = yf.download(tickers, period = period, auto_adjust=True)['Close'] # type: ignore
    data.dropna(axis=1, how='all', inplace=True) # type: ignore

    # interval = "Daily" or "Weekly" from dropdown
    if freq == "Weekly":
        # Resample weekly using last price and compute pct_change
        data = data.resample('W').last()
    elif freq == "Monthly":
        # Resample monthly using last price and compute pct_change
        data = data.resample('M').last()

    returns = data.pct_change(fill_method=None).dropna(how="all")

    return returns # type: ignore


def get_daily_returns(holdings: list[str], period: str, *, as_of=None, exchange="XNYS"):
    """Compute per-symbol returns before alignment. Adjusted prices include fees."""
    tickers = Ticker(holdings)
    end = last_session(as_of, exchange)
    grid = horizon_sessions(period, end, exchange)
    try:
        hist = tickers.history(start=grid[0].date().isoformat(),
                               end=(end + pd.Timedelta(days=1)).date().isoformat(), interval="1d")
    except Exception as exc:
        logging.getLogger(__name__).warning("price_history_unavailable %s", exc)
        return pd.DataFrame(), ["Price history unavailable."]
    if not isinstance(hist, pd.DataFrame) or hist.empty:
        return pd.DataFrame(), ["Price history unavailable."]
    hist = hist.reset_index()
    if not {"date", "symbol", "adjclose"} <= set(hist):
        return pd.DataFrame(), ["Adjusted price history unavailable."]
    try:
        profiles = tickers.fund_profile
    except Exception:
        profiles = {}
    current, legacy, fees, warnings = {}, {}, {}, []
    for symbol in dict.fromkeys(holdings):
        frame = hist.loc[hist["symbol"] == symbol, ["date", "adjclose"]].copy()
        if frame.empty:
            warnings.append(f"No price data for {symbol}, skipped.")
            continue
        frame["date"] = frame["date"].map(date_only)
        try:
            prices = numeric(dated(frame.set_index("date")["adjclose"]))
        except ValueError:
            warnings.append(f"Duplicate price dates for {symbol}, skipped.")
            continue
        prices = prices.where(prices > 0)
        current[symbol] = prices.reindex(grid).pct_change(fill_method=None).iloc[1:]
        profile = profiles.get(symbol) if isinstance(profiles, dict) else None
        fields = profile.get("feesExpensesInvestment") if isinstance(profile, dict) else None
        fees[symbol] = fund_fees(fields or {})
        # The comparison alone retains v1's first-close start and second fee deduction.
        old = prices.loc[grid[1]:end].pct_change(fill_method=None)
        fee = fees[symbol]["total"]
        if fee is not None and 0 < fee < 1:
            old = (1 + old) * (1 - fee) ** (1 / 252) - 1
        legacy[symbol] = old.dropna().to_dict()
    result = pd.DataFrame(current)
    result.attrs.update(original_returns=legacy, fees=fees, through=end, price_basis="Adjusted close total return")
    if as_of is None:
        result.attrs["live_report_date"] = date_only(pd.Timestamp.now(tz="America/New_York"))
    return result, warnings


def validate_and_classify_ticker(ticker: str, min_days: int = 10) -> tuple[bool, bool]:
    """
    Validate a ticker and classify whether it is an ETF or a stock.

    Args:
        ticker (str): Ticker symbol (e.g. 'AAPL', 'SPY')
        min_days (int): Minimum price history rows required

    Returns:
        valid (bool): True if ticker is valid, False otherwise
        etf (bool): True if ticker is an ETF, False if stock
    """
    valid, etf = False, False
    try:
        t = yf.Ticker(ticker)

        # 1️⃣ Hard validity check (price history)
        hist = t.history(period="1y", interval="1d")

        if hist.empty or len(hist) < min_days:
            return valid, etf

        valid = True

        # 2️⃣ Asset classification
        info = t.info or {}
        quote_type = str(info.get("quoteType") or "").upper()
        type_disp = str(info.get("typeDisp") or "").upper()
        fund_family = info.get("fundFamily")
        category = info.get("category")

        if quote_type == "ETF" or type_disp == "ETF" or fund_family or category:
            etf = True

        if not etf:
            try:
                fund_data = t.get_funds_data()
                etf = bool(getattr(fund_data, "description", None) or getattr(fund_data, "top_holdings", None) is not None)
            except Exception:
                pass

        return valid, etf

    except Exception as e:
        return False, False

def get_min_transaction_size(dots: pd.DataFrame) -> int:
    """Dynamically determine minimum transaction size so there are at most 50 dots."""
    thresholds = [500, 1000, 2500, 5000, 10000, 25000, 50000, 100000]
    for threshold in thresholds:
        if len(dots[dots['weighted_shares'].abs() >= threshold]) <= 50:
            return threshold
    return thresholds[-1]


def get_indirect_weight(indirect_nature: str) -> float:
    # Strip footnote references like (3) before matching
    text = re.sub(r'\(\d+\)', '', indirect_nature).lower().strip()

    for _, keywords, weight in INDIRECT_RULES:
        if any(k in text for k in keywords):
            return weight
    return INDIRECT_FALLBACK


def get_weighted_shares(nd_trade: dict) -> tuple[float, float]:
    """
    Calculate the weighted shares for a non-derivative trade based on its amount, transaction code, and ownership type.
    For direct ownership, apply the weight from TRADE_WEIGHTS based on the transaction code.
    For indirect ownership, apply a weight based on the nature of the indirect ownership (e.g., plan, trust, spouse).
    """
    amount = float(nd_trade['amount']) if nd_trade['amount'] else 0
    signed = amount if nd_trade['change'] == "A" else -amount

    if nd_trade.get('ownership_type') == 'I':
        weight = get_indirect_weight(nd_trade.get('indirect_nature', ''))
        # print(f"Indirect nature: '{nd_trade.get('indirect_nature', '')}', weight: {weight}")
        return signed, weight

    return signed, TRADE_WEIGHTS.get(nd_trade.get('transaction_code', 'P'), DIRECT_FALLBACK)


def weighted_transaction(trade, scale=1.):
    """One stock coefficient, then one split conversion on raw Table I shares."""
    signed, weight = get_weighted_shares(trade)
    if (number(signed) is None or number(weight) is None or weight < 0
            or abs(signed) != number(trade["amount"]) or (signed > 0) != (trade["change"] == "A")):
        raise ValueError("helper_contract")
    weighted = number(signed * weight * scale)
    if weighted is None:
        raise ValueError("invalid_weighted_shares")
    return signed, weight, weighted


def flow_buckets(dated_shares, through, days):
    """Sum already weighted shares by calendar age for both stock bars and ETF."""
    parts = [[], []]
    for day, weighted in dated_shares:
        age = (through - day).days
        if 0 <= age < days:
            parts[int(age >= days // 2)].append(weighted)
    return fsum(parts[0]), fsum(parts[1]), len(parts[0]) + len(parts[1])


@lru_cache(maxsize=4096)
def _chart_date(value):
    try:
        stamp = pd.Timestamp(value)
        return None if pd.isna(stamp) else stamp.date()
    except (ValueError, TypeError, OverflowError):
        return None


def chart_transactions(filings, through):
    """Yield usable Form 4 rows for both plots, independent of score eligibility."""
    for filing in filings or []:
        if not isinstance(filing, dict) or "ERROR" in filing:
            continue
        filed = _chart_date(str(filing.get("filing_date") or ""))
        trades = filing.get("non_deriv_trades")
        if (filed and filed > through) or not isinstance(trades, list):
            continue
        for trade in trades:
            # Older HTML caches also contain holdings with no transaction fields.
            if not isinstance(trade, dict) or trade.get("change") not in ("A", "D"):
                continue
            day = _chart_date(str(trade.get("date", filing.get("date")) or ""))
            if day is None or day > through:
                continue
            amount = finite_number(trade.get("amount"))
            if amount is None or amount <= 0:
                continue
            try:
                signed, _, weighted = weighted_transaction(trade)
            except (TypeError, ValueError, KeyError, AttributeError):
                continue
            if weighted:
                yield filing, day, signed, weighted


def transactions_to_cumm_ts(insider_trades: list[dict], net_shares: float, start_date: str | None = None) -> tuple[pd.DataFrame, pd.DataFrame, list]:
    """
    Convert transaction dictionaries into a cumulative buy/sell time series.

    Args:
        insider_trades (list[dict]): list of transaction records (dictionaries)
        net_shares (float): total net shares traded
        start_date (str | None): ISO date string (YYYY-MM-DD) to filter trades from.
                                 Defaults to earliest trade date if None.

    Returns:
        pd.DataFrame: indexed by date with cumulative shares (daily time series)
        pd.DataFrame: dots data for individual transactions
        list: quarter_ranges: list of (start,end) tuples for each quarter in the data
    """

    INSIDER_ROLES = {
        "ceo", "cfo", "coo", "cto", "president", "director", "general counsel"
    }

    end_date = datetime.today().date()
    cleaned_trades = []
    for filing, day, signed, weighted in chart_transactions(insider_trades, end_date):
        role = filing.get("role") or ""
        cleaned_trades.append({
            "accession_number": filing.get("accession_number") or "",
            "insider": filing.get("reporter_name") or "",
            "role": ", ".join(map(str, role)) if isinstance(role, list) else str(role),
            "date": day, "shares": signed, "weighted_shares": weighted,
            "url": filing.get("url") or "",
        })
    if not cleaned_trades:
        return pd.DataFrame(), pd.DataFrame(), []
    records = pd.DataFrame(cleaned_trades)
    parsed_start = datetime.strptime(start_date, "%m/%d/%Y").date() if start_date else records["date"].min()

    records = records[records["date"] >= parsed_start]

    daily = (
        records.groupby("date")["weighted_shares"]
        .sum()
        .rename("net_shares")
        .to_frame()
    )

    full_idx = pd.date_range(start=parsed_start, end=end_date, freq="D").date
    daily = daily.reindex(full_idx, fill_value=0)
    daily["cum_shares"] = daily["net_shares"].cumsum()

    dots = (
        records
        .groupby(["date", "accession_number", "url", "insider", "role"], as_index=False)
        .agg({"shares": "sum", "weighted_shares": "sum"})
    )

    dots['cum_shares'] = dots.weighted_shares.cumsum()
    min_size = get_min_transaction_size(dots)
    dots_filtered = dots[(dots['weighted_shares'].abs() >= min_size) | dots['role'].str.lower().str.strip().isin(INSIDER_ROLES)]

    quarters = pd.date_range(start=parsed_start, end=end_date, freq='QS')
    quarter_ranges = [(q, q + pd.offsets.QuarterEnd()) for q in quarters]

    return daily.reset_index().rename(columns={"index": "date"}), dots_filtered, quarter_ranges
