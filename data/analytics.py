# -----------------------------
# File: data.py
# -----------------------------

import re

import numpy as np
from yahooquery import Ticker
import yfinance as yf
import pandas as pd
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
ETF_ACTIVITY_CURRENT_QUARTER_MIN_DAY = 60


def clamp(value: float, low: float = 0.0, high: float = 10.0) -> float:
    return max(low, min(high, value))


def should_use_last_completed_quarter(as_of: pd.Timestamp | None = None) -> bool:
    as_of = (as_of or pd.Timestamp.today()).normalize()
    quarter_start = as_of.to_period("Q").start_time.normalize()
    quarter_day = (as_of - quarter_start).days + 1
    return quarter_day < ETF_ACTIVITY_CURRENT_QUARTER_MIN_DAY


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


def get_expense_ratio(ticker: str) -> float | None:
    """Return annual ETF expense ratio as a decimal, e.g. 0.0065 for 0.65%."""
    try:
        profile = Ticker(ticker).fund_profile
        ticker_profile = profile.get(ticker) if isinstance(profile, dict) else None
        fees = ticker_profile.get("feesExpensesInvestment", {}) if isinstance(ticker_profile, dict) else {}
        value = fees.get("annualReportExpenseRatio")
        if value is not None:
            return float(value)
    except Exception:
        pass

    try:
        info = yf.Ticker(ticker).info or {}
        for key in ("annualReportExpenseRatio", "netExpenseRatio", "expenseRatio"):
            value = info.get(key)
            if value is not None:
                return float(value)
    except Exception:
        pass

    return None


def compute_insider_flow_score(stocks: dict, outstanding_shares: dict, days: int) -> tuple[float, str]:
    recent_flow = 0.0
    prior_flow = 0.0
    covered = 0
    today = pd.Timestamp.now()

    for ticker, trades in stocks.items():
        if not trades:
            continue

        covered += 1
        for trade in trades:
            trade_date = pd.to_datetime(trade.get("date"), errors="coerce")
            if pd.isna(trade_date):
                continue

            num_days = (today - trade_date).days
            if num_days >= days:
                continue

            weighted_amount = 0.0
            for nd_trade in trade.get("non_deriv_trades", []):
                signed, weight = get_weighted_shares(nd_trade)
                weighted_amount += signed * weight

            if num_days < days // 2:
                recent_flow += weighted_amount
            else:
                prior_flow += weighted_amount

    shares_base = sum(
        float(v) for v in outstanding_shares.values()
        if v is not None and not pd.isna(v) and float(v) > 0
    )
    flow_pct = (recent_flow + prior_flow) / shares_base * 100 if shares_base else 0.0
    acceleration = recent_flow - prior_flow

    score = 5.0 + clamp(flow_pct * 100, -2.0, 2.0) + clamp(acceleration / shares_base * 10000 if shares_base else 0, -1.5, 1.5)
    if covered == 0:
        return 4.5, "No insider-flow coverage yet"

    direction = "net buying" if recent_flow + prior_flow > 0 else "net selling" if recent_flow + prior_flow < 0 else "flat flow"
    trend = "improving" if acceleration > 0 else "worsening" if acceleration < 0 else "stable"
    return clamp(score), f"{direction}; recent trend {trend}; {covered} holdings covered"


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


def compute_growth_quality_score(holdings_df: pd.DataFrame, financial_growth_loader) -> tuple[float | None, str]:
    rows = []
    for _, holding in holdings_df.iterrows():
        ticker = holding.get("Ticker")
        if not ticker:
            continue

        weight = parse_percent_value(holding.get("Weight"))
        trailing_pe = holding.get("Trailing PE")
        forward_pe = holding.get("Forward PE")

        try:
            growth_df = financial_growth_loader(ticker)
        except Exception:
            growth_df = pd.DataFrame()

        revenue_growth = None
        income_growth = None
        if growth_df is not None and not growth_df.empty:
            if "Revenue" in growth_df.columns:
                revenue_growth = growth_df["Revenue"].dropna().tail(3).mean()
            if "Net Income" in growth_df.columns:
                income_growth = growth_df["Net Income"].dropna().tail(3).mean()

        revenue_score = score_growth_metric(revenue_growth)
        income_score = score_growth_metric(income_growth)
        pe_score = score_forward_pe_improvement(trailing_pe, forward_pe)
        combined = revenue_score * 0.5 + income_score * 0.25 + pe_score * 0.25
        rows.append({
            "score": combined,
            "weight": weight,
            "has_growth": revenue_growth is not None or income_growth is not None,
        })

    if not rows:
        return None, "Growth/valuation coverage unavailable"

    score_df = pd.DataFrame(rows)
    score = weighted_average(score_df["score"], score_df["weight"])
    coverage = score_df["has_growth"].mean() * 100
    return score, f"20% revenue growth / 10% income growth / 10% PE improvement; {coverage:.0f}% growth-data coverage"


def format_score(value) -> str:
    if value is None or pd.isna(value):
        return "N/A"
    return f"{float(value):.1f}/10"


def top10_weight_pct(holdings_df: pd.DataFrame) -> float | None:
    if "Weight" not in holdings_df.columns:
        return None
    weights = holdings_df["Weight"].head(10).apply(parse_percent_value)
    clean_weights = pd.to_numeric(weights, errors="coerce").dropna()
    return float(clean_weights.sum()) if not clean_weights.empty else None


def top10_average_factor_score(holdings_df: pd.DataFrame, factor_df: pd.DataFrame) -> tuple[float | None, float | None]:
    if "Ticker" not in holdings_df.columns or "Ticker" not in factor_df.columns:
        return None, None
    if "Factor Score" not in factor_df.columns:
        return None, None

    top10_tickers = holdings_df["Ticker"].head(10).dropna().tolist()
    factor_rows = factor_df[factor_df["Ticker"].isin(top10_tickers)]
    if factor_rows.empty:
        return None, None

    avg_raw = pd.to_numeric(factor_rows["Factor Score"], errors="coerce").dropna().mean()
    if pd.isna(avg_raw):
        return None, None
    return float(avg_raw), clamp(5.0 + float(avg_raw) * 12.0)


def interpolate_score(value: float, start_value: float, end_value: float, start_score: float, end_score: float) -> float:
    if end_value == start_value:
        return start_score
    position = (value - start_value) / (end_value - start_value)
    return start_score + position * (end_score - start_score)


def score_top10_concentration(top10_weight_pct: float | None) -> float | None:
    if top10_weight_pct is None or pd.isna(top10_weight_pct):
        return None

    value = max(0.0, min(float(top10_weight_pct), 100.0))
    if value < 20:
        return interpolate_score(value, 0, 20, 100, 90)
    if value <= 35:
        return interpolate_score(value, 20, 35, 89, 70)
    if value <= 50:
        return interpolate_score(value, 35, 50, 69, 45)
    if value <= 65:
        return interpolate_score(value, 50, 65, 44, 25)
    return interpolate_score(value, 65, 100, 24, 0)


def score_holding_breadth(holding_count) -> float | None:
    if holding_count is None or pd.isna(holding_count):
        return None

    count = max(float(holding_count), 1.0)
    return min(np.log(count) / np.log(200) * 100, 100.0)


def compute_diversification_score(holdings_df: pd.DataFrame) -> tuple[float, str]:
    top10_concentration_pct = top10_weight_pct(holdings_df)
    holding_count = None
    if "Number of Holdings" in holdings_df.columns:
        counts = pd.to_numeric(holdings_df["Number of Holdings"], errors="coerce").dropna()
        if not counts.empty:
            holding_count = float(counts.iloc[0])

    concentration_score = score_top10_concentration(top10_concentration_pct)
    breadth_score = score_holding_breadth(holding_count)

    if concentration_score is None and breadth_score is None:
        return 5.0, "Diversification data unavailable"

    if concentration_score is None:
        diversification_score = breadth_score
        note = f"Breadth only: {holding_count:.0f} holdings, log score {breadth_score:.0f}/100"
    elif breadth_score is None:
        diversification_score = concentration_score
        note = f"Concentration only: top 10 are {top10_concentration_pct:.1f}% of fund, score {concentration_score:.0f}/100"
    else:
        diversification_score = concentration_score * 0.6 + breadth_score * 0.4
        note = (
            f"Top 10 weight {top10_concentration_pct:.1f}% of fund "
            f"(concentration {concentration_score:.0f}/100); "
            f"{holding_count:.0f} holdings (breadth {breadth_score:.0f}/100); "
            "60% concentration / 40% breadth"
        )

    return clamp(diversification_score / 10.0), note


def compute_etf_score(
    etf: str,
    holdings_df: pd.DataFrame,
    factor_df: pd.DataFrame,
    returns_df: pd.DataFrame,
    activity_df: pd.DataFrame,
    expense_ratio: float | None,
    stocks: dict,
    outstanding_shares: dict,
    days: int,
    financial_growth_loader=None,
) -> dict:
    notes = []
    score_rows = []

    holdings = holdings_df.copy()
    if "Weight" in holdings.columns:
        weights = holdings["Weight"].apply(parse_percent_value)
    else:
        weights = None

    if "Ticker" in holdings.columns and "Ticker" in factor_df.columns:
        factor_source = factor_df.merge(
            holdings[["Ticker", "Weight"]] if "Weight" in holdings.columns else holdings[["Ticker"]],
            on="Ticker",
            how="left",
        )
        factor_weights = factor_source["Weight"].apply(parse_percent_value) if "Weight" in factor_source.columns else None
        factor_score_raw = weighted_average(factor_source.get("Factor Score", pd.Series(dtype=float)), factor_weights)
    else:
        factor_score_raw = weighted_average(factor_df.get("Factor Score", pd.Series(dtype=float)), weights)
    factor_score = clamp(5.0 + (factor_score_raw or 0.0) * 12.0)
    factor_note = "Weighted by ETF holdings when weights are available"
    if factor_score_raw is None:
        factor_score = 5.0
        factor_note = "Factor model coverage is limited"
        notes.append("Factor data coverage is limited.")

    if financial_growth_loader is not None:
        growth_score, growth_note = compute_growth_quality_score(holdings, financial_growth_loader)
    else:
        growth_score, growth_note = None, "Growth/valuation data unavailable"

    if growth_score is None:
        holdings_quality_score = factor_score
        notes.append("Growth/valuation data is unavailable for holdings quality.")
    else:
        holdings_quality_score = factor_score * 0.6 + growth_score * 0.4

    top10_factor_raw, top10_factor_score = top10_average_factor_score(holdings, factor_df)
    holdings_quality_parts = [f"Top-10 avg quality {format_score(holdings_quality_score)}"]
    if top10_factor_score is not None:
        holdings_quality_parts.append(f"avg factor {format_score(top10_factor_score)}")
    if top10_factor_raw is not None:
        holdings_quality_parts.append(f"raw factor {top10_factor_raw:.2f}")
    if growth_score is not None:
        holdings_quality_parts.append(f"growth/valuation {format_score(growth_score)}")
    holdings_quality_parts.append(
        "60% factor / 20% revenue / 10% income / 10% PE improvement"
        if growth_score is not None
        else f"Factor only; {growth_note}"
    )
    holdings_quality_note = "; ".join(holdings_quality_parts)
    score_rows.append({"Component": "Holdings Quality", "Weight": "25%", "Score": round(holdings_quality_score, 1), "Notes": holdings_quality_note})

    diversification_score, diversification_note = compute_diversification_score(holdings)
    if diversification_note == "Diversification data unavailable":
        notes.append("Diversification score could not be loaded.")
    score_rows.append({"Component": "Diversification", "Weight": "7%", "Score": round(diversification_score, 1), "Notes": diversification_note})

    etf_return = returns_df[etf] if etf in returns_df.columns else returns_df.mean(axis=1)
    total_return = ((1 + etf_return.dropna()).prod() - 1) * 100 if not etf_return.dropna().empty else 0.0
    return_score = clamp(5.0 + total_return / 8.0)
    if len(etf_return.dropna()) < 60:
        return_score = clamp(return_score - 0.75)
        notes.append("Price history is short, so return signals are less mature.")
    score_rows.append({"Component": "Return Trend", "Weight": "18%", "Score": round(return_score, 1), "Notes": f"{total_return:.1f}% return over selected period"})

    insider_score, insider_note = compute_insider_flow_score(stocks, outstanding_shares, days)
    score_rows.append({"Component": "Insider Flow", "Weight": "14%", "Score": round(insider_score, 1), "Notes": insider_note})

    if activity_df is not None and not activity_df.empty:
        latest_activity = activity_df.iloc[-1]
        prior_activity = activity_df.iloc[-2] if len(activity_df) > 1 else None
        latest_quarter = latest_activity.get("Quarter", "latest quarter")
        prior_quarter = prior_activity.get("Quarter", "prior quarter") if prior_activity is not None else "prior quarter"
        qoq = latest_activity.get("QoQ Volume Change %")
        quarter_return = latest_activity.get("Quarter Return %")
        avg_volume_pct = latest_activity.get("Avg Daily Volume % Current Shares Out")
        activity_score = 5.0
        activity_score += clamp(float(qoq or 0) / 25.0, -1.5, 1.5)
        activity_score += clamp(float(quarter_return or 0) / 8.0, -1.5, 1.5)
        activity_score += clamp(float(avg_volume_pct or 0), 0.0, 1.0)
        activity_note = (
            f"QoQ volume {float(qoq or 0):.1f}% ({latest_quarter} vs {prior_quarter}), "
            f"quarter return {float(quarter_return or 0):.1f}% ({latest_quarter})"
        )
    else:
        activity_score = 4.5
        activity_note = "ETF activity table unavailable"
        notes.append("ETF trading activity could not be loaded.")
    score_rows.append({"Component": "ETF Activity", "Weight": "15%", "Score": round(clamp(activity_score), 1), "Notes": activity_note})

    if expense_ratio is None:
        expense_score = 5.0
        expense_note = "Expense ratio unavailable"
        notes.append("Expense ratio could not be loaded.")
    else:
        expense_pct = expense_ratio * 100
        expense_score = clamp(10.0 - expense_pct * 8.0)
        expense_note = f"{expense_pct:.2f}% annual expense ratio"
        if expense_pct >= 0.75:
            notes.append(f"Expense ratio is relatively high at {expense_pct:.2f}%.")
    score_rows.append({"Component": "Expense Ratio", "Weight": "13%", "Score": round(expense_score, 1), "Notes": expense_note})

    clean_returns = etf_return.dropna()
    if clean_returns.empty or clean_returns.std() == 0:
        risk_adjusted_score = 5.0
        risk_adjusted_note = "Insufficient return history for Sharpe/drawdown"
        notes.append("Risk-adjusted return history is limited.")
    else:
        annual_return = clean_returns.mean() * 252
        annual_vol = clean_returns.std() * np.sqrt(252)
        sharpe_like = annual_return / annual_vol if annual_vol else 0.0
        cumulative = (1 + clean_returns).cumprod()
        drawdown = cumulative / cumulative.cummax() - 1
        max_drawdown = float(drawdown.min() * 100)
        sharpe_score = clamp(5.0 + sharpe_like * 1.8)
        drawdown_score = clamp(10.0 + max_drawdown / 4.0)
        risk_adjusted_score = (sharpe_score * 0.6) + (drawdown_score * 0.4)
        risk_adjusted_note = f"Sharpe-like {sharpe_like:.2f}; max drawdown {max_drawdown:.1f}%"
        if max_drawdown <= -25:
            notes.append(f"Large selected-period drawdown of {max_drawdown:.1f}%.")
    score_rows.append({"Component": "Risk-Adj. Return", "Weight": "8%", "Score": round(clamp(risk_adjusted_score), 1), "Notes": risk_adjusted_note})

    score_df = pd.DataFrame(score_rows)
    weights_map = {
        "Holdings Quality": 0.25,
        "Return Trend": 0.18,
        "ETF Activity": 0.15,
        "Insider Flow": 0.14,
        "Expense Ratio": 0.13,
        "Risk-Adj. Return": 0.08,
        "Diversification": 0.07,
    }
    overall = sum(row["Score"] * weights_map[row["Component"]] for row in score_rows)

    if overall >= 7.5:
        label = "Constructive"
    elif overall >= 6.0:
        label = "Mixed / Positive"
    elif overall >= 4.5:
        label = "Neutral / Watch"
    else:
        label = "Caution"

    return {
        "score": round(overall, 1),
        "label": label,
        "components": score_df,
        "alerts": notes[:4] or ["No major watchouts from the first-pass score model."],
    }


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
def extract_factors(ticker_symbol: str) -> dict | None:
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

        return {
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
    records = [extract_factors(t) for t in tickers]
    df = pd.DataFrame([r for r in records if r is not None])

    if df.empty:
        raise ValueError("No valid tickers returned data.")

    df = compute_factor_scores(df)
    df["Signal"] = df["Factor Score"].apply(get_signal)
    df = df.sort_values("Factor Score", ascending=False).reset_index(drop=True)

    return df


def get_current_etf_shares_outstanding(ticker: yf.Ticker, latest_price: float | None) -> float | None:
    """Return current ETF shares outstanding, using AUM/price as a fallback."""
    try:
        info = ticker.info or {}
    except Exception:
        info = {}

    for key in ("sharesOutstanding", "impliedSharesOutstanding"):
        value = info.get(key)
        if value and value > 0:
            return float(value)

    total_assets = info.get("totalAssets") or info.get("netAssets")
    nav_or_price = info.get("navPrice") or latest_price
    if total_assets and nav_or_price and nav_or_price > 0:
        return float(total_assets) / float(nav_or_price)

    try:
        fast_info = ticker.fast_info
        value = fast_info.get("shares") if hasattr(fast_info, "get") else None
        if value and value > 0:
            return float(value)
    except Exception:
        pass

    return None


def get_etf_trading_activity(etf: str, years: int = 2) -> pd.DataFrame:
    """Summarize quarterly ETF trading activity from price and volume data."""
    columns = [
        "Quarter",
        "Total Shares Traded",
        "Volume % Current Shares Out",
        "Avg Daily Volume",
        "Avg Daily Volume % Current Shares Out",
        "QoQ Volume Change %",
        "Total Dollar Volume",
        "Avg Daily Dollar Volume",
        "Quarter Return %",
    ]
    etf = USD_EQUIVALENT_MAP.get(etf, etf)
    end = pd.Timestamp.today().normalize()
    start = end - pd.DateOffset(years=years)

    try:
        ticker = yf.Ticker(etf)
        market_data = yf.download(
            etf,
            start=start.strftime("%Y-%m-%d"),
            end=(end + pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
            auto_adjust=True,
            progress=False,
        )

        if market_data.empty:
            return pd.DataFrame(columns=columns)

        if isinstance(market_data.columns, pd.MultiIndex):
            close = market_data["Close"].iloc[:, 0]
            volume = market_data["Volume"].iloc[:, 0]
        else:
            close = market_data["Close"]
            volume = market_data["Volume"]

        daily = pd.DataFrame({
            "Close": close,
            "Volume": volume,
        }).dropna()
        daily.index = pd.to_datetime(daily.index).tz_localize(None)
        daily["Dollar Volume"] = daily["Close"] * daily["Volume"]
        shares_outstanding = get_current_etf_shares_outstanding(
            ticker,
            float(daily["Close"].iloc[-1]) if not daily.empty else None,
        )

        quarterly = daily.resample("QE").agg({
            "Volume": ["sum", "mean"],
            "Dollar Volume": ["sum", "mean"],
            "Close": ["first", "last"],
        }).dropna()
        quarterly.columns = [
            "Total Shares Traded",
            "Avg Daily Volume",
            "Total Dollar Volume",
            "Avg Daily Dollar Volume",
            "Start Price",
            "End Price",
        ]
        if should_use_last_completed_quarter(end):
            current_quarter = end.to_period("Q")
            quarterly = quarterly[quarterly.index.to_period("Q") < current_quarter]

        if quarterly.empty:
            return pd.DataFrame(columns=columns)

        quarterly["Volume % Current Shares Out"] = (
            quarterly["Total Shares Traded"] / shares_outstanding * 100
            if shares_outstanding else None
        )
        quarterly["Avg Daily Volume % Current Shares Out"] = (
            quarterly["Avg Daily Volume"] / shares_outstanding * 100
            if shares_outstanding else None
        )
        quarterly["QoQ Volume Change %"] = quarterly["Total Shares Traded"].pct_change() * 100
        quarterly["Quarter Return %"] = (
            quarterly["End Price"] / quarterly["Start Price"] - 1
        ) * 100
        quarterly["Quarter"] = quarterly.index.to_period("Q").astype(str)

        result = quarterly.tail(years * 4)
        return result[columns].reset_index(drop=True)

    except Exception as e:
        print(f"[ERROR] {etf}: could not summarize ETF trading activity: {e}")
        return pd.DataFrame(columns=columns)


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
    return [USD_EQUIVALENT_MAP.get(holding, holding) for holding in holdings.index.tolist()]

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

    returns = data.pct_change().dropna()

    return returns # type: ignore


def get_daily_returns(holdings: list[str], period: str) -> tuple[pd.DataFrame,list]:  
    """
    Fetches daily returns for each ticker between start_date and end_date,
    adjusting for expense ratios if available.

    Args:
        tickers (Ticker): yahooquery.Ticker object containing tickers to fetch.
        start_date (str): Start date in 'YYYY-MM-DD' format.
        end_date (str): End date in 'YYYY-MM-DD' format.

    Returns:
        pd.DataFrame: DataFrame with daily returns for each symbol.
        list: Warnings encountered during data retrieval.
    """

    tickers = Ticker(holdings)
    warnings = []
    hist = tickers.history(period = period, interval="1d")

    hist = hist.reset_index()[["symbol", "date", "adjclose"]]
    fund_profiles = tickers.fund_profile

    result = pd.DataFrame()

    for symbol, _ in fund_profiles.items():
        df = hist[hist["symbol"] == symbol].copy()
        if df.empty:
            warnings.append(f"No price data for {symbol}, skipped.")
            continue
        
        # if securities are in different timezones, normalize to date only
        df['date']=pd.to_datetime(df['date'],utc=True).dt.tz_convert(None).dt.date
        df = df.set_index("date").sort_index()

        # Price relative to first date
        df["ret"] = df["adjclose"].pct_change()

        # Expense ratio adjustment (annual, so prorate daily)
        exp_ratio = None
        if fund_profiles.get(symbol) and type(fund_profiles.get(symbol))==dict and "feesExpensesInvestment" in fund_profiles[symbol]:
            exp_ratio = fund_profiles[symbol]["feesExpensesInvestment"].get("annualReportExpenseRatio", 0) # type: ignore
            
        if exp_ratio and exp_ratio > 0:
            daily_drag = (1 - exp_ratio) ** (1 / 252)
            df["ret"] = (1 + df["ret"]) * daily_drag - 1

        result[symbol] = df["ret"].dropna(axis=0)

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
    
    if any(k in text for k in PLAN_KEYWORDS):
        return 0.0    # automatic, no signal
    if any(k in text for k in SPOUSE_KEYWORDS):
        return 0.4    # household decision but independent, moderate discount
    if any(k in text for k in TRUST_KEYWORDS):
        return 0.75   # controlled entity, strong but slight discount
    return 0.25       # unknown indirect, cautious default

def get_weighted_shares(nd_trade: dict) -> tuple[int, float]:
    """
    Calculate the weighted shares for a non-derivative trade based on its amount, transaction code, and ownership type.
    For direct ownership, apply the weight from TRADE_WEIGHTS based on the transaction code.
    For indirect ownership, apply a weight based on the nature of the indirect ownership (e.g., plan, trust, spouse).
    """
    amount = int(nd_trade['amount']) if nd_trade['amount'] else 0
    signed = amount if nd_trade['change'] == "A" else -amount

    if nd_trade.get('ownership_type') == 'I':
        weight = get_indirect_weight(nd_trade.get('indirect_nature', ''))
        # print(f"Indirect nature: '{nd_trade.get('indirect_nature', '')}', weight: {weight}")
        return signed, weight
    
    return signed, TRADE_WEIGHTS.get(nd_trade.get('transaction_code', 'P'), 1.0)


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
    
    cleaned_trades = []
    for trd in insider_trades:
        if "ERROR" in trd:
            continue
        trd_info = {
            "accession_number": trd['accession_number'],
            "insider": trd['reporter_name'],
            "role": ", ".join(trd['role']) if type(trd['role']) is list else trd['role'],
            "date": trd['date']
        }
        trd_amount, trd_weighted = 0, 0
        for nd_trade in trd['non_deriv_trades']:
            signed, weight = get_weighted_shares(nd_trade)
            if weight == 0:
                continue
            trd_amount += signed
            trd_weighted += signed * weight

        if trd_amount == 0 and trd_weighted == 0:
            continue  # skip trades with no meaningful activity

        trd_info['shares'] = trd_amount           # raw shares for hover
        trd_info['weighted_shares'] = trd_weighted # weighted for cumulative chart
        trd_info['url'] = trd['url']
        cleaned_trades.append(trd_info)

    records = pd.DataFrame(cleaned_trades)
    records["date"] = pd.to_datetime(records["date"], utc=True).dt.date

    parsed_start = datetime.strptime(start_date, "%m/%d/%Y").date() if start_date else records["date"].min()
    end_date = datetime.today().date()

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
