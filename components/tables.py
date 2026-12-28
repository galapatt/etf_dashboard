import pandas as pd
import yfinance as yf
from functools import lru_cache
import math
import logging
import re

import requests
from data.analytics import canonical_ticker, finite_number
from data.measurements import dated, horizon_sessions, last_session, numeric


def human_format(num):
    num = finite_number(num)
    if num is None:
        return "N/A"
    if num >= 1_000_000_000:
        return f"{num/1_000_000_000:.2f}B"
    elif num >= 1_000_000:
        return f"{num/1_000_000:.2f}M"
    elif num >= 1_000:
        return f"{num/1_000:.2f}K"
    else:
        return str(num)
    
def color_scale(value, alpha=0.4) -> str:
    """
    Apply color scaling for specific columns 
    
    Args:
        value (float): Value between -1 and +1 (should be percentage change for trailing vs forward PE, or price vs target price).
        alpha (float): Opacity level for the color.
    
    Returns: 
        str: RGBA color string.
    """
    # value ∈ [-1, +1] for -100% to +100%
    value = max(-1, min(1, value))  # clip
    if value >= 0:
        # white → green
        green = int(255 - (255 * (1 - value)))
        return f"rgba(0, {green}, 0,  {alpha})"
    else:
        # red → white
        red = int(255 - (255 * (1 + value)))
        return f"rgba({red}, 0, 0,  {alpha})"


def is_fund_like(ticker: str) -> bool:
    try:
        info = yf.Ticker(ticker).info or {}
    except Exception:
        return False

    quote_type = str(info.get("quoteType") or "").upper()
    type_disp = str(info.get("typeDisp") or "").upper()
    return (
        quote_type in {"ETF", "MUTUALFUND"}
        or type_disp in {"ETF", "MUTUAL FUND", "MUTUALFUND"}
        or bool(info.get("fundFamily"))
        or bool(info.get("category"))
    )


@lru_cache(maxsize=128)
def get_fund_holding_count(ticker: str) -> int | None:
    ticker = (ticker or "").strip().upper()
    if not ticker or not is_fund_like(ticker):
        return None

    try:
        info = yf.Ticker(ticker).info or {}
        for key in ("holdingsCount", "numberOfHoldings", "totalHoldings", "numHoldings"):
            value = info.get(key)
            if value is not None and not pd.isna(value):
                return int(float(str(value).replace(",", "")))
    except Exception:
        pass

    try:
        from data.fund_overlap import get_fund_overlap

        for reference_fund in ("SPY", "VTI", "QQQ"):
            if ticker == reference_fund:
                continue

            overlap = get_fund_overlap(ticker, reference_fund)
            if overlap.fund1_holdings is not None:
                return int(overlap.fund1_holdings)
    except Exception:
        pass

    try:
        response = requests.get(
            f"https://stockanalysis.com/etf/{ticker.lower()}/holdings/",
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=10,
        )
        if not response.ok:
            return None

        match = re.search(r"total of\s+([0-9,]+)\s+individual holdings", response.text, re.IGNORECASE)
        if match:
            return int(match.group(1).replace(",", ""))
    except Exception:
        pass

    return None

def get_top_holdings_with_performance(etf_ticker, stock_list, n=10, *, yahoo_holdings=None):
    """
    Get top N holdings of an ETF with 1-year and 5-year performance.

    Args:
        etf_ticker (str): ETF ticker symbol.
        stock_list (list): List of stock tickers to use instead of ETF holdings.
        n (int): Number of top holdings to retrieve.

    Returns:
        pd.DataFrame: DataFrame containing holdings, weights, and performance.
        dict: conditional formatting rules for Dash DataTable. 
    """
    if etf_ticker in stock_list:
        etf = yf.Ticker(etf_ticker)
        fund_holding_count = get_fund_holding_count(etf_ticker)
    
        try:
            # Get holdings
            holdings = (etf.get_funds_data().top_holdings if yahoo_holdings is None else yahoo_holdings)
            df = pd.DataFrame(holdings)
        except Exception:
            raise ValueError(f"Could not retrieve holdings for {etf_ticker}")
        
        df = df.sort_values("Holding Percent", ascending=False).head(n).reset_index(drop=False)
        df.rename(columns={'Symbol': 'Ticker', 'Holding Percent': 'Weight'}, inplace=True)
        df["Portfolio Weight"] = pd.to_numeric(df["Weight"], errors="coerce")
        df['Weight'] = df['Weight'].apply(
            lambda v: f"{v*100:.2f}%" if pd.notna(v) else "N/A"
        )
        df["Number of Holdings"] = fund_holding_count
    else:
        df = pd.DataFrame({"Ticker": stock_list})
        df = df.head(n).reset_index(drop=True)
        df['Weight'] = None
        df["Portfolio Weight"] = None
        df["Number of Holdings"] = df["Ticker"].apply(get_fund_holding_count)
    df["Ticker"] = df["Ticker"].map(canonical_ticker)
    # Calculate performance for each holding
    end = last_session()
    grids = {years: horizon_sessions(f"{years}Y", end) for years in (1, 3, 5)}
    
    performances = []
    quarterly_growth = {}
    for ticker in df["Ticker"]:
        stock = yf.Ticker(ticker)
        try:
            hist = stock.history(start=grids[5][0].date().isoformat(), auto_adjust=True)
            prices = numeric(dated(hist["Close"])) if "Close" in hist else pd.Series(dtype=float)
        except Exception as exc:
            logging.getLogger(__name__).warning("holding_prices_unavailable %s %s", ticker, exc)
            prices = pd.Series(dtype=float)
        returns = {}
        for years, grid in grids.items():
            window = prices.reindex(grid)
            returns[f"{years}Y Return"] = (float(window.iloc[-1] / window.iloc[0] - 1)
                                           if (window > 0).all() else None)

        # Reuse this statement for the quarterly report without adding a Yahoo call.
        income_stmt = None
        try:
            income_stmt = stock.quarterly_income_stmt
            if income_stmt is not None and not income_stmt.empty and "Total Revenue" in income_stmt.index:
                revenue = income_stmt.loc["Total Revenue"].map(finite_number).dropna()
                recent_revenue = revenue.iloc[0] if not revenue.empty else None
            else:
                recent_revenue = None
        except Exception:
            recent_revenue = None
        if isinstance(income_stmt, pd.DataFrame) and not income_stmt.empty:
            try:
                quarterly_growth[ticker] = dict(latest_quarter_growth(income_stmt),
                                                retrieved=pd.Timestamp.now(tz="UTC").isoformat())
            except (ValueError, TypeError, OverflowError) as exc:
                logging.getLogger(__name__).warning("quarterly_growth_unavailable %s %s", ticker, exc)

        # --- Get target price and rating ---
        try:
            info = stock.info or {}
        except Exception as exc:
            logging.getLogger(__name__).warning("holding_metadata_unavailable %s %s", ticker, exc)
            info = {}
        target_price = info.get('targetMeanPrice',None)
        current_price = info.get('currentPrice',None)
        pe_ratio = info.get('trailingPE', None)
        forward_pe = info.get('forwardPE', None)
        rec = info.get('recommendationKey', None)
        total_shares = info.get('sharesOutstanding', None)
        performances.append({
            **returns,
            "Recent Revenue": recent_revenue,
            "Current Price": current_price,
            "Target Price": target_price,
            "Recommendation": rec,
            "Trailing PE": pe_ratio,
            "Forward PE": forward_pe,
            "Total Shares": total_shares
        })
    
    perf_df = pd.DataFrame(performances)
    df = pd.concat([df, perf_df], axis=1)
    df.attrs["quarterly_growth"] = quarterly_growth

    # Formatting
    df["Recent Revenue"] = df["Recent Revenue"].apply(human_format) # type: ignore
    style_rules = get_conditional_formatting(df)

    return df, style_rules


def get_conditional_formatting(df: pd.DataFrame):
    """
    Generate conditional formatting rules for Dash DataTable based on performance.

    Args:
        df (pd.DataFrame): DataFrame containing performance columns.
    Returns:
        list: list of style dictionaries for Dash DataTable.
    """
    px_pct_diff = (df["Target Price"] - df["Current Price"]) / df["Current Price"]
    inv_pe_pct_diff = -(df["Forward PE"] - df["Trailing PE"]) / df["Trailing PE"] 

    style_rules = [{
        "if": {"row_index": "odd"},
        "backgroundColor": "rgb(38, 38, 38)", # type: ignore
    }]
    for i, _ in df.iterrows():
        value = px_pct_diff[i] # type: ignore
        if value is None or (isinstance(value, float) and math.isnan(value)):
            continue
        color = color_scale(value)
        style_rules.append({
            "if": {"row_index": i, "column_id": "Current Price"},
            "backgroundColor": color,
            'color': 'white'
        })
        style_rules.append({
            "if": {"row_index": i, "column_id": "Target Price"},
            "backgroundColor": color,
            'color': 'white'
        })

        value = inv_pe_pct_diff[i] # type: ignore
        if value is None or (isinstance(value, float) and math.isnan(value)):
            continue
        color = color_scale(value)
        style_rules.append({
            "if": {"row_index": i, "column_id": "Trailing PE"},
            "backgroundColor": color,
            'color': 'white'
        })
        style_rules.append({
            "if": {"row_index": i, "column_id": "Forward PE"},
            "backgroundColor": color,
            'color': 'white'
        })

    return style_rules


def reconciled_revenue(statement):
    """Require an exact match for each period used outside scoring."""
    rows = ("Gross Profit", "Cost Of Revenue", "Operating Revenue")
    if not all(row in statement.index for row in rows):
        return None
    revenue = statement.loc["Gross Profit"] + statement.loc["Cost Of Revenue"]
    return revenue.where(revenue.eq(statement.loc["Operating Revenue"])).sort_index()


def latest_quarter_growth(statement):
    """Latest reported quarter versus its fiscal anniversary, in fractional units."""
    if statement.index.has_duplicates or not isinstance(statement.columns, pd.DatetimeIndex):
        return {}
    periods = dated(statement.dropna(axis=1, how="all").T).T
    if periods.empty:
        return {}
    end = periods.columns[-1]
    # Allow a 53-week year, but never use an adjacent quarter or bridge missing years.
    prior = [d for d in periods.columns if abs((end - d).days - 365) <= 14]
    if len(prior) != 1:
        return {}
    start = prior[0]
    pair = periods[[start, end]]
    result = {"end": str(end.date()), "prior": str(start.date())}
    for metric, row in (("Revenue", "Total Revenue"), ("Net Income", "Net Income")):
        values = pair.loc[row].map(finite_number) if row in pair.index else None
        if metric == "Revenue" and (values is None or values.isna().all()):
            values = reconciled_revenue(pair)
        if values is None:
            continue
        base, current = map(finite_number, values)
        if base and current is not None:
            result[metric] = finite_number((current - base) / abs(base))
    return result


def fetch_yoy_financials(ticker: str) -> pd.DataFrame:
    """
    Pull annual income statement and compute YoY % growth
    for Revenue and Net Income.
    """

    yf_ticker = yf.Ticker(ticker)
    inc_stmt = yf_ticker.financials

    if inc_stmt.empty:
        return pd.DataFrame()

    required_rows = {
        "Revenue": "Total Revenue",
        "Net Income": "Net Income"
    }

    data = {}

    for output_label, row_label in required_rows.items():
        if row_label not in inc_stmt.index:
            continue

        series = inc_stmt.loc[row_label].dropna()

        # Ensure datetime index and sort chronologically
        series = series.sort_index()

        # Custom YoY calculation (handles negative base better)
        prior = series.shift(1)
        yoy = (series - prior) / prior.abs() * 100

        # Convert index to fiscal year string AFTER calc
        yoy.index = yoy.index.year.astype(str) # type: ignore

        data[output_label] = yoy

    # Keep derived revenue separate so it cannot enter historical quality scores.
    revenue = reconciled_revenue(inc_stmt) if "Revenue" not in data or data["Revenue"].isna().all() else None
    if revenue is not None:
        prior = revenue.shift()
        annual = revenue.index.to_series().diff().dt.days.between(335, 395)
        change = (revenue - prior) / prior.abs().where(annual & prior.ne(0)) * 100
        if change.notna().any():
            change.index = change.index.year.astype(str)
            data.pop("Revenue", None)
            data["Reconciled Revenue"] = change

    df = pd.DataFrame(data)

    # Remove first row (NaN from shift)
    df = df.dropna(how="all")

    return df

def build_comparison_table(ticker_a, ticker_b, df_a, df_b):

    def geometric_total(yoy_series: pd.Series) -> float:
        growth_factors = 1 + (yoy_series / 100)
        return (growth_factors.prod() - 1) * 100 # type: ignore

    # Align years (important)
    common_years = df_a.index.intersection(df_b.index)
    df_a = df_a.loc[common_years]
    df_b = df_b.loc[common_years]

    rows = []

    for ticker, df in [(ticker_a, df_a), (ticker_b, df_b)]:
        for metric in df.columns:

            row = df[metric].copy()

            total = geometric_total(row)

            row["Total"] = round(total, 2)

            rows.append(
                pd.DataFrame(
                    [row.values],
                    columns=row.index,
                    index=pd.MultiIndex.from_tuples(
                        [(ticker, metric)],
                        names=["Ticker", "Metric"]
                    )
                )
            )

    final_df = pd.concat(rows)

    return final_df.round(2)

def build_table_columns_by_ticker(ticker_a, ticker_b, df_a, df_b):

    def geometric_total(yoy_series: pd.Series) -> float:
        growth_factors = 1 + (yoy_series / 100)
        return (growth_factors.prod(min_count=1) - 1) * 100 # type: ignore

    common_years = df_a.index.intersection(df_b.index)
    df_a = df_a.loc[common_years]
    df_b = df_b.loc[common_years]

    frames = []

    for ticker, df in [(ticker_a, df_a), (ticker_b, df_b)]:

        df = df.map(finite_number).astype(float).T  # Metrics as rows

        # Add Total column
        df["Total"] = df.apply(geometric_total, axis=1)

        # Create multi-level columns
        df.columns = pd.MultiIndex.from_product(
            [[ticker], df.columns]
        )

        frames.append(df)

    final_df = pd.concat(frames, axis=1)

    return final_df.round(2)
