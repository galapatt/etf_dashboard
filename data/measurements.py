"""Point-in-time ETF measurements. Price returns and turnover ratios are fractions."""
from functools import lru_cache
from math import fsum
import logging

import exchange_calendars as xc
import numpy as np
import pandas as pd


log = logging.getLogger(__name__)


def number(value):
    if isinstance(value, (bool, np.bool_)):
        return None
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return value if np.isfinite(value) else None


def date_only(value):
    stamp = pd.Timestamp(value)
    if pd.isna(stamp):
        raise ValueError("invalid_date")
    return stamp.tz_localize(None).normalize()


@lru_cache
def calendar(exchange="XNYS"):
    return xc.get_calendar(exchange)


def sessions(start, end, exchange="XNYS"):
    return calendar(exchange).sessions_in_range(date_only(start), date_only(end))


def last_session(as_of=None, exchange="XNYS"):
    """Explicit dates are end-of-day snapshots. Live calls exclude open sessions."""
    cal = calendar(exchange)
    now = pd.Timestamp.now(tz=cal.tz)
    end = date_only(now if as_of is None else as_of)
    day = cal.date_to_session(end, direction="previous")
    if as_of is None and cal.session_close(day) > now:
        day = cal.previous_session(day)
    return day


def dated(frame):
    data = frame.copy()
    data.index = pd.DatetimeIndex(data.index).tz_localize(None).normalize()
    if data.index.has_duplicates or data.index.hasnans:
        raise ValueError("invalid_or_duplicate_session")
    return data.sort_index()


def numeric(series):
    return pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan)


def expense_decimal(value, unit=None):
    """Accept explicit units or a percent suffix. Never infer units from size."""
    if value is None:
        return None
    if isinstance(value, str) and value.strip().endswith("%"):
        if unit not in (None, "percent"):
            log.warning("conflicting_expense_unit")
            return None
        unit, value = "percent", value.strip()[:-1]
    raw = number(value)
    if unit not in ("decimal", "percent"):
        log.warning("unknown_expense_unit")
        return None
    if raw is None or raw < 0:
        log.warning("invalid_expense_value")
        return None
    return raw / 100 if unit == "percent" else raw


def fee_score(expense):
    return None if expense is None else max(0., min(10., 10 - 8 * (expense * 100)))


def quarterly_activity(market, assets, as_of, *, shares=None, exchange="XNYS", split_basis="adjusted"):
    """Aggregate completed quarters. Unadjusted feeds require explicit split events.

    Close, volume and optional outstanding shares share a split basis. Adj Close
    is always the source's total-return series. No forward filling is permitted.
    """
    end = date_only(as_of)
    daily = dated(market).loc[:end, ["Close", "Adj Close", "Volume"]].apply(numeric)
    if daily.empty:
        return pd.DataFrame()
    daily["AUM"] = numeric(dated(assets)).reindex(daily.index)
    daily["Shares"] = numeric(dated(shares)).reindex(daily.index) if shares is not None else np.nan
    if split_basis == "raw":
        events = numeric(dated(market)["Stock Splits"]).loc[:end]
        if events.isna().any() or events.lt(0).any():
            raise ValueError("invalid_split_history")
        # Zero denotes no split. The split date itself is already on the new basis.
        factor = events.replace(0, 1).iloc[::-1].cumprod().iloc[::-1].shift(-1, fill_value=1)
        daily["Close"] /= factor
        daily["Volume"] *= factor
        daily["Shares"] *= factor
    elif split_basis != "adjusted":
        raise ValueError("unknown_split_basis")
    for col in ("Close", "Adj Close", "AUM", "Shares"):
        daily[col] = daily[col].where(daily[col] > 0)
    daily["Volume"] = daily["Volume"].where(daily["Volume"] >= 0)
    daily["Dollars"] = daily["Close"] * daily["Volume"]
    daily["Asset turnover"] = daily["Dollars"] / daily["AUM"]
    daily["Share turnover"] = daily["Volume"] / daily["Shares"]
    daily = daily.loc[daily.index.intersection(sessions(daily.index[0], end, exchange))]
    rows = []
    for quarter, data in daily.groupby(daily.index.to_period("Q")):
        if quarter.end_time.normalize() > end:
            continue
        expected = sessions(quarter.start_time, quarter.end_time, exchange)
        prev = calendar(exchange).previous_session(expected[0])
        opening = number(daily["Adj Close"].get(prev))
        prices = data["Adj Close"].dropna()
        if prices.empty:
            continue
        flags = []
        if opening is None or prices.index[0] != expected[0]:
            flags.append("partial_start")
        if prices.index[-1] != expected[-1]:
            flags.append("stale_endpoint")
        missing = len(expected.difference(prices.index))
        if missing:
            flags.append("missing_prices")
        if len(data["Volume"].dropna()) != len(expected):
            flags.append("missing_volume")
        # A launch can still show the observed interval, never a full comparison.
        complete = not flags
        first, last = prices.iloc[0], prices.iloc[-1]
        base = opening if opening is not None else first
        observed = last / base - 1 if opening is not None or len(prices) > 1 else None
        full = observed if not missing and opening is not None else None

        def aggregate(column, method):
            values = data[column]
            return number(values.agg(method)) if values.notna().all() else None

        turnover = aggregate("Asset turnover", "sum")
        share_turnover = aggregate("Share turnover", "sum")
        if turnover is None:
            flags.append("missing_daily_aum_or_value")
        if quarter < end.to_period("Q") - 1 and quarter == daily.index[-1].to_period("Q"):
            flags.append("stale_quarter")
            complete = False
        row = {
            "Quarter": str(quarter), "Total Shares Traded": aggregate("Volume", "sum"),
            "Quarterly Turnover % of AUM": turnover * 100 if turnover is not None else None,
            "Avg Daily Volume": aggregate("Volume", "mean"),
            "Avg Daily Turnover % of AUM": turnover * 100 / len(data) if turnover is not None else None,
            "QoQ Volume Change %": None, "Total Dollar Volume": aggregate("Dollars", "sum"),
            "Avg Daily Dollar Volume": aggregate("Dollars", "mean"),
            "Quarter Return %": observed * 100 if observed is not None else None,
            "Quarterly Share Turnover %": share_turnover * 100 if share_turnover is not None else None,
            "QoQ Total Volume Change %": None, "Sessions": len(data), "Expected Sessions": len(expected),
            "Missing Prices": missing, "Complete": complete, "Flags": ", ".join(flags),
            "Return Start": (prev if opening is not None else prices.index[0]).date().isoformat(),
            "Return End": prices.index[-1].date().isoformat(), "Full Quarter Return": full,
            "Observed Return": observed, "Original Return": last / first - 1,
            "Original Volume Change": None,
        }
        if rows and pd.Period(rows[-1]["Quarter"], freq="Q") == quarter - 1:
            prior = rows[-1]
            if prior["Total Shares Traded"] and row["Total Shares Traded"] is not None:
                change = row["Total Shares Traded"] / prior["Total Shares Traded"] - 1
                row["Original Volume Change"] = change
                if complete and prior["Complete"]:
                    row["QoQ Total Volume Change %"] = 100 * change
                    row["QoQ Volume Change %"] = 100 * (row["Avg Daily Volume"] / prior["Avg Daily Volume"] - 1)
        rows.append(row)
    return pd.DataFrame(rows)


def report_price_metrics(market, spy, report_date):
    """Unrounded fractions from completed daily sessions, independent of the chart period."""
    if market is None or market.empty or "Adj Close" not in market or market.index.has_duplicates:
        return {}
    frame = dated(market).loc[:date_only(report_date)]
    prices = numeric(frame["Adj Close"])
    prices = prices[prices > 0]
    if prices.empty:
        return {}
    end = prices.index[-1]
    result = {"Prices Through": end.date().isoformat()}
    benchmark = numeric(dated(spy)) if spy is not None and not spy.index.has_duplicates else None

    def change(series, start):
        first, last = number(series.get(start)), number(series.get(end))
        if first and first > 0 and last and last > 0:
            return number(last / first - 1)

    for months, label in ((1,"1M"), (3,"3M"), (6,"6M"), (12,"1Y")):
        start = last_session(end - pd.DateOffset(months=months))
        value = change(prices, start)
        result[f"Return {label} %"] = value
        if months == 3:
            window = prices.reindex(sessions(start, end))
            if window.notna().all():
                returns = window.pct_change(fill_method=None).iloc[1:]
                result["Annualized Volatility 3M %"] = number(returns.std(ddof=1) * np.sqrt(252))
        if months <= 3 and value is not None and benchmark is not None:
            reference = change(benchmark, start)
            if reference is not None:
                result[f"Excess Return vs SPY {label} %"] = value - reference
    if "Close" in frame:
        days = horizon_sessions("1Y", end)[-200:]
        closes = numeric(frame["Close"]).reindex(days)
        if len(closes) == 200 and closes.gt(0).all():
            result["Distance From 200D MA %"] = float(closes.iloc[-1] / closes.mean() - 1)
    if {"High", "Close"} <= set(frame):
        days = sessions(end - pd.Timedelta(weeks=52) + pd.Timedelta(days=1), end)
        highs = numeric(frame["High"]).reindex(days)
        close = number(frame.at[end, "Close"])
        if close and close > 0 and highs.gt(0).all() and highs.at[end] >= close:
            result["Drawdown From 52W High %"] = close / float(highs.max()) - 1
    return result


def display_growth(frame):
    """Expose annual reconciled revenue only to the financial comparison."""
    if isinstance(frame, pd.DataFrame) and "Reconciled Revenue" in frame and "Revenue" not in frame:
        return frame.rename(columns={"Reconciled Revenue": "Revenue"})
    return frame


def weighted_quarterly_growth(holdings, quarterly_growth, report):
    """Average same-quarter YoY changes with independent covered weights."""
    result = {}
    top = holdings.sort_values(["Portfolio Weight", "Ticker"], ascending=[False, True]).head(10)
    for metric in ("Revenue", "Net Income"):
        observations = []
        for ticker, weight in zip(top["Ticker"], top["Portfolio Weight"]):
            row = quarterly_growth.get(ticker, {})
            change = number(row.get(metric))
            if change is None or (number(weight) or 0) <= 0 or date_only(row["end"]) > report:
                continue
            observations.append((weight, change, f"{ticker} {row['end']} vs {row['prior']}"))
        covered = fsum(w for w, _, _ in observations)
        result[f"Weighted {metric} Growth %"] = (
            fsum(w * rate for w, rate, _ in observations) / covered if covered else None)
        result[f"{metric} Growth Asset Coverage %"] = covered
        result[f"{metric} Growth Quarter Ends YoY"] = ", ".join(label for _, _, label in observations)
    return result


def report_activity_changes(activity):
    """Compare daily averages so differences in trading-day counts do not drive changes."""
    if len(activity) < 2:
        return {}
    previous, latest = activity.iloc[-2], activity.iloc[-1]
    if (not latest.get("Complete") or not previous.get("Complete")
            or pd.Period(latest["Quarter"], freq="Q") - 1 != pd.Period(previous["Quarter"], freq="Q")):
        return {}
    result = {}
    old, new = (number(row.get("Avg Daily Dollar Volume")) for row in (previous, latest))
    if old and old > 0 and new is not None and new >= 0:
        result["Dollar Volume Change %"] = new / old - 1
    old, new = (number(row.get("Avg Daily Turnover % of AUM")) for row in (previous, latest))
    if old is not None and new is not None:
        result["Turnover Change (pp)"] = new - old
    return result


def horizon_sessions(period, end, exchange="XNYS"):
    years = int(period[:-1])
    if period[-1].lower() != "y" or years <= 0:
        raise ValueError("invalid_return_period")
    start = last_session(end - pd.DateOffset(years=years), exchange)
    return sessions(start, end, exchange)


def return_metrics(returns, as_of, *, period=None, observations=252, risk_free_annual=0., exchange="XNYS",
                   candidate=None, risk_free_history=None):
    """A short contiguous suffix is separate from any named complete horizon."""
    end = last_session(as_of, exchange)
    series = numeric(returns)
    series = series.where(series >= -1)
    flags = []
    start = through = None
    named = None
    if isinstance(series.index, pd.RangeIndex) and period is None:
        # Compatibility for pre-windowed, undated callers.
        sample = series
    elif series.empty:
        sample = series
    elif pd.api.types.is_numeric_dtype(series.index.dtype):
        flags.append("undated_history")
        sample = series.iloc[:0]
    else:
        series = dated(series).loc[:end]
        if period:
            grid = horizon_sessions(period, end, exchange)[1:]
        elif not series.empty:
            grid = sessions(series.index[0], end, exchange)
        else:
            grid = series.index
        sample = series.reindex(grid)
        if len(sample) and pd.isna(sample.iloc[-1]):
            flags.append("stale_endpoint")
        if sample.isna().any():
            flags.append("partial_history")
            if sample.notna().any() and sample.loc[sample.first_valid_index():].isna().any():
                flags.append("missing_session")
            sample = sample.iloc[np.flatnonzero(sample.isna())[-1] + 1:]
        if len(sample):
            start = calendar(exchange).previous_session(sample.index[0]).date().isoformat()
            through = sample.index[-1].date().isoformat()
    if sample.isna().any():
        flags.append("missing_return")
        sample = sample.iloc[np.flatnonzero(sample.isna())[-1] + 1:]
    count = len(sample)
    result = dict(start=start, through=through, observations=count, reliability=min(1., count / observations),
                  horizon_return=None, total_return=None, sharpe=None, drawdown=None,
                  trend_score=None, risk_score=None, flags=flags)
    if candidate is not None:
        result.update(peak=None, trough=None, rate_observations=0, rate_fallbacks=0,
                      basis="Adjusted close total return", rate_source="Unavailable")
    if not count:
        flags.append("no_returns")
        return result
    wealth = np.r_[1., (1 + sample.to_numpy(dtype=float)).cumprod()]
    total = number(wealth[-1] - 1)
    if total is None:
        flags.append("invalid_wealth")
        return result
    if period and not flags:
        named = total
        result["reliability"] = 1.
    depths = wealth / np.maximum.accumulate(wealth) - 1
    dd = float(depths.min())
    result.update(total_return=total, horizon_return=named, drawdown=dd,
                  trend_score=float(np.clip(5 + total * 100 / 8, 0, 10)))
    rf_daily = (1 + risk_free_annual) ** (1 / 252) - 1
    sharpe_weight = .6
    if candidate is not None:
        sharpe_weight = candidate.sharpe_weight
        trough = int(depths.argmin())
        peak = int(wealth[:trough+1].argmax())
        if start is not None:
            dates = [start] + [str(day.date()) for day in sample.index]
            result.update(peak=dates[peak], trough=dates[trough])
        annual = historical_rates(sample.index, risk_free_history, candidate.max_rate_age_days)
        missing = int(annual.isna().sum())
        source = "historical" if missing < count else "constant"
        if missing:
            if not risk_free_annual:
                flags.append("zero_rate_fallback")
            else:
                flags.append("constant_rate_fallback")
        rf_daily = (1 + annual.fillna(risk_free_annual).to_numpy()) ** (1 / 252) - 1
        result.update(rate_source=source, rate_observations=count-missing, rate_fallbacks=missing,
                      mean_daily_rate=float(np.mean(rf_daily)))
    excess = sample - rf_daily
    volatility = number((excess if candidate is not None else sample).std(ddof=1))
    if not volatility or sample.nunique() == 1:
        flags.append("undefined_sharpe")
        return result
    mean = float(excess.mean()) if candidate is not None else float(sample.mean()) - float(np.mean(rf_daily))
    sharpe = mean * np.sqrt(252) / volatility
    result.update(sharpe=float(sharpe), risk_score=float(
        sharpe_weight * np.clip(5 + 1.8 * sharpe, 0, 10)
        + (1 - sharpe_weight) * np.clip(10 + 100 * dd / 4, 0, 10)))
    return result


def historical_rates(index, history, max_age):
    """Annual fractions known strictly before each return date. No backfill."""
    empty = pd.Series(np.nan, index=index)
    if history is None or history.empty or not isinstance(index, pd.DatetimeIndex):
        return empty
    frame = dated(history)
    if isinstance(frame, pd.Series):
        frame = frame.to_frame("Annual Rate")
    if "Annual Rate" not in frame:
        return empty
    rates = numeric(frame["Annual Rate"])
    published = (pd.to_datetime(frame["Available"], errors="coerce")
                 if "Available" in frame else frame.index.to_series())
    # A late publication may fill a gap but cannot replace a fresher observation.
    valid = rates.gt(-1) & published.ge(frame.index) & published.lt(index[-1])
    table = pd.DataFrame({"date": frame.index, "known": published, "rate": rates})[valid]
    if table.empty:
        return empty
    table = table.sort_values(["known", "date"])
    table = table[table.date.eq(table.date.cummax())]
    joined = pd.merge_asof(pd.DataFrame({"day": index}), table, left_on="day", right_on="known",
                           allow_exact_matches=False)
    return joined.set_index("day").rate.where((joined.day - joined.date).dt.days.le(max_age).to_numpy())


def liquidity_metrics(history, reference, as_of, *, minimum=5, exchange="XNYS"):
    """Reference is a separately frozen per-fund table of matching medians."""
    result = dict(score=None, spread=None, dollar_volume=None, reference_count=0,
                  spread_percentile=None, volume_percentile=None, flag="missing_liquidity_history")
    if history is None or history.empty or not {"Spread", "Dollar Volume"} <= set(history):
        return result
    end = last_session(as_of, exchange)
    history = dated(history)
    spread_days = sessions(end - pd.Timedelta(days=29), end, exchange)
    volume_days = calendar(exchange).sessions_window(end, -20)
    spreads = numeric(history["Spread"]).reindex(spread_days)
    dollars = numeric(history["Dollar Volume"]).reindex(volume_days)
    if not (spreads >= 0).all() or not (dollars >= 0).all():
        result["flag"] = "incomplete_liquidity_history"
        return result
    result.update(spread=float(spreads.median()), dollar_volume=float(dollars.median()),
                  flag="insufficient_reference")
    required = {"ETF", "As Of", "Available", "Median Spread", "Median Dollar Volume"}
    if reference is None or reference.empty or not required <= set(reference):
        return result
    ref = reference.loc[(pd.to_datetime(reference["As Of"], errors="coerce") == end) &
                        (pd.to_datetime(reference["Available"], errors="coerce") <= date_only(as_of))].copy()
    ref = ref.dropna(subset=["ETF"])
    ref["ETF"] = ref["ETF"].astype(str).str.strip().str.upper()
    ref = ref.loc[ref["ETF"].ne("")]
    if ref["ETF"].duplicated().any():
        raise ValueError("duplicate_reference_fund_date")
    for field in ("Median Spread", "Median Dollar Volume"):
        ref[field] = numeric(ref[field])
        ref = ref.loc[ref[field] >= 0]
    result["reference_count"] = len(ref)
    if len(ref) < minimum:
        return result

    def percentile(values, value):
        return float(((values < value).sum() + .5 * (values == value).sum()) / len(values))

    s = percentile(ref["Median Spread"], result["spread"])
    v = percentile(ref["Median Dollar Volume"], result["dollar_volume"])
    result.update(spread_percentile=s, volume_percentile=v, score=6 * (1 - s) + 4 * v, flag="")
    return result
