"""Experimental ETF Activity liquidity proxy. One fund, no peers or network.
The adapter supplies as-known, split-consistent USD observations at a fixed cutoff.
Daily rows must be indexed by local exchange session dates, without a timezone.
"""

import math
from decimal import Decimal
from statistics import median
import exchange_calendars as xc
import pandas as pd
import numpy as np

POLICY = "activity_liquidity_1"
DIRECT_POLICY = "daily_dollars_over_assets_1"
DOLLAR_MID = 10_000_000
TURNOVER_MID = 0.01
VOLUME_SESSIONS = 20
TURNOVER_SESSIONS = 63
MAX_LAG = 3
W_VOLUME = 0.60
W_TURNOVER = 0.40
COEFFICIENT = 0.05
CENT = "0.01"
FIELDS = ["Ending AUM", "Net Flows", "Price Impact"]


class Invalid(ValueError):
    pass


def num(value):
    if isinstance(value, (bool, np.bool_)):
        raise Invalid("boolean")
    try:
        v = float(value)
    except (TypeError, ValueError, OverflowError):
        raise Invalid("missing_or_invalid") from None
    if not math.isfinite(v):
        raise Invalid("nonfinite")
    return v


def curve(x, midpoint):
    x, midpoint = num(x), num(midpoint)
    if x < 0 or midpoint <= 0:
        raise Invalid("bad_scale")
    r = math.sqrt(x)
    return 10 * r / (r + math.sqrt(midpoint))


def instant(x):
    t = pd.Timestamp(x)
    if pd.isna(t) or t.tzinfo is None:
        raise Invalid("timestamp_needs_zone")
    return t.tz_convert("UTC")


def frame(raw, fields, end):
    if not isinstance(raw, pd.DataFrame) or raw.empty or not set(fields) <= set(raw):
        raise Invalid("missing_feed")
    if raw.columns.has_duplicates:
        raise Invalid("duplicate_columns")
    idx = pd.DatetimeIndex(raw.index)
    if idx.hasnans or idx.tz is not None or not idx.equals(idx.normalize()):
        raise Invalid("invalid_session_labels")
    f = raw[fields].copy()
    f.index = idx
    f = f.loc[f.index <= end].sort_index()
    if f.empty or f.index.has_duplicates:
        raise Invalid("empty_or_duplicate_dates")
    return f


def dollars(market, days):
    values = []
    for price, shares in market.reindex(days).itertuples(index=False, name=None):
        p, q = num(price), num(shares)
        if p <= 0 or q < 0:
            raise Invalid("bad_price_or_volume")
        values.append(num(p * q))
    return values


def turnover(market, daily, grid, *, direct=False):
    a = frame(daily, ["Ending AUM"] if direct else FIELDS, grid[-1])
    union = grid.intersection(a.index)
    if not len(union):
        raise Invalid("missing_aum")
    through = union[-1]
    pos = grid.get_loc(through)
    lag = len(grid) - 1 - pos
    if lag > MAX_LAG:
        raise Invalid("stale_aum")
    # A previous balance is needed only by the historical reconciliation gate.
    if pos + int(direct) < TURNOVER_SESSIONS:
        raise Invalid("short_aum")
    sessions = grid[pos + int(direct) - TURNOVER_SESSIONS : pos + 1]
    window = a.reindex(sessions)
    if len(sessions.difference(a.index)):
        raise Invalid("aum_gap")
    if direct:
        assets = [num(x) for x in window["Ending AUM"]]
        if min(assets) <= 0:
            raise Invalid("invalid_aum")
    else:
        assets = reconciled_assets(a, sessions, window)
    dv = dollars(market, sessions[-TURNOVER_SESSIONS:])
    rates = [num(x / y) for x, y in zip(dv, assets, strict=True)]
    return num(math.fsum(rates) / TURNOVER_SESSIONS), through, lag


def reconciled_assets(a, sessions, window):
    # ETFdb sometimes records a flat holiday. Never count it as a trading day.
    extras = a.loc[sessions[0] :].index.difference(sessions)
    for day in extras:
        prev = sessions[sessions < day][-1]
        balance, flow, impact = map(num, a.loc[day])
        if flow != 0 or impact != 0 or balance != num(a.at[prev, "Ending AUM"]):
            raise Invalid("off_session_conflict")
    prior = Decimal(str(num(window.iloc[0, 0])))
    if prior <= 0:
        raise Invalid("invalid_opening_aum")
    residuals = []
    assets = []
    for row in window.iloc[1:].itertuples(index=False, name=None):
        balance, flow, impact = [Decimal(str(num(x))) for x in row]
        if balance <= 0:
            raise Invalid("invalid_aum")
        residuals.append(balance - prior - flow - impact)
        assets.append(float(balance))
        prior = balance
    cent = Decimal(CENT)
    if any(abs(r) > cent for r in residuals) or abs(sum(residuals)) > cent:
        raise Invalid("aum_reconciliation")
    return assets


def score(
    market,
    daily,
    *,
    cutoff,
    market_known,
    aum_known=None,
    usd_split_basis=False,
    exchange="XNYS",
    direct=False,
):
    """Known stamps are the latest actual availability/retrieval for the supplied source.
    Do not pass a revised series with an earlier timestamp. Invalid cutoff/config raises.
    The adapter attests common USD units, share class and split basis.
    """
    cut = instant(cutoff)
    cal = xc.get_calendar(exchange)
    end = cal.date_to_session(cut.tz_convert(cal.tz).date(), direction="previous")
    if cal.session_close(end) > cut:
        end = cal.previous_session(end)
    grid = cal.sessions_window(end, -(TURNOVER_SESSIONS + MAX_LAG + 1))
    result = dict(
        policy=DIRECT_POLICY if direct else POLICY,
        as_of=str(end.date()),
        score=None,
        adjusted=None,
        reliability=0.0,
        coverage_pp=0.0,
        contribution=0.0,
        median_dollars=None,
        turnover_fraction=None,
        volume_score=None,
        turnover_score=None,
        turnover_through=None,
        lag=None,
        flag="unavailable",
    )
    try:
        if usd_split_basis is not True:
            raise Invalid("units_or_basis_unverified")
        if not cal.session_close(end) <= instant(market_known) <= cut:
            raise Invalid("market_vintage")
        m = frame(market, ["Close", "Volume"], end)
        d = median(dollars(m, grid[-VOLUME_SESSIONS:]))
        v = curve(d, DOLLAR_MID)
    except (ValueError, TypeError, OverflowError) as exc:
        result["flag"] = "volume:" + str(exc)
        return result
    result.update(median_dollars=d, volume_score=v)
    observed = v
    reliability = W_VOLUME
    try:
        if aum_known is None:
            raise Invalid("missing_aum_vintage")
        known = instant(aum_known)
        if known > cut:
            raise Invalid("future_aum")
        rate, through, lag = turnover(m, daily, grid, direct=direct)
        if known < cal.session_close(through):
            raise Invalid("invalid_aum_vintage")
        t = curve(rate, TURNOVER_MID)
        result.update(
            turnover_fraction=rate,
            turnover_score=t,
            turnover_through=str(through.date()),
            lag=lag,
            flag="complete",
        )
        observed = W_VOLUME * v + W_TURNOVER * t
        reliability = 1.0
    except (ValueError, TypeError, OverflowError) as exc:
        result["flag"] = "volume_only:" + str(exc)
    shift = reliability * (observed - 5)
    result.update(
        score=observed,
        reliability=reliability,
        adjusted=5 + shift,
        contribution=COEFFICIENT * shift,
        coverage_pp=100 * COEFFICIENT * reliability,
    )
    return result
