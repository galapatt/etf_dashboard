"""ETFdb net flows over trailing calendar months."""
import json
import hashlib
import logging
import re
from functools import lru_cache

import numpy as np
import pandas as pd
import requests
from bs4 import BeautifulSoup
from data.measurements import calendar, date_only, dated, last_session, number, sessions


def parse_flows(html):
    page = BeautifulSoup(html, "html.parser")
    chart = page.select_one("#aumcontainer[data-series]")
    if chart is None:
        raise ValueError("Missing ETFdb AUM chart")
    price, flows, assets = json.loads(chart["data-series"])
    series = []
    for points, name in zip((price, flows, assets), ("Price Impact", "Net Flows", "Ending AUM")):
        frame = pd.DataFrame(points, columns=["date", name])
        frame.index = pd.to_datetime(frame["date"], unit="ms")
        if frame.empty or frame.index.has_duplicates or frame.index.hasnans:
            raise ValueError("Invalid ETFdb dates")
        # ETFdb chart values are in billions of USD.
        series.append(pd.to_numeric(frame[name], errors="coerce") * 1e9)
    daily = pd.concat(series, axis=1).sort_index().replace([np.inf, -np.inf], np.nan)
    # Preserve the rounding precision of ETFdb's separately displayed totals.
    published = {}
    for months in (1, 3):
        label = page.select_one(f'.net-fund-flow[class~="{months}-month"]')
        if label is None:
            continue
        value = label.get_text(" ", strip=True).split(":")[-1].strip().replace(",", "")
        match = re.fullmatch(r"([+-]?\d+(?:\.\d+)?)\s*([KMBT]?)", value)
        if match:
            number, unit = match.groups()
            scale = {"": 1, "K": 1e3, "M": 1e6, "B": 1e9, "T": 1e12}[unit]
            precision = len(number.partition(".")[2])
            published[months] = (float(number) * scale, scale * 0.5 * 10 ** -precision)
    daily.attrs["published_flows"] = published
    daily.attrs["published_through"] = daily.index.max()
    return daily


@lru_cache(maxsize=128)
def _daily_flows(ticker, as_of):
    if not re.fullmatch(r"[A-Z0-9.-]+", ticker):
        raise ValueError("Invalid ETF ticker")
    response = requests.get(f"https://etfdb.com/etf/{ticker}/", timeout=8)
    response.raise_for_status()
    daily = parse_flows(response.content)
    if str(getattr(response, "url", "")).rstrip("/") == f"https://etfdb.com/etf/{ticker}":
        daily.attrs["source32"] = dict(symbol=ticker, source="ETFdb", units="USD",
                                       retrieved=pd.Timestamp.now(tz="UTC").isoformat(),
                                       sha256=hashlib.sha256(response.content).hexdigest())
    return daily


def trailing_flows(daily, report_date, *, available=None, exchange="XNYS"):
    end = date_only(report_date)
    daily = dated(daily).replace([np.inf, -np.inf], np.nan)
    published = daily.attrs.get("published_flows", {}) if not daily.empty and daily.index[-1] <= end else {}
    daily = daily.loc[:end]
    through = daily.index[-1] if not daily.empty else None
    # ETFdb counts back from the last published session, including the start date.
    result = {"report_date": end, "through": through, "windows": {}, "partial": {},
              "available": date_only(available) if available is not None else end}
    if through is not None:
        result["windows"] = _flow_windows(daily, through, published, exchange)
        # Non-overlapping months use their own starting assets. Boundaries are
        # taken from one anchor to avoid month-end drift.
        bounds = [through - pd.DateOffset(months=m) for m in (3, 2, 1)]
        result["prior_months"] = [
            _window(daily, start, stop - pd.Timedelta(days=1), None, exchange)
            for start, stop in zip(bounds, bounds[1:])
        ]
        if through < end:
            result["partial"] = _flow_windows(daily, end, exchange=exchange)
    return result


def _flow_windows(daily, end, published=None, exchange="XNYS"):
    return {months: _window(daily, end - pd.DateOffset(months=months), end,
                            (published or {}).get(months), exchange) for months in (1, 3)}


def _window(daily, start, end, reference, exchange):
    window = daily.loc[start:end]
    prior = daily.loc[daily.index < start]
    row = dict(start=start, end=end, flow=None, aum=None, rate=None, status="Unavailable",
               currency="USD", method="ETFdb", verified=False, reason="missing_history")
    if window.empty or prior.empty:
        return row
    beginning = number(prior["Ending AUM"].iloc[-1])
    flow = number(window["Net Flows"].sum(min_count=len(window)))
    row.update(raw_flow=flow, raw_aum=beginning, aum_date=prior.index[-1])
    stop = min(end, daily.index[-1])
    expected = sessions(start, stop, exchange)
    if (flow is None or len(expected.difference(window.index))
            or prior.index[-1] < last_session(start - pd.Timedelta(days=1), exchange)):
        row["reason"] = "missing_session"
        return row
    # Price impact is only a cross-check. It never substitutes for net flow.
    published = reference is not None and abs(flow - reference[0]) <= reference[1] + .01
    if beginning is not None and beginning > 0 and not window.isna().any().any():
        reconciled = np.isclose(window["Ending AUM"].iloc[-1] - beginning,
                                flow + window["Price Impact"].sum(), atol=.01, rtol=1e-6)
        if not reconciled and not published:
            row["reason"] = "unreconciled_flow"
            return row
    elif flow == 0 and not published:
        row["reason"] = "unverified_zero"
        return row
    complete = stop >= last_session(end, exchange)
    exact_dates = window.index.equals(expected) and prior.index[-1] == last_session(start - pd.Timedelta(days=1), exchange)
    row.update(flow=flow, status="Available" if complete else "Partial", verified=complete and exact_dates,
               reason="partial_window" if not complete else "" if exact_dates else "off_calendar_data")
    if beginning is not None and beginning > 0:
        row.update(aum=beginning, rate=flow / beginning)
    else:
        row.update(verified=False, reason="invalid_aum")
    return row


def from_flow_columns(row):
    """Map report fields once. Legacy rows without evidence remain unverified."""
    windows = {}
    for m in (1, 3):
        suffix = f"({m}M)"
        amount = row.get(f"Net Flow {suffix} USD")
        aum = row.get(f"Beginning AUM {suffix} USD")
        verified = row.get(f"Flow Verified {suffix}")
        windows[m] = {
            "flow": number(amount), "aum": number(aum), "raw_flow": amount, "raw_aum": aum,
            "start": row.get(f"Flow Start {suffix}"), "end": row.get(f"Flow End {suffix}", row.get("Flows Through")),
            "verified": isinstance(verified, (bool, np.bool_)) and bool(verified), "currency": "USD",
            "method": row.get(f"Flow Method {suffix}", row.get("Flow Method")),
        }
    return {"windows": windows, "through": row.get("Flows Through"), "available": row.get("Flow Available"),
            "report_date": row.get("Report Date")}


def _validate_window(window, as_of, max_lag, exchange, months=None):
    flow, aum = number(window.get("flow")), number(window.get("aum"))
    if window.get("reason"):
        return window["reason"]
    if flow is None:
        return "missing_flow"
    if aum is None or aum <= 0:
        return "invalid_aum"
    method = window.get("method")
    if window.get("currency") != "USD" or not isinstance(method, str) or not method.strip():
        return "unknown_currency_or_method"
    if window.get("verified") is not True:
        return "unverified_zero" if flow == 0 else "unverified_window"
    try:
        start, end = date_only(window.get("start")), date_only(window.get("end"))
        available = date_only(window.get("available"))
    except (TypeError, ValueError):
        return "invalid_dates"
    if available > as_of or end > available or start > end:
        return "unavailable_as_of"
    if months:
        if start != end - pd.DateOffset(months=months):
            return "invalid_boundaries"
        if end < calendar(exchange).first_session or len(sessions(end, as_of, exchange).difference([end])) > max_lag:
            return "stale_flow"
    if number(100 * flow / aum) is None:
        return "invalid_rate"
    return ""


def flow_level(value, scale):
    """Map a verified percentage-point input to its unweighted 0–10 score."""
    return None if value is None else max(0., min(10., 5 + value / scale))


def flow_metrics(summary, as_of, *, scales=(2., 4., 2.), weights=(.4, .35, .25),
                 max_lag=3, exchange="XNYS"):
    """Return percent rates and percentage-point acceleration, never fractions."""
    as_of = date_only(as_of)
    summary = summary or {}
    windows = summary.get("windows", {})
    flags = []
    result = dict(r1_pct=None, r3_pct=None, prior_pct=None, accel_pp=None, score=None,
                  levels_score=None, disjoint_score=None, nested_score=None, method=None,
                  direction=None, change=None, flags=flags)
    for m in (1, 3):
        w = {"available": summary.get("available"), **windows.get(m, {})}
        error = _validate_window(w, as_of, max_lag, exchange, m)
        if error:
            flags.append(f"{m}M_{error}")
        else:
            result[f"r{m}_pct"] = 100 * float(w["flow"]) / float(w["aum"])
    r1, r3 = result["r1_pct"], result["r3_pct"]
    if r1 is not None:
        result["direction"] = "inflow" if r1 > 0 else "outflow" if r1 < 0 else "no net flow"
    if flags:
        logging.getLogger(__name__).info("flow_validation %s", flags)
        return result
    one, three = windows[1], windows[3]
    if date_only(one["end"]) != date_only(three["end"]) or one["method"] != three["method"]:
        flags.append("incompatible_windows")
        logging.getLogger(__name__).warning("incompatible_windows")
        return result
    nested = 100 * (float(three["flow"]) - float(one["flow"])) / (2 * float(three["aum"]))
    if number(nested) is None:
        flags.append("invalid_nested_rate")
        return result
    prior, method = nested, "nested approximation"
    monthly = summary.get("prior_months")
    if monthly:
        end = date_only(one["end"])
        rates = []
        for m, w in zip((3, 2), monthly):
            error = _validate_window({"available": summary.get("available"), **w}, as_of, max_lag, exchange)
            if (error or w["method"] != one["method"] or date_only(w["start"]) != end - pd.DateOffset(months=m)
                    or date_only(w["end"]) != end - pd.DateOffset(months=m-1) - pd.Timedelta(days=1)):
                break
            rates.append(100 * float(w["flow"]) / float(w["aum"]))
        # Published headlines are rounded independently. Retain the two exact
        # prior monthly rates when their difference fits that reported precision.
        tolerance = .01 + sum(w.get("rounding_usd") or 0 for w in (one, three))
        if len(rates) == len(monthly) == 2 and np.isclose(
            sum(float(w["flow"]) for w in monthly) + float(one["flow"]), float(three["flow"]),
            atol=tolerance, rtol=1e-9
        ):
            prior, method = sum(rates) / 2, "monthly mean"
            result.update(older_pct=rates[0], previous_pct=rates[1])
        else:
            flags.append("monthly_unverified_using_nested")

    a, b, c = weights
    first, third = flow_level(r1, scales[0]), flow_level(r3, scales[1])
    accel = r1 - prior
    if np.isclose(accel, 0, atol=1e-12, rtol=0):
        accel = 0.
    if r1 * prior < 0:
        change = "reversal to " + result["direction"]
    elif not accel:
        change = "flat"
    elif not r1:
        change = "no net flow"
    else:
        change = result["direction"] + ("s accelerated" if r1 * accel > 0 else "s slowed")
    levels = a * first + b * third
    result.update(prior_pct=prior, accel_pp=accel, method=method, change=change,
                  score=levels + c * flow_level(accel, scales[2]), levels_score=levels / (a + b),
                  nested_score=levels + c * flow_level(r1 - nested, scales[2]))
    if method == "monthly mean":
        # Replace the overlapping 3M term by the disjoint prior mean on a 3M scale.
        result["disjoint_score"] = a * first + b * flow_level(3 * prior, scales[1]) + c * flow_level(accel, scales[2])
    return result


def get_daily_aum(ticker):
    """Use the same cached ETF chart as the flow cards, without filling missing dates."""
    today = pd.Timestamp.now(tz="America/New_York").date()
    try:
        return _daily_flows(ticker.upper(), today)["Ending AUM"]
    except (requests.RequestException, ValueError, TypeError, KeyError, IndexError, OverflowError) as exc:
        logging.getLogger(__name__).warning("ETFdb AUM unavailable for %s: %s", ticker, exc)
        return pd.Series(dtype=float)


def get_fund_flows(ticker):
    today = pd.Timestamp.now(tz="America/New_York").date()
    try:
        daily=_daily_flows(ticker.upper(), today)
        return {**trailing_flows(daily,today),"_daily31":daily}
    except (requests.RequestException, ValueError, TypeError, KeyError, IndexError, OverflowError) as exc:
        logging.getLogger(__name__).warning("ETFdb flows unavailable for %s: %s", ticker, exc)
        return None
