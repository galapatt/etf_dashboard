"""Daily ETF Activity inputs. Both display and score use one Yahoo response."""
from functools import lru_cache
from hashlib import sha256
from urllib.parse import quote

from curl_cffi import requests
import pandas as pd

from data import activity_liquidity as activity
from data.measurements import number, dated

NY = "America/New_York"


def yahoo_market(symbol, start, end):
    # yfinance.history fills missing Volume with zero. Preserve Yahoo's nulls at source.
    url = "https://query1.finance.yahoo.com/v8/finance/chart/" + quote(symbol, safe="")
    params = dict(interval="1d", events="div,splits,capitalGains", includeAdjustedClose="true",
                  period1=int(start.tz_localize(NY).timestamp()),
                  period2=int((end + pd.Timedelta(days=1)).tz_localize(NY).timestamp()))
    reply = requests.get(url, params=params, timeout=15, impersonate="chrome")
    reply.raise_for_status()
    known = pd.Timestamp.now(tz="UTC").isoformat()
    doc, = reply.json()["chart"]["result"]
    meta = doc["meta"]
    if (meta["symbol"] != symbol or meta["instrumentType"] != "ETF" or meta["currency"] != "USD"
            or meta["exchangeTimezoneName"] != NY or meta["dataGranularity"] != "1d"):
        raise ValueError("market_identity_or_units")
    splits = doc.get("events", {}).get("splits", {})
    for event in splits.values():
        if any((number(event[k]) or 0) <= 0 for k in ("numerator", "denominator", "date")):
            raise ValueError("invalid_split")
    # Chart quote.close (not adjclose) and quote.volume share Yahoo's split basis.
    # Applying the event factors a second time would double-adjust the series.
    q, = doc["indicators"]["quote"]
    labels = pd.to_datetime(doc["timestamp"], unit="s", utc=True).tz_convert(NY)
    adj = doc["indicators"].get("adjclose") or [{}]
    market = dated(pd.DataFrame({"Close": q["close"], "High": q.get("high"), "Volume": q["volume"],
                                 "Adj Close": adj[0].get("adjclose")}, index=labels)).loc[:end]
    market.attrs["source32"] = dict(symbol=symbol, source="Yahoo", units="USD/shares",
                                    basis="split_consistent", retrieved=known, splits=splits,
                                    sha256=sha256(reply.content).hexdigest())
    return market


@lru_cache(maxsize=4)
def spy_adjusted_close(end):
    """Share completed SPY prices across funds in one report run."""
    market = yahoo_market("SPY", end - pd.DateOffset(months=4), end)
    prices = market["Adj Close"]
    if market.attrs["source32"]["symbol"] != "SPY" or (number(prices.get(end)) or 0) <= 0:
        raise ValueError("incomplete_spy_prices")
    return prices


def activity_source(symbol, data, provider, units):
    meta = data.attrs.get("source32", {}) if isinstance(data, pd.DataFrame) else {}
    if (meta.get("symbol") == symbol and meta.get("source") == provider and meta.get("units") == units
            and meta.get("sha256")):
        return meta
    return {}


def liquidity32(symbol, market, daily, cutoff, exchange, *, direct=False):
    prices = activity_source(symbol, market, "Yahoo", "USD/shares")
    assets = activity_source(symbol, daily, "ETFdb", "USD")
    result = activity.score(market, daily, cutoff=cutoff, exchange=exchange,
                            market_known=prices.get("retrieved"), aum_known=assets.get("retrieved"),
                            usd_split_basis=prices.get("basis") == "split_consistent", direct=direct)
    result.update(market_known=prices.get("retrieved"), aum_known=assets.get("retrieved"),
                  market_hash=prices.get("sha256"), aum_hash=assets.get("sha256"))
    flag = result["flag"]
    reason = flag.partition(":")[2].replace("_", " ")
    if reason == "aum reconciliation":
        reason = "AUM reconciliation failed"
    if flag == "complete":
        note = f"Volume through {result['as_of']} · Turnover through {result['turnover_through']}"
    elif result["score"] is not None:
        note = f"Volume only through {result['as_of']} · {reason}"
    else:
        note = f"Volume unavailable through {result['as_of']} · {reason}"
    result.update(flags=[] if flag == "complete" else [flag], note=note)
    return result
