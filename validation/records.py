"""Replay frozen real inputs and construct independent deterministic stress cases."""
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

from data.analytics import FACTOR_WEIGHTS
from data.etf_flows import trailing_flows
from data.measurements import calendar, dated, horizon_sessions, last_session, quarterly_activity, sessions
from tests.test_versioned_scoring import snapshot, reference as example_reference, CASES

ROOT = Path(__file__).parent


def unpack(record):
    if not record:
        return pd.DataFrame()
    return pd.DataFrame(**record)


def real_inputs(day, raw=None, extra=None):
    if raw is None:
        raw = json.load(gzip.open(ROOT/f"inputs-{day}.json.gz"))
    if extra is None:
        extra = json.loads((ROOT/f"supplement-{day}.json").read_text())
    ref = pd.DataFrame(extra["reference"])
    risk = pd.Series(extra["rates"] or raw["rates"], dtype=float)
    risk.index = pd.to_datetime(risk.index)
    grid = horizon_sessions("3Y", last_session(day))
    for fund in raw["funds"]:
        if fund["as_of"] != day:
            raise ValueError("wrong_capture_date")
        symbol = fund["etf"]
        market = dated(unpack(fund.get("market")))
        daily = dated(unpack(fund.get("daily")))
        daily.attrs["published_flows"] = {int(k):v for k,v in fund.get("published", {}).items()}
        flows = trailing_flows(daily, day) if not daily.empty else None
        # Only for an isolated vendor-format sensitivity. Leave the official input untouched.
        alternate = None
        if not daily.empty:
            off = daily.index.difference(sessions(daily.index[0], daily.index[-1]))
            flat = (daily["Net Flows"].eq(0) & daily["Price Impact"].eq(0)
                    & daily["Ending AUM"].diff().eq(0))
            alternate = trailing_flows(daily.drop(off[flat.loc[off].to_numpy()]), day)
        prices = market.get("Adj Close", pd.Series(dtype=float)).reindex(grid)
        ret = prices.pct_change(fill_method=None).iloc[1:].to_frame(symbol)
        fee = fund.get("fee")
        old = prices.iloc[1:].pct_change(fill_method=None).dropna()
        if fee:
            old = (1+old) * (1-fee)**(1/252) - 1
        ret.attrs["original_returns"] = {symbol: old.to_dict()}
        assets = daily.get("Ending AUM", pd.Series(dtype=float))
        activity = quarterly_activity(market, assets, day) if not market.empty else pd.DataFrame()
        constituents, factors, shares, filings = [], [], {}, {}
        for h in fund["holdings"]:
            name = h["Ticker"]
            info = raw["issuers"].get(name, {})
            constituents.append({**h, "Trailing PE": info.get("Trailing PE"), "Forward PE": info.get("Forward PE")})
            factors.append({"Ticker":name, **info.get("factors", {}), "Book Value": info.get("Book Value"),
                            "Shares Outstanding":info.get("shares"), "Total Debt":info.get("debt")})
            shares[name] = info.get("shares")
            filings[name] = extra["filings"].get(name)
        inception = fund.get("inception")
        metadata = {"Sample":"Real", "Age years": (pd.Timestamp(day)-pd.Timestamp(inception)).days/365.25 if inception else None,
                    "AUM USD":fund.get("aum"), "Holdings":extra["counts"].get(symbol),
                    "Price through":str(market.index[-1].date()) if not market.empty else None,
                    "Errors":", ".join(fund["errors"]), "alternate":alternate}
        history = pd.DataFrame({"Dollar Volume": market.Close*market.Volume}) if not market.empty else None
        yield dict(etf=symbol, as_of=day, available=day, period="3Y", holdings_df=pd.DataFrame(constituents),
                   factor_df=pd.DataFrame(factors), returns_df=ret, activity_df=activity,
                   expense_ratio=fee, stocks=filings, outstanding_shares=shares, days=180,
                   financial_growth_loader=lambda t: unpack(raw["issuers"].get(t,{}).get("growth")),
                   flows=flows, risk_free_history=risk, liquidity_history=history, reference=ref,
                   adjusted_close=market.get("Adj Close")), metadata


def examples():
    for index in range(len(CASES)):
        yield dict(**snapshot(index), reference=example_reference()), {"Sample": "Regression"}


def stress():
    """Controlled variation in age, signed flows, market trades and missing evidence."""
    end = pd.Timestamp("2026-12-15")
    grid = horizon_sessions("3Y", end)
    for i in range(24):
        etf = f"Sim-{i+1:02d}"
        n = (63,126,252,len(grid)-1)[i%4]
        t = np.arange(n)
        prices = pd.Series(np.r_[100,100*(1 + .0002*(i%7-3) + .012*np.sin(t/4+i)).cumprod()], index=grid[-n-1:])
        ret = prices.pct_change(fill_method=None).dropna().to_frame(etf)
        h = pd.DataFrame({"Ticker":["ISSUER"], "Portfolio Weight":[.2+.1*(i%8)]})
        factors = pd.DataFrame([{"Ticker":"ISSUER", **{name:value for name,value in zip(FACTOR_WEIGHTS,
            [.003*i, .004*(i%10), .03*(i%13)-.15, .01*(i%9-4), (i%9)/4])}}])
        tx = dict(date="2026-08-01", change="A" if i%2 else "D", amount=100*(i%5+1),
                  transaction_code="P" if i%2 else "S", market_verified=True)
        filings = [{"date":tx["date"], "filing_date":"2026-08-03", "non_deriv_trades":[tx]}]
        days = sessions("2026-09-14",end)
        base = 10.**(6+i%6)
        daily = pd.DataFrame({"Net Flows":0., "Price Impact":0.},index=days)
        daily.loc[days[[2,25,48]], "Net Flows"] = base*np.array([.02, -.01, .02*(i%11-5)])
        daily["Ending AUM"] = base + daily["Net Flows"].cumsum()
        hist = pd.DataFrame({"Dollar Volume": 10.+2*i, "Spread": .001*(1+i%5)},index=grid[-40:])
        if i%3:
            hist = hist.drop(columns="Spread" if i%3==1 else "Dollar Volume")
        yield dict(etf=etf,as_of=end,period="3Y",holdings_df=h,factor_df=factors,returns_df=ret,
                   activity_df=pd.DataFrame(),expense_ratio=.0004*i,stocks={"ISSUER":filings},
                   outstanding_shares={"ISSUER":1000000},days=180,flows=trailing_flows(daily,end),
                   reference=example_reference(),liquidity_history=hist,adjusted_close=prices,
                   evidence31={"daily":daily,"qualified":True}), {
                   "Sample":"Stress", "AUM USD":base, "Age years": n/252}
