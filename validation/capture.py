"""Freeze public inputs for the ETF list in the app's notebook. Never execute notebook cells."""
import ast
import gzip
import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import time

import pandas as pd
import requests
import yfinance as yf

from components.tables import fetch_yoy_financials
from data.analytics import canonical_ticker, extract_factors
from data.etf_flows import _daily_flows
from data.measurements import number

ROOT = Path(__file__).parent
DAY = pd.Timestamp.now(tz="America/New_York").date().isoformat()


def universe():
    notebook = json.loads(Path("fund_overlap.ipynb").read_text(encoding="utf-8"))
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            for stmt in ast.parse("".join(cell["source"])).body:
                if isinstance(stmt, ast.Assign) and getattr(stmt.targets[0], "id", "") == "etfs":
                    return ast.literal_eval(stmt.value)
    raise ValueError("no_etf_list")


def frame(df):
    return json.loads(df.to_json(orient="split", date_format="iso", double_precision=15))


def fund(symbol):
    t = yf.Ticker(symbol)
    row = dict(etf=symbol, as_of=DAY, errors=[], holdings=[])
    try:
        prices = t.history(period="5y", auto_adjust=False, raise_errors=True)
        prices.index = prices.index.tz_localize(None)
        row["market"] = frame(prices[["Adj Close", "Close", "Volume"]].loc[:DAY])
    except Exception as exc:
        row["errors"].append("prices " + type(exc).__name__)
    try:
        info = t.info
        row["aum"] = number(info.get("totalAssets"))
        stamp = number(info.get("fundInceptionDate"))
        if stamp:
            row["inception"] = str(pd.Timestamp(stamp, unit="s").date())
        row["count"] = number(info.get("holdingsCount") or info.get("numberOfHoldings"))
    except Exception as exc:
        row["errors"].append("metadata " + type(exc).__name__)
    try:
        fd = t.funds_data
        row["fee"] = number(fd.fund_operations.loc["Annual Report Expense Ratio"].iloc[0])
        row["holdings"] = [{"Ticker": canonical_ticker(name), "Portfolio Weight": number(weight)}
                           for name, weight in fd.top_holdings["Holding Percent"].items() if name]
    except Exception as exc:
        row["errors"].append("profile " + type(exc).__name__)
    try:
        daily = _daily_flows(symbol, DAY)
        row["daily"] = frame(daily.loc[:DAY].tail(520))
        row["published"] = daily.attrs["published_flows"]
    except Exception as exc:
        row["errors"].append("ETFdb " + type(exc).__name__)
    print(symbol, len(row["holdings"]), row.get("fee"), row["errors"], flush=True)
    return row


def issuer(symbol):
    row = {}
    try:
        info = yf.Ticker(symbol).info
        for key, name in [("trailingPE", "Trailing PE"), ("forwardPE", "Forward PE"),
                          ("sharesOutstanding", "shares"), ("bookValue", "Book Value")]:
            row[name] = number(info.get(key))
        row["debt"] = number(info.get("totalDebt"))
    except Exception:
        pass
    try:
        row["growth"] = frame(fetch_yoy_financials(symbol))
    except Exception:
        pass
    values = extract_factors(symbol)
    if values:
        row["factors"] = {k: number(v) for k, v in values.items() if k not in ("Ticker", "Sector")}
    return symbol, row


def rates():
    # Annual three-month Treasury yield, converted from percent to fraction.
    url = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DGS3MO"
    try:
        from io import StringIO
        response = requests.get(url, timeout=30)
        response.raise_for_status()
        series = pd.read_csv(StringIO(response.text), index_col=0)["DGS3MO"]
        return (pd.to_numeric(series, errors="coerce").dropna().loc[:DAY].tail(1300) / 100).to_dict()
    except Exception as exc:
        print("Rates unavailable", type(exc).__name__)
        return {}


def save(data):
    path = ROOT / f"inputs-{DAY}.json.gz"
    tmp = path.with_suffix(".tmp")
    with gzip.open(tmp, "wt", encoding="utf8") as fh:
        json.dump(data, fh, allow_nan=False)
    tmp.replace(path)


if __name__ == "__main__":
    if (ROOT / f"inputs-{DAY}.json.gz").exists():
        raise FileExistsError("snapshot already exists")
    with ThreadPoolExecutor(max_workers=3) as pool:
        yields = pool.submit(rates)
        data = dict(funds=list(pool.map(fund, universe())), rates=yields.result(), issuers={})
        save(data)
        tickers = sorted({h["Ticker"] for f in data["funds"] for h in f["holdings"]})
        for i, (ticker, record) in enumerate(pool.map(issuer, tickers), 1):
            data["issuers"][ticker] = record
            if i % 5 == 0:
                save(data)
                print(f"Captured {i} of {len(tickers)} issuers", flush=True)
    save(data)
