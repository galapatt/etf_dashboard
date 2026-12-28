"""Independent, same-day reference and evidence checks. No changes to the app's SEC cache."""
from pathlib import Path
import gzip
import json
import time
import xml.etree.ElementTree as ET

import pandas as pd
import requests
import yfinance as yf
from data.measurements import calendar, last_session, number
from data.insider_data import fetch_sec_filings
from components.tables import get_fund_holding_count
from validation.capture import ROOT, DAY

# The 11-sector series published by State Street. This file is a validation input only.
SECTORS = "XLC XLY XLP XLE XLF XLV XLI XLB XLRE XLK XLU".split()


def treasury():
    values = {}
    for year in [int(DAY[:4])-1, int(DAY[:4])]:
        try:
            response = requests.get("https://home.treasury.gov/resource-center/data-chart-center/interest-rates/pages/xml",
                                    params={"data": "daily_treasury_yield_curve", "field_tdr_date_value": year}, timeout=15)
            response.raise_for_status()
            for props in ET.fromstring(response.content).iterfind(".//{*}properties"):
                date = props.findtext("{*}NEW_DATE")[:10]
                value = number(props.findtext("{*}BC_3MONTH"))
                if value is not None and date <= DAY:
                    values[date] = value / 100
        except Exception as exc:
            print("Treasury unavailable", exc)
    return values


def check_filings(symbol, cik):
    # Include only independently verified complete cached issuer windows.
    trades = json.loads(Path(f"forms/a4_forms/{symbol}.json").read_text(encoding="utf-8"))
    cache = {trade.get("accession_number"): trade for trade in trades if "ERROR" not in trade}
    recent = fetch_sec_filings(cik)
    cutoff = pd.Timestamp(DAY) - pd.Timedelta(days=179)
    valid = recent.loc[pd.to_datetime(recent.filingDate).between(cutoff, pd.Timestamp(DAY))]
    missing = valid.index.difference(list(cache))
    if len(missing):
        return None
    output = []
    for identifier, row in valid.iterrows():
        cached = cache[identifier]
        output.append({"date": cached["date"], "filing_date": row.filingDate,
                       "accession_number": identifier, "non_deriv_trades": [
                           {k:t.get(k) for k in ("transaction_code","date","change","amount","ownership_type","indirect_nature")}
                           for t in cached["non_deriv_trades"]]})
    return output


if __name__ == "__main__":
    data = json.load(gzip.open(ROOT/f"inputs-{DAY}.json.gz"))
    result = {"rates": treasury(), "reference": [], "counts": {}, "filings": {}}
    path = ROOT/f"supplement-{DAY}.json"
    if path.exists():
        raise FileExistsError(path)
    end = last_session(DAY)
    grid = calendar().sessions_window(end, -20)
    for etf in SECTORS:
        hist = yf.Ticker(etf).history(period="3mo", auto_adjust=False)
        if hist.empty:
            continue
        hist.index = hist.index.tz_localize(None)
        volume = (hist.Close * hist.Volume).reindex(grid)
        if volume.notna().all():
            result["reference"].append({"ETF": etf, "As Of": str(end.date()), "Available": DAY,
                                        "Median Dollar Volume": float(volume.median())})
    print("Rates", len(result["rates"]), "Reference", len(result["reference"]), flush=True)
    path.write_text(json.dumps(result))
    for f in data["funds"]:
        result["counts"][f["etf"]] = get_fund_holding_count(f["etf"])
        print(f["etf"], result["counts"][f["etf"]], flush=True)
        path.write_text(json.dumps(result))
    directory = json.load(open("assets/company_tickers.json"))
    for symbol in data["issuers"]:
        if symbol not in directory or not Path(f"forms/a4_forms/{symbol}.json").exists():
            continue
        try:
            trades = check_filings(symbol, directory[symbol])
            if trades is not None:
                result["filings"][symbol] = trades
                path.write_text(json.dumps(result))
                print("Verified", symbol, len(trades), flush=True)
        except Exception as exc:
            print("SEC metadata unavailable", str(exc)[:120])
            break
    print("Eligible",len(result["filings"]))
