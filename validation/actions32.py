"""Capture Yahoo identity and split history for a separate, same-day Form 4 review."""
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo
import gzip
import json
import time
from urllib.parse import quote

from curl_cffi import requests

NY = ZoneInfo("America/New_York")
OUT = Path("outputs/etf-v32")


def capture(directory, day, destination):
    """Use Yahoo's quote and events arrays before interpolation or zero filling."""
    start = datetime.combine(day-timedelta(days=179), datetime.min.time(), tzinfo=NY)
    end = datetime.combine(day+timedelta(days=1), datetime.min.time(), tzinfo=NY)
    params = dict(interval="1d", events="splits", period1=int(start.timestamp()), period2=int(end.timestamp()))
    with requests.Session(impersonate="chrome") as session:
        results = {}
        for name, cik in directory.items():
            if not cik:
                continue
            url = "https://query1.finance.yahoo.com/v8/finance/chart/" + quote(name, safe="")
            try:
                response = session.get(url, params=params, timeout=12)
                response.raise_for_status()
                data, = response.json()["chart"]["result"]
                results[name] = dict(source=response.url, quote=data)
            except Exception as exc:
                results[name] = dict(error=str(exc))
                print(name, type(exc).__name__, flush=True)
                if "429" in str(exc):
                    break
            results[name]["retrieved"] = datetime.now(timezone.utc).isoformat()
            time.sleep(.55)
    payload = dict(from_date=str(start.date()), through=str(day), observations=results,
                   cutoff=datetime.now(timezone.utc).isoformat())
    with destination.open("xb") as f:
        f.write(gzip.compress(json.dumps(payload, sort_keys=True, allow_nan=False).encode(), mtime=0))
    print("Yahoo action series", len(results), "errors", sum("error" in v for v in results.values()))


if __name__ == "__main__":
    day = datetime.now(NY).date()
    capture(json.loads((OUT/"directory.json").read_text()),day,Path("validation")/f"actions32-{day}.json.gz")
