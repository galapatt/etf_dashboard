"""SEC submissions and primary ownership XML. Only immutable documents are reused live."""
from datetime import date, datetime, timedelta, timezone
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re
from threading import Lock
import time
from uuid import uuid4
from xml.etree import ElementTree as ET

import requests

from src.config import HEADER

SUBMISSIONS = "https://data.sec.gov/submissions/"
ARCHIVE = "https://www.sec.gov/Archives/edgar/data/"
WINDOW = 180
_lock = Lock()
_next_request = 0.


def now():
    return datetime.now(timezone.utc).isoformat()


def fetch(session, url):
    """Serialize requests and retries across dashboard callbacks, below SEC fair access limits."""
    global _next_request
    with _lock:
        for attempt in range(4):
            time.sleep(max(0., _next_request - time.monotonic()))
            _next_request = time.monotonic() + .18
            try:
                response = session.get(url, headers=HEADER, timeout=18)
                if response.status_code not in (429, 500, 502, 503, 504) or attempt == 3:
                    response.raise_for_status()
                    return response.content, now()
                retry = response.headers.get("Retry-After", "")
            except (requests.Timeout, requests.ConnectionError):
                if attempt == 3:
                    raise
                retry = ""
            time.sleep(max(3 * 2**attempt, int(retry) if retry.isdecimal() else 0))


def digest(raw):
    return sha256(raw).hexdigest()


class Documents:
    """Store source bytes with retrieval time, URL and checksum. Never infer completeness from disk."""
    def __init__(self, folder="forms/sec32", *, offline=False, getter=None):
        self.folder = folder if offline and hasattr(folder, "joinpath") else Path(folder)
        self.offline = offline
        self.submissions = None
        self.session = requests.Session()
        self.getter = getter or (lambda url: fetch(self.session, url))

    def read(self, url, parse, *, immutable=False):
        path = self.folder / (digest(url.encode()) + ".gz")
        if self.offline or (immutable and path.is_file()):
            try:
                header, raw = gzip.decompress(path.read_bytes()).split(b"\n", 1)
                info = json.loads(header)
                if info["url"] != url or info["sha256"] != digest(raw) or not info["retrieved"]:
                    raise ValueError("corrupt_source")
                return parse(raw), info
            except (OSError, EOFError, KeyError, ValueError, ET.ParseError):
                if self.offline:
                    raise ValueError("source_unavailable") from None
        raw, stamp = self.getter(url)
        result = parse(raw)
        info = dict(url=url, sha256=digest(raw), retrieved=stamp)
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix("." + uuid4().hex)
        temp.write_bytes(gzip.compress(json.dumps(info).encode() + b"\n" + raw, mtime=0))
        temp.replace(path)
        return result, info

    def reconcile(self, cik, active, start, day):
        """A previously indexed, still in-window accession cannot disappear silently."""
        if self.offline:
            return
        path = self.folder / (cik + ".index.json")
        with _lock:
            if path.exists():
                previous = json.loads(path.read_bytes())
                for key, filed in previous.items():
                    if start <= date.fromisoformat(filed) <= day and active.get(key) != filed:
                        raise ValueError("cached_index_conflict")
            tmp = path.with_suffix("." + uuid4().hex)
            tmp.write_text(json.dumps(active, sort_keys=True), encoding="utf8")
            tmp.replace(path)


def document_root(raw):
    doc = ET.fromstring(raw)
    for tag in doc.iter():
        tag.tag = tag.tag.split("}")[-1]
    return doc


def xml_root(raw):
    doc = document_root(raw)
    if doc.tag != "ownershipDocument" or not any(doc.find(x) is not None for x in
                                                ("nonDerivativeTable", "derivativeTable")):
        raise ValueError("missing_ownership_document")
    return doc


def primary_url(cik, row):
    name = row["primaryDocument"].split("/")[-1]
    if not re.fullmatch(r"[\w.-]+\.xml", name, re.I):
        raise ValueError("invalid_primary_document")
    return ARCHIVE + str(int(cik)) + "/" + row["accessionNumber"].replace("-", "") + "/" + name


def index_rows(page):
    cols = ["form", "accessionNumber", "filingDate", "acceptanceDateTime", "primaryDocument", "reportDate"]
    for values in zip(*(page[key] for key in cols), strict=True):
        row = dict(zip(cols, values))
        date.fromisoformat(row["filingDate"])
        if not row["form"] or not re.fullmatch(r"\d{10}-\d{2}-\d{6}", row["accessionNumber"]):
            raise ValueError("invalid_index")
        yield row


def acquisition(symbol, cik, day, store):
    """Reconcile each required accession, including earlier pages and candidate amendment parents."""
    start = day - timedelta(days=WINDOW - 1)
    sources, filings, failures = [], {}, []
    window = dict(symbol=symbol, cik=cik, through=day.isoformat(), complete=False, index=sources,
                  filings=filings, failures=failures, required=[], index_from=None)
    try:
        if not isinstance(cik, str) or not re.fullmatch(r"\d{10}", cik):
            raise ValueError("missing_cik")
        data, info = store.read(SUBMISSIONS + "CIK" + cik + ".json", json.loads)
        sources.append(info)
        tickers = data["tickers"]
        if str(data["cik"]).zfill(10) != cik or symbol not in tickers:
            raise ValueError("issuer_mismatch")
        store.submissions = data
        window.update(tickers=tickers, issuer=data["name"])
        pages = data["filings"]["files"]
        if not isinstance(pages, list):
            raise ValueError("index_pages_unknown")
        rows = {}
        loaded = set()

        def add(page):
            for row in index_rows(page):
                key = row["accessionNumber"]
                if rows.setdefault(key, row) != row:
                    raise ValueError("conflicting_index")

        def extend(since):
            for page in pages:
                name = page["name"]
                if not re.fullmatch("CIK" + cik + r"-submissions-\d+\.json", name):
                    raise ValueError("invalid_page")
                if name not in loaded and date.fromisoformat(page["filingTo"]) >= since:
                    more, header = store.read(SUBMISSIONS + name, json.loads)
                    sources.append(header)
                    if len(more["form"]) != page["filingCount"]:
                        raise ValueError("incomplete_page")
                    add(more)
                    loaded.add(name)
            first = min((r["filingDate"] for r in rows.values()), default=None)
            if not first or first > since.isoformat():
                raise ValueError("short_index")
            window["index_from"] = first

        add(data["filings"]["recent"])
        extend(start)

        def required(begin, end):
            return {key for key, r in rows.items() if r["form"] in ("4", "4/A")
                    and begin.isoformat() <= r["filingDate"] <= end.isoformat()}

        pending = required(start, day)
        window["required"] = sorted(pending)
        store.reconcile(cik, {k:rows[k]["filingDate"] for k in pending}, start, day)
        attempted = set()
        while pending:
            key = min(pending)
            pending.remove(key)
            attempted.add(key)
            row = rows[key]
            url = primary_url(cik, row)
            try:
                root, source = store.read(url, xml_root, immutable=True)
                filings[key] = dict(row, source=source, root=root)
                if row["form"] == "4/A" and root.findtext("dateOfOriginalSubmission"):
                    original = date.fromisoformat(root.findtext("dateOfOriginalSubmission").strip())
                    if original < start:
                        extend(original)
                        pending.update(required(original, original) - attempted)
            except (OSError, ValueError, ET.ParseError) as exc:
                failures.append(dict(accession=key, reason=str(exc), url=url))
        window["complete"] = not failures
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
        failures.append(dict(reason=str(exc)))
    return window
