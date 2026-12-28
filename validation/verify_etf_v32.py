"""Independent offline v3.2 checks. Standard library only, no dashboard imports."""
import csv
from collections import Counter
from datetime import date, timedelta
import gzip
from hashlib import sha256
import json
from math import fsum, isclose
from pathlib import Path
from xml.etree import ElementTree as ET
import zipfile

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"outputs/etf-v32"
WEIGHTS = dict(quality=.32, trend=.18, insider=.14, expense=.13, risk=.08, flow=.10, liquidity=.05)


def eq(value, other):
    assert isclose(float(value), float(other), rel_tol=0, abs_tol=1e-12), (value, other)


def read(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def verify():
    if not __debug__:
        raise RuntimeError("Run without -O")
    with (OUT/"ETF_COMPARISON_V32.csv").open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    doc = read(OUT/"issuer_audit.json.gz")
    baseline = json.loads((OUT/"before.json").read_bytes())
    raw = read(ROOT/"validation/capture31-2026-12-19/funds.json.gz")
    assert len(rows) == len(raw) == len({r["ETF"] for r in rows}) == 15
    assert len(doc["outcomes"]) == 128
    assert (ROOT/"validation/brief32/reproduced.csv").read_bytes() == (ROOT/"validation/brief32/Frozen_Baseline.csv").read_bytes()
    codes, reasons = Counter(), Counter()
    start = (date.fromisoformat(doc["refresh"]["day"]) - timedelta(days=179)).isoformat()
    with zipfile.ZipFile(ROOT/"validation/sec32-2026-12-20.zip") as archive:
        def source(info):
            name = sha256(info["url"].encode()).hexdigest() + ".gz"
            header, raw = gzip.decompress(archive.read(name)).split(b"\n",1)
            assert info == json.loads(header) and sha256(raw).hexdigest() == info["sha256"]
            assert info["retrieved"] <= doc["refresh"]["cutoff"]
            return raw
        for symbol, win in doc["windows"].items():
            evidence = doc["outcomes"][symbol]
            if not win["complete"]:
                assert evidence["score"] is None and win["failures"]
                continue
            required = set()
            for header in win["index"]:
                page = json.loads(source(header))
                page = page["filings"]["recent"] if "filings" in page else page
                for form, day, key in zip(page["form"],page["filingDate"],page["accessionNumber"], strict=True):
                    if form in ("4","4/A") and start <= day <= win["through"]:
                        required.add(key)
            assert required == set(win["required"]) <= {f["accession_number"] for f in win["records"]}
            for record in win["records"]:
                root = ET.fromstring(source(record["source"]))
                assert root.findtext("issuer/issuerCik").strip().zfill(10) == win["cik"]
                table = root.findall(".//nonDerivativeTransaction")
                assert len(table) == len(record["non_deriv_trades"])
                for i, t in enumerate(table,1):
                    if record["accession_number"] in required and t.findtext("transactionDate/value") >= start:
                        code = t.findtext("transactionCoding/transactionCode").strip()
                        if code in ("P","S"):
                            codes[code] += 1
                            if evidence["score"] is not None:
                                decision, = [a for a in evidence["rows"] if a["accession"] == record["accession_number"]
                                             and a["row"] == i]
                                linked = " ".join(record["notes"][n.attrib["id"]] for n in t.findall(".//footnoteId"))
                                assert decision["reason"] in ("tax_withholding","planned")
                                assert ("10b5-1" if decision["reason"]=="planned" else "tax") in linked.lower()
            for item in evidence["rows"]:
                if item["code"] in ("P","S"):
                    reasons[item["reason"]] += 1
                    assert "signed_shares" not in item
            if evidence["score"] is not None:
                assert evidence["status"] == "excluded_only" and evidence["score"] == 5
                assert doc["basis"][symbol]["split_history_complete"]
    print("PASS SEC source hashes, accessions and Table I rows", dict(codes))
    print("Row decisions", sum(reasons.values()), dict(reasons))
    for r, fund in zip(rows,raw,strict=True):
        assert r["ETF"] == fund["etf"]
        names = sorted(fund["holdings"],key=lambda h:(-h["Portfolio Weight"],h["Ticker"]))[:10]
        assert {h["Ticker"]:h["Portfolio Weight"] for h in names} == json.loads(r["yahoo_weights"])
        assert baseline["funds"][r["ETF"]]["holdings"] == names
        eligible = [h for h in names if doc["outcomes"][h["Ticker"]]["score"] is not None]
        eq(fsum(h["Portfolio Weight"] for h in eligible),r["new_insider_reliability"])
        assert len(eligible) == int(r["new_covered_names"])
        for prefix in ("old","new"):
            changes, covered = [], []
            for key, weight in WEIGHTS.items():
                tag = prefix + "_" + key
                reliability = float(r[tag+"_reliability"])
                raw_score = r[tag+"_observed"]
                assert 0 <= reliability <= 1
                if not reliability:
                    assert not raw_score and not r[tag+"_adjusted"]
                else:
                    eq(5 + reliability*(float(raw_score)-5),r[tag+"_adjusted"])
                deviation = weight*reliability*(float(raw_score or 5)-5)
                eq(deviation, r[tag+"_contribution"])
                eq(100*weight*reliability, r[tag+"_coverage_pp"])
                covered.append(weight*reliability)
                changes.append(deviation)
                if key not in ("liquidity","insider"):
                    for field in ("_adjusted","_observed","_reliability","_contribution"):
                        assert r["old_"+key+field] == r["new_"+key+field]
                eq(float(r["new_"+key+"_contribution"])-float(r["old_"+key+"_contribution"]),
                   r[key+"_contribution_delta"])
            eq(5 + fsum(changes), r[prefix+"_composite"])
            eq(100*fsum(covered), r[prefix+"_coverage_pct"])
            assert (fsum(covered) < .8) == (r[prefix+"_review"] == "True")
        eq(r["liquidity_adjusted"],r["new_liquidity_adjusted"])
        eq(float(r["new_composite"])-float(r["old_composite"]),r["composite_delta"])
        eq(r["composite_delta"],r["liquidity_contribution_delta"])
        eq(r["refresh_composite_delta"],0)
    print("PASS 15 Yahoo-only portfolios, 210 component rows, 30 composites, coverage, review flags and deltas")
    print("Covered issuers", sum(t["score"] is not None for t in doc["outcomes"].values()),
          "covered funds",sum(float(r["new_covered_assets_pct"])>0 for r in rows),
          "qualifying trades",sum(int(r["new_verified_purchases"])+int(r["new_verified_sales"]) for r in rows))


if __name__ == "__main__":
    verify()
