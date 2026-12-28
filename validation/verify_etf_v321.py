"""Independent frozen-evidence verifier. Standard library only. No scoring imports."""
import ast
from collections import Counter
import csv
from datetime import date, datetime, timedelta
import gzip
from hashlib import sha256
import json
from math import fsum, isclose, prod
from pathlib import Path
import re
import xml.etree.ElementTree as ET
from zipfile import ZipFile

from validation.verify_etf_v32 import verify as verify_old

ROOT = Path(__file__).resolve().parents[1]
NEW = ROOT / "outputs/etf-v321"
OLD = ROOT / "outputs/etf-v32"
VAL = ROOT / "validation"


def read(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def csv_rows(path):
    with path.open(encoding="utf8", newline="") as stream:
        return list(csv.DictReader(stream))


def eq(x,y):
    if x in (None,"") or y in (None,""):
        assert x in (None,"") and y in (None,""), (x,y)
    else:
        assert isclose(float(x),float(y),rel_tol=0,abs_tol=1e-12), (x,y)


def stock_weights():
    p = json.loads((NEW/"stock_policy.json").read_bytes())["stock"]
    tree = ast.parse((ROOT/"src/config.py").read_text(encoding="utf-8-sig"))
    direct, = [ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign)
               and getattr(n.targets[0],"id",None)=="TRADE_WEIGHTS"]
    assert direct == p["direct"]
    return p


def coefficient(t,p):
    if t["ownership_type"]=="D":
        return p["direct"].get(t["transaction_code"],p["direct_default"])
    assert t["ownership_type"]=="I"
    desc = re.sub(r"\(\d+\)","",t["indirect_nature"]).lower()
    for _,keys,weight in p["indirect"]:
        if any(word in desc for word in keys):
            return weight
    return p["indirect_default"]


def stock_score(recent, prior, denominator):
    score = 5+2*(.7*(10000*recent/denominator)+.3*(10000*prior/denominator))
    return max(0.,min(10.,score))


def matched(p):
    data = read(VAL/"brief321/matched_inputs.json.gz")
    scores = {}
    end = date.fromisoformat(data["as_of"])
    for k,info in data["issuers"].items():
        sums = [[],[]]
        for t in info["rows"]:
            age=(end-date.fromisoformat(t["date"])).days
            assert 0<=age<180
            v = float(t["amount"])*coefficient(t,p)*t["scale"]
            sums[int(age>=90)].append(v if t["change"]=="A" else -v)
        scores[k] = stock_score(*map(fsum,sums),info["shares"])
        eq(scores[k],info["expected_score"])
    assert len(scores)==61 and sum(len(v["rows"]) for v in data["issuers"].values())==3833
    return scores


def expected_exclusion(k,w,b,previous,rows):
    # Use the earlier audit's amendment adjudications, then independently check
    # the listing, denominator and every active title in this fixed capture.
    if not w["cik"]:
        assert not w["complete"] and w["failures"][0]["reason"]=="missing_cik"
        return "missing_cik"
    assert w["complete"] and not w["failures"] and w["symbol"]==b["symbol"]==k and k in w["tickers"]
    if "amendment_unresolved" in previous["reason"]:
        assert any(f["form"]=="4/A" for f in w["records"])
        return "amendment_unresolved"
    if len(w["tickers"])>1:
        return "multiple_securities"
    if not b["split_history_complete"] or not b["prices"] or b["quoteType"]!="EQUITY":
        return "basis_unknown"
    if not b["shares"]:
        return "missing_dated_shares"
    stamp=max(d for d,_ in b["shares"])
    if not 0 <= (date(2026,12,18)-date.fromisoformat(stamp)).days <= 31:
        return "stale_or_future_shares"
    if {q for d,q in b["shares"] if d==stamp}!={b["sharesOutstanding"]}:
        return "conflicting_shares"
    # Independent plain-title check, excluding qualified classes and units.
    kinds=set()
    for t in rows:
        if not float(t["amount"]):
            continue
        title=" ".join(t["sec_title"].lower().split())
        title=re.sub(r"^\$[.\d]+ par value ","",title)
        title=re.sub(r"\s*[,-]?\s*(?:par value )?\$[\d./-]+(?: par value| value)?(?: per share)?$","",title)
        if title not in {"common","common stock","comm stock","common shares","ordinary shares"}:
            return "security_unverified"
        kinds.add(title.split()[0]=="ordinary")
    return "ambiguous_units" if len(kinds)>1 else ""


def check_xml(z,doc):
    info=doc["source"]
    path=sha256(info["url"].encode()).hexdigest()+".gz"
    raw=gzip.decompress(z.read(path)).split(b"\n",1)[1]
    root=ET.fromstring(raw)
    assert sha256(raw).hexdigest()==info["sha256"]
    for i,(xml,t) in enumerate(zip(root.findall(".//nonDerivativeTransaction"),doc["non_deriv_trades"],strict=True),1):
        assert i==t["row"]
        fields=dict(date="transactionDate/value",sec_title="securityTitle/value",
                    transaction_code="transactionCoding/transactionCode",change="transactionAmounts/transactionAcquiredDisposedCode/value",
                    amount="transactionAmounts/transactionShares/value",ownership_type="ownershipNature/directOrIndirectOwnership/value",
                    indirect_nature="ownershipNature/natureOfOwnership/value")
        assert all((xml.findtext(path) or "").strip()==t[field] for field,path in fields.items())


def check_issuers(p,a):
    summary={x["symbol"]:x for x in csv_rows(NEW/"ISSUERS_128.csv")}
    ledger=csv_rows(NEW/"TABLE_I_DECISIONS.csv")
    indexed={(t["symbol"],t["accession"],int(t["row"])):t for t in ledger}
    assert len(indexed)==len(ledger) and len(summary)==len(a["windows"])==128
    scores={}
    end=date.fromisoformat(a["refresh"]["day"])
    cutoff=datetime.fromisoformat(a["refresh"]["cutoff"])
    with ZipFile(VAL/f"sec32-{end}.zip") as z:
        for k,w in a["windows"].items():
            prev=a["outcomes"][k]
            b=a["basis"][k]
            line=summary[k]
            active=[]
            replaced={(d["parent"],d["original_row"]) for d in prev["amendments"]}
            for doc in w["records"]:
                check_xml(z,doc)
                assert datetime.fromisoformat(doc["accepted"].replace("Z","+00:00")) <= datetime.fromisoformat(doc["source"]["retrieved"]) <= cutoff
                for t in doc["non_deriv_trades"]:
                    entry=indexed.pop((k,doc["accession_number"],t["row"]))
                    assert entry["amount"]==t["amount"] and entry["title"]==t["sec_title"]
                    age=(end-date.fromisoformat(t["date"])).days
                    if (doc["accession_number"],t["row"]) in replaced:
                        assert entry["decision"]=="superseded"
                    elif 0<=age<180:
                        active.append((t,age,entry))
                    else:
                        assert entry["decision"]=="outside_window"
            problem=expected_exclusion(k,w,b,prev,[t for t,_,_ in active])
            assert line["reason"]==problem, (k,line["reason"],problem)
            if problem:
                assert line["score"]=="" and all(e["decision"]=="quarantine: "+problem and not e["applied_weighted_shares"]
                                                for _,_,e in active)
                continue
            for stamp in (b["retrieved"],b["split_retrieved"]):
                assert datetime.fromisoformat("2026-12-18T21:00:00+00:00")<=datetime.fromisoformat(stamp)<=cutoff
            denominator=max(d for d,_ in b["shares"])
            assert line["shares_date"]==denominator and b["sharesOutstanding"]>0
            eq(line["shares"],b["sharesOutstanding"])
            sums=[[],[]]
            for t,age,e in active:
                when=t["date"]
                assert when not in b["splits"] and denominator not in b["splits"]
                lo,hi=sorted((when,denominator))
                scale=prod(v for d,v in b["splits"].items() if lo<d<hi)
                if when>denominator:
                    scale=1/scale
                n=float(t["amount"])
                assert n>=0 and t["transaction_code"] and t["change"] in ("A","D")
                if n==0:
                    assert e["decision"]=="zero_quantity"
                    continue
                c=coefficient(t,p)
                value=(n if t["change"]=="A" else -n)*c*scale
                eq(e["coefficient"],c)
                eq(e["scale"],scale)
                eq(e["applied_weighted_shares"],value)
                assert e["decision"]==("weighted" if c else "zero_weight")
                sums[int(age>=90)].append(value)
            recent,prior=map(fsum,sums)
            eq(line["recent_weighted"],recent)
            eq(line["prior_weighted"],prior)
            scores[k]=stock_score(recent,prior,b["sharesOutstanding"])
            eq(line["score"],scores[k])
    assert not indexed
    print("PASS",len(summary),"issuer decisions,",len(ledger),"raw Table I rows,",len(scores),"eligible issuers")
    return scores

def verify():
    if not __debug__:
        raise RuntimeError("Run verification with assertions enabled")
    verify_old()
    p=stock_weights()
    a=read(OLD/"issuer_audit.json.gz")
    final=check_issuers(p,a)
    frozen=matched(p)
    for k in set(final)&set(frozen):
        eq(final[k],frozen[k])
    print("PASS 3833 matched inputs and 61 reference issuers. Common issuers",len(set(final)&set(frozen)))
    old={k:v["score"] for k,v in a["outcomes"].items() if v["score"] is not None}
    original={r["ETF"]:r for r in csv_rows(OLD/"ETF_COMPARISON_V32.csv")}
    reference={r["ETF"]:r for r in csv_rows(VAL/"brief321/Matched_15_ETFs.csv")}
    funds=csv_rows(NEW/"ETF_COMPARISON_V321.csv")
    parts={(r["ETF"],r["version"],r["Component"]):r for r in csv_rows(NEW/"COMPONENTS_V321.csv")}
    assert len(parts)==210 and len(funds)==len(original)==15
    for row in funds:
        sym=row["ETF"]
        base=original[sym]
        weights=json.loads(base["yahoo_weights"])
        for label,scores in (("old",old),("matched",frozen),("final",final)):
            keys=weights.keys() & scores.keys()
            mass=fsum(weights[k] for k in keys)
            change=fsum((scores[k]-5)*weights[k] for k in keys)
            eq(row[label+"_eligible_count"],len(keys))
            assert set(row[label+"_eligible_names"].split())==keys
            eq(row[label+"_asset_fraction"],mass)
            eq(row[label+"_raw"],fsum(scores[k]*weights[k] for k in keys)/mass if mass else None)
            eq(row[label+"_adjusted"],5+change if mass else None)
            eq(row[label+"_contribution"],.14*change)
            eq(row[label+"_insider_coverage_pp"],14*mass)
            eq(row[label+"_composite"],float(base["new_composite"])-float(base["new_insider_contribution"])+.14*change)
            coverage=float(base["new_coverage_pct"])-float(base["new_insider_coverage_pp"])+14*mass
            eq(row[label+"_total_coverage_pct"],coverage)
            assert str(coverage<80)==row[label+"_review"]
        eq(row["matched_composite"],reference[sym]["matched_composite"])
        for name in {k[2] for k in parts}:
            before,after=[parts[sym,v,name] for v in ("v3.2","v3.2.1")]
            if name!="Insider Flow":
                assert all(before[x]==after[x] for x in before if x!="version")
            for part,label in ((before,"old"),(after,"final")):
                eq(part["Effective allocation"],float(part["Coefficient"])*float(part["Reliability"]))
                eq(part["Contribution"],float(part["Coefficient"])*(float(part["Score"] or 5)-5))
                if name=="Insider Flow":
                    eq(part["Score"],row[label+"_adjusted"])
        for version,label in (("v3.2","old"),("v3.2.1","final")):
            pieces=[v for (k,ver,_),v in parts.items() if k==sym and ver==version]
            eq(row[label+"_composite"],5+fsum(float(v["Contribution"]) for v in pieces))
            eq(row[label+"_total_coverage_pct"],100*fsum(float(v["Effective allocation"]) for v in pieces))
        for first,second in (("weighting_only_delta","row_scope_delta_on_final_issuers"),
                             ("matched_delta","eligibility_delta"),("common_issuer_delta","added_removed_issuer_delta")):
            eq(row["composite_delta"],float(row[first])+float(row[second]))
        eq(row["rank_change"],int(row["old_rank"])-int(row["final_rank"]))
    for label in ("old","matched","final"):
        for i,row in enumerate(sorted(funds,key=lambda r:(-float(r[label+"_composite"]),r["ETF"])),1):
            assert int(row[label+"_rank"])==i
    print("PASS 15 matched comparisons, 210 old/new components, coverage, rankings and attribution")


if __name__=="__main__":
    verify()
