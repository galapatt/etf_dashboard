"""Reconstruct all 128 symbols from the original offline sources. No network or sponsor input."""
from collections import Counter
import csv
from datetime import date
import gzip
import json
from math import fsum, isclose
from pathlib import Path
import zipfile

from components.clipboard import latest_report_row
from components.ui_layout import etf_score_section
from data.analytics import compute_etf_score, chart_transactions, flow_buckets
from data.insiders32 import collect
from data.insiders321 import policy, score_rows
from data.model31 import insider_observation
from data.prospective import encoded
from data.scoring import ScoreConfig, STOCK_FLOW, V3, composite
from data.sec32 import Documents
from validation.compare32 import archived_frames, checked_basis, components, OUT as OLD
from validation.records31 import CAPTURE, ROOT, load, new_data, population

OUT = OLD.parent / "etf-v321"
BRIEF = ROOT / "brief321"
CFG = ScoreConfig(version=STOCK_FLOW, legacy_activity=True)  # Frozen December 20 comparison.
I = "Insider Flow"


def equal(x, y):
    assert (x is y is None) or isclose(float(x), float(y), abs_tol=1e-12, rel_tol=0), (x, y)


def write(name, rows):
    with (OUT/name).open("w", encoding="utf8", newline="") as f:
        col = list(dict.fromkeys(k for row in rows for k in row))
        writer = csv.DictWriter(f, fieldnames=col)
        writer.writeheader()
        writer.writerows(rows)


def matched():
    fixture = load(BRIEF/"matched_inputs.json.gz")
    report = date.fromisoformat(fixture["as_of"])
    stocks = {}
    assert sum(len(x["rows"]) for x in fixture["issuers"].values()) == 3833
    for ticker, data in fixture["issuers"].items():
        obs = score_rows(data["rows"], report, data["shares"], CFG)
        equal(obs["score"], data["expected_score"])
        # Exercise the actual stock chart on the identical basis and dates.
        filings = [dict(filing_date=row["filing_date"], non_deriv_trades=[
            dict(row, amount=float(row["amount"])*row["scale"])]) for row in data["rows"]]
        stream = ((d,v) for _,d,_,v in chart_transactions(filings, report))
        recent, prior, _ = flow_buckets(stream, report, 180)
        equal(recent, obs["recent_shares"])
        equal(prior, obs["prior_shares"])
        stocks[ticker] = obs
    with (BRIEF/"Matched_15_ETFs.csv").open() as stream:
        expected = {r["ETF"]: r for r in csv.DictReader(stream)}
    assert len(stocks) == 61 and len(expected) == len(fixture["funds"]) == 15
    for ticker, f in fixture["funds"].items():
        raw, mass = insider_observation(f["holdings"], stocks)
        model = composite({I:raw}, {I:mass}, config=CFG)
        entry = components(model)[I]
        check = dict(matched_names=sum(s in stocks for s in f["holdings"]), raw=raw,
                     reliability=mass, adjusted=entry["Score"], contribution=entry["Contribution"],
                     coverage_pp=100*entry["Effective allocation"], baseline_v32=f["old_composite"],
                     matched_composite=f["old_composite"]-f["old_insider_contribution"]+entry["Contribution"])
        for k,v in check.items():
            equal(v, expected[ticker][k])
        equal(check["matched_composite"], f["expected_composite"])
    return stocks, fixture


def rebuild(audit):
    day = date.fromisoformat(audit["refresh"]["day"])
    actions = load(ROOT/f"actions32-{day}.json.gz")
    names = load(CAPTURE/"names.json.gz")
    ids = json.loads((OLD/"directory.json").read_bytes())
    assert len(ids) == 128
    basis = {k:checked_basis(k, load(CAPTURE/f"issuer-{names.index(k)}.json.gz"),actions) for k in ids}
    with zipfile.ZipFile(ROOT/f"sec32-{day}.zip") as z:
        store = Documents(zipfile.Path(z), offline=True)
        windows = {k:collect(k,cik,day,store) for k,cik in ids.items()}
    assert windows == audit["windows"] and basis == audit["basis"]
    bundle = new_data(yahoo_only=True)
    for fund, (record, _) in zip(bundle[0]["funds"], population("B",bundle), strict=True):
        tickers = record["holdings_df"].Ticker
        evidence = record["evidence31"]
        selected = {k:windows[k] for k in tickers}
        evidence.update(cutoff=audit["refresh"]["cutoff"], sec32=selected,
                        basis32={k:basis[k] for k in tickers}, market32=archived_frames(fund,evidence["daily"]))
        evidence["sources"]["filings"] = {"retrieved":max((x["retrieved"] for w in selected.values()
            for x in w["index"]+[f["source"] for f in w["records"]]),default=None)}
        yield fund, dict(record,as_of=str(day),available=str(day))


def metrics(row, prefix, model, held, eligible):
    entry = components(model)[I]
    names = [k for k in held if k in eligible and eligible[k]["score"] is not None]
    equal(entry["Reliability"], fsum(held[k] for k in names))
    row.update({prefix+"_"+k:v for k,v in dict(eligible_names=" ".join(names), eligible_count=len(names),
        asset_fraction=entry["Reliability"], raw=entry["Observed score"], adjusted=entry["Score"],
        contribution=entry["Contribution"], insider_coverage_pp=100*entry["Effective allocation"],
        composite=model["composite"], total_coverage_pct=100*model["effective_coverage"],
        review=model["review"]).items()})


def compare(fund, prev, new, fixture, match, audit, baseline):
    symbol = fund["etf"]
    old, current = prev["v3.2"]["insiders"], new[STOCK_FLOW]["insiders"]
    held = {v["Ticker"]:v["Portfolio Weight"] for v in fund["holdings"]}
    assert held == fixture["holdings"] and set(held) == set(current) == set(old)
    equal(prev["composite"], baseline["new_composite"])
    equal(prev["effective_coverage"]*100, baseline["new_coverage_pct"])
    assert prev["config_hash"] == baseline["new_config_hash"]
    assert prev["v3.2"]["liquidity"] == new[STOCK_FLOW]["liquidity"]
    for k in V3:
        if k != I:
            assert components(prev)[k] == components(new)[k], (symbol,k)
    for name in held:
        assert old[name] == audit["outcomes"][name]
    raw,mass = insider_observation(held,match)
    mid = composite({I:raw},{I:mass},config=CFG)
    mid["composite"] = prev["composite"] - components(prev)[I]["Contribution"] + components(mid)[I]["Contribution"]
    equal(mid["composite"], fixture["expected_composite"])
    mid["effective_coverage"] = prev["effective_coverage"] + V3[I]*(mass-components(prev)[I]["Reliability"])
    mid["review"] = mid["effective_coverage"] < CFG.review_threshold
    row = dict(ETF=symbol, cutoff=new[STOCK_FLOW]["cutoff"], old_version=prev["version"], final_version=STOCK_FLOW,
               old_hash=prev["config_hash"], final_hash=new["config_hash"], evidence_key=new[STOCK_FLOW]["evidence_key"],
               yahoo_names=len(held), disclosed_fraction=fsum(held.values()), six_components_identical=True)
    row.update({key.lower().replace(" ", "_"):value for key,value in new[STOCK_FLOW]["insider_periods"].items()})
    for name, model, issuers in (("old",prev,old),("matched",mid,match),("final",new,current)):
        metrics(row,name,model,held,issuers)
    row.update(composite_delta=new["composite"]-prev["composite"],
               coverage_delta_pp=100*(new["effective_coverage"]-prev["effective_coverage"]),
               matched_delta=mid["composite"]-prev["composite"],
               eligibility_delta=new["composite"]-mid["composite"],
               added_vs_matched=" ".join(k for k in held if current[k]["score"] is not None and k not in match),
               removed_vs_matched=" ".join(k for k in held if current[k]["score"] is None and k in match),
               final_exclusions=" | ".join(k+" "+current[k]["reason"] for k in held if current[k]["reason"]))
    # Attribute the common v3.2 issuer set first, then changes in issuer eligibility.
    common = [k for k in held if old[k]["score"] is not None and current[k]["score"] is not None]
    row["common_issuer_delta"] = V3[I]*fsum(held[k]*(current[k]["score"]-old[k]["score"]) for k in common)
    row["added_removed_issuer_delta"] = row["composite_delta"]-row["common_issuer_delta"]
    # Diagnostic only. Hold final rows and eligibility fixed, vary just the stock coefficients.
    unweighted = 0.
    for k,v in current.items():
        if v["score"] is None:
            continue
        net = fsum((.7 if t["age"]<90 else .3)*t["signed_shares"]*t["scale"]
                   for t in v["rows"] if "weighted_shares" in t)
        unweighted += held[k]*max(-5.,min(5.,2*10000*net/v["shares"]))
    row["unit_weight_contribution"] = V3[I]*unweighted
    row["weighting_only_delta"] = row["final_contribution"]-row["unit_weight_contribution"]
    row["row_scope_delta_on_final_issuers"] = row["unit_weight_contribution"]-row["old_contribution"]
    row["clipped_low"] = sum(v["score"] == 0 for v in current.values())
    row["clipped_high"] = sum(v["score"] == 10 for v in current.values())
    equal(row["composite_delta"], row["final_contribution"]-row["old_contribution"])
    return row

def audit_tables(audit, all_obs, match):
    issuers, transactions = [], []
    for k,v in sorted(all_obs.items()):
        window = audit["windows"][k]
        before = audit["outcomes"][k]
        eligible = v["score"] is not None
        if k in match and eligible:
            for field in ("recent_shares","prior_shares","score"):
                equal(v[field], match[k][field])
        decisions = {(t["accession"],t["row"]):t for t in v["rows"]}
        previous = {(t["accession"],t["row"]):t["reason"] for t in before["rows"]}
        superseded = {(t["parent"],t["original_row"]) for t in v["amendments"]}
        counts, titles = Counter(), set()
        for f in window["records"]:
            for t in f["non_deriv_trades"]:
                key = (f["accession_number"],t["row"])
                d = decisions.get(key,{})
                if key in superseded:
                    reason = "superseded"
                elif not "2026-06-24" <= t["date"] <= window["through"]:
                    reason = "outside_window"
                else:
                    titles.add(t["sec_title"])
                    reason = d["reason"] if eligible else "quarantine: "+v["reason"]
                counts[reason] += 1
                transactions.append(dict(symbol=k, accession=key[0], row=key[1],
                    filing_date=f["filing_date"], accepted=f["accepted"], source=f["source"]["url"],
                    date=t["date"], title=t["sec_title"], code=t["transaction_code"], direction=t["change"],
                    amount=t["amount"], ownership=t["ownership_type"], nature=t["indirect_nature"],
                    v32_reason=previous.get(key,before["reason"]), decision=reason,
                    validation=d.get("reason"), diagnostics=json.dumps(d.get("diagnostics"),sort_keys=True),
                    coefficient=d.get("coefficient"), scale=d.get("scale"), bucket=d.get("bucket"),
                    applied_weighted_shares=d.get("weighted_shares") if eligible else None))
        issuers.append(dict(symbol=k,cik=window["cik"],documents=len(window["records"]),
            table_i=sum(counts.values()), table_ii_excluded=sum(f["derivatives"] for f in window["records"]),
            weighted=counts["weighted"], zero_weight=counts["zero_weight"], zero_quantity=counts["zero_quantity"],
            superseded=counts["superseded"], outside_window=counts["outside_window"],
            quarantined=sum(n for reason,n in counts.items() if reason.startswith("quarantine")),
            titles=" | ".join(sorted(titles)), v32_score=before["score"], v32_reason=before["reason"] or before["status"],
            matched_score=match.get(k,{}).get("score"), matched=k in match, final_eligible=eligible,
            reason=v["reason"],status=v["status"],shares_date=v.get("shares_date"),shares=v.get("shares"),
            recent_weighted=v.get("recent_shares"), prior_weighted=v.get("prior_shares"),
            recent_bp=v["recent_bp"],prior_bp=v["prior_bp"],score=v["score"],
            clipped="floor" if v["score"]==0 else "ceiling" if v["score"]==10 else None))
    write("ISSUERS_128.csv",issuers)
    write("TABLE_I_DECISIONS.csv",transactions)
    print("Issuer checks",dict(Counter(x["status"] or x["reason"] for x in issuers)))
    print("Clipping",dict(Counter(x["clipped"] for x in issuers if x["final_eligible"])))
    print("Row decisions",dict(Counter(x["decision"] for x in transactions)))


def main():
    if not __debug__:
        raise RuntimeError("Assertions required")
    OUT.mkdir(exist_ok=True)
    match, fixture = matched()
    print("PASS 3833 matched rows, 61 stock buckets and issuer scores, 15 supplied ETF calculations",flush=True)
    audit = load(OLD/"issuer_audit.json.gz")
    with (OLD/"ETF_COMPARISON_V32.csv").open(encoding="utf8") as f:
        historical = {r["ETF"]:r for r in csv.DictReader(f)}
    rows, issuers, parts, examples = [], {}, [], {}
    for fund,rec in rebuild(audit):
        sym = fund["etf"]
        prev = compute_etf_score(**rec,config=ScoreConfig(version="v3.2"))
        new = compute_etf_score(**rec,config=CFG)
        row = compare(fund,prev,new,fixture["funds"][sym],match,audit,historical[sym])
        rows.append(row)
        for k,v in new[STOCK_FLOW]["insiders"].items():
            assert issuers.setdefault(k,v)==v
        for model in (prev,new):
            for part in components(model).values():
                parts.append(dict(ETF=sym, version=model["version"], **part))
        panel = etf_score_section(new,stocks=rec["stocks"])
        table = next(x.data for x in panel.children if getattr(x,"id","")=="etf-score-table")
        export = latest_report_row(rec["activity_df"],rec["flows"],new,rec["holdings_df"],etf=sym)
        for t in table:
            assert t["Score"] == export[STOCK_FLOW+" "+t["Component"]+" Score"]
            assert t["Notes"] == export["Score notes · "+t["Component"]]
        if sym in ("SOXX","EUV"):
            examples[sym] = dict(table=table,report=export)
        print(sym,row["final_eligible_count"],row["final_adjusted"],row["final_composite"],flush=True)
    assert len(issuers)==128 and len(rows)==15 and len(parts)==210
    for prefix in ("old","matched","final"):
        for rank,row in enumerate(sorted(rows,key=lambda x:(-x[prefix+"_composite"],x["ETF"])),1):
            row[prefix+"_rank"]=rank
    for row in rows:
        row["rank_change"]=row["old_rank"]-row["final_rank"]
    audit_tables(audit,issuers,match)
    write("ETF_COMPARISON_V321.csv",rows)
    write("COMPONENTS_V321.csv",parts)
    (OUT/"dashboard_examples.json").write_bytes(encoded(examples))
    (OUT/"stock_policy.json").write_bytes(encoded(policy()))
    (OUT/"decisions.json.gz").write_bytes(gzip.compress(encoded(issuers),mtime=0))
    print("PASS original XML, basis, v3.2 scores, six unchanged components, UI/export parity, 128 symbols, 15 ETFs")


if __name__ == "__main__":
    main()
