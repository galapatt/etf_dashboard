"""Verified-window, amendment-aware Form 4 evidence for experimental v3.1."""
from collections import Counter
from math import fsum

import pandas as pd

from data.candidate import decay_score
from data.market31 import timestamp
from data.measurements import number,date_only

EXCLUDED = set("ADFGMLIJCKUWZXOHEN")


def market31(filings, shares, report, cutoff, config, evidence=None, venues=None, days=180):
    evidence=evidence or {}
    counts=Counter()
    end=date_only(report)
    start=end-pd.Timedelta(days=days-1)
    output=dict(score=None,recent_bp=None,prior_bp=None,acceleration_bp=None,broad_bp=None,
                counts=counts,filing_dates=[],reason="")
    def fail(reason):
        return dict(output,reason=reason)
    if not isinstance(filings,list):
        return fail("missing_filings")
    if not evidence.get("complete") or not evidence.get("index_from") or date_only(evidence["index_from"])>start:
        return fail("window_unverified")
    if not evidence.get("through") or date_only(evidence["through"])!=end:
        return fail("incomplete_window")
    if evidence.get("retrieved"):
        stamp=timestamp(evidence["retrieved"])
        if stamp>cutoff:
            return fail("future_retrieval")
        if date_only(stamp.tz_convert("America/New_York"))<end:
            return fail("incomplete_window")
    shares=number(shares)
    if (shares or 0)<=0:
        return fail("invalid_shares")
    seen={}
    for f in filings:
        if not isinstance(f,dict) or f.get("ERROR") or f.get("stale"):
            return fail("invalid_filing")
        try:
            filed=date_only(f.get("filing_date"))
            if filed>end:
                continue
            accepted=timestamp(f.get("accepted"))
            if accepted>cutoff:
                continue
            if date_only(accepted.tz_convert("America/New_York"))<date_only(f.get("date")) or date_only(f.get("date"))>filed:
                return fail("invalid_chronology")
        except (TypeError,ValueError):
            return fail("acceptance_unknown")
        key=f.get("accession_number")
        if not key:
            return fail("missing_accession")
        if key in seen and seen[key]!=f:
            return fail("conflicting_accession")
        seen[key]=f
    replaced=set()
    for key,f in sorted(seen.items()):
        parent=f.get("amends")
        if f.get("form")=="4/A" or parent:
            if parent not in seen or parent in replaced or timestamp(seen[parent]["accepted"])>=timestamp(f["accepted"]):
                return fail("amendment_unresolved")
            replaced.add(parent)
    entries={}
    unresolved=set()
    broad=[]
    for key in sorted(set(seen)-replaced):
        f=seen[key]
        txs=f.get("non_deriv_trades")
        if not isinstance(txs,list):
            return fail("incomplete_filing")
        output["filing_dates"].append(str(f["filing_date"]))
        rows={}
        for i,t in enumerate(txs,1):
            if not isinstance(t,dict):
                return fail("invalid_row")
            row=t.get("row",i)
            if row in rows and rows[row]!=t:
                return fail("conflicting_row")
            rows[row]=t
            try:
                day=date_only(t.get("date"))
            except (TypeError,ValueError):
                return fail("transaction_date_unknown")
            if day>date_only(f["filing_date"]) or day>date_only(timestamp(f["accepted"]).tz_convert("America/New_York")):
                return fail("invalid_transaction_date")
            if day<start or day>end:
                continue
            code=str(t.get("transaction_code","")).strip().upper()
            if code in EXCLUDED:
                counts["excluded_"+code]+=1
                continue
            if code not in ("P","S"):
                return fail("unknown_code")
            amount=number(t.get("amount"))
            if amount is None or amount<=0 or t.get("change")!=("A" if code=="P" else "D"):
                return fail("invalid_trade")
            # Accession and row locate evidence, not a second economic execution.
            fingerprint=(str(day.date()),code,amount,t.get("price"),t.get("sec_title"),t.get("reporter_id"))
            event=("execution",t["execution_id"]) if t.get("execution_id") else ("economic",fingerprint)
            plan=t.get("planned") if t.get("planned") is not None else f.get("planned")
            venue=(venues or {}).get((key,row))
            private=bool(t.get("private") or t.get("venue")=="private" or venue=="private")
            market=bool(t.get("market_verified") is True or venue=="open market")
            scale=number(t.get("split_factor",1))
            basis=t.get("share_basis",evidence.get("event_basis"))
            signature=(fingerprint,plan,private,market,scale,basis)
            if event in entries:
                if signature!=entries[event]:
                    return fail("conflicting_execution")
                counts["replay"]+=1
                continue
            entries[event]=signature
    net=[[],[]]
    for signature in entries.values():
        (day,code,amount,*_),plan,private,market,scale,basis=signature
        counts[code]+=1
        if not basis or basis!=evidence.get("shares_basis") or not scale or scale<=0:
            unresolved.add("basis_unknown")
            continue
        signed=amount*scale*(1 if code=="P" else -1)
        broad.append(signed)
        if private and market:
            unresolved.add("conflicting_venue")
            continue
        if private:
            counts["private"]+=1
            continue
        if plan is True and not config.include_planned:
            counts["planned"]+=1
            continue
        if plan is not True and plan is not False and not config.include_planned:
            unresolved.add("plan_unknown")
        if not market:
            unresolved.add("venue_unknown")
        net[int((end-date_only(day)).days>=days//2)].append(signed)
    if "basis_unknown" not in unresolved:
        output["broad_bp"]=10000*fsum(broad)/shares
    if unresolved:
        return fail(", ".join(sorted(unresolved)))
    r,p=(10000*fsum(part)/shares for part in net)
    output.update(recent_bp=r,prior_bp=p,acceleration_bp=r-p,score=decay_score(r,p,config),
                  status="market" if any(net) else "excluded_only" if counts else "verified_empty")
    return output
