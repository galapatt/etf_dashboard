"""Fail-closed, row-level Form 4 eligibility. No chart data or filing flags as substitutes."""
from collections import Counter
from datetime import date
from math import fsum, prod
import re

import pandas as pd

from data.candidate import decay_score
from data.insiders31 import EXCLUDED
from data.market31 import timestamp
from data.measurements import calendar, last_session, number
from data.sec32 import WINDOW, acquisition

POLICY = "primary_form4_row_evidence_2"
SHARE_MAX_AGE = 31  # same current-share tolerance as fundamentals31.derive
NY = "America/New_York"


def civil(value):
    if not isinstance(value, str) or not re.fullmatch(r"\d{4}-\d\d-\d\d", value):
        raise ValueError("invalid_date")
    return date.fromisoformat(value)


def text(node, path):
    return (node.findtext(path) or "").strip()


def parse_filing(record, cik, symbol):
    root = record["root"]
    owners = [text(n, "reportingOwnerId/rptOwnerCik").zfill(10) for n in root.findall("reportingOwner")]
    if not owners or any(not key.isdecimal() or not int(key) for key in owners):
        raise ValueError("owner_unknown")
    if (text(root, "issuer/issuerCik").zfill(10) != cik or text(root, "documentType") != record["form"]
            or text(root, "issuer/issuerTradingSymbol").upper() != symbol):
        raise ValueError("issuer_or_form_mismatch")
    notes = {}
    for n in root.findall("./footnotes/footnote"):
        if not n.get("id") or n.get("id") in notes:
            raise ValueError("conflicting_footnote")
        notes[n.get("id")] = " ".join("".join(n.itertext()).split())
    rows = []
    table = root.findall("./nonDerivativeTable/nonDerivativeTransaction")
    if len(table) != len(root.findall(".//nonDerivativeTransaction")):
        raise ValueError("invalid_table")
    if (not table and not any(root.findall(".//" + name) for name in
                             ("derivativeTransaction", "nonDerivativeHolding", "derivativeHolding"))
            and text(root, "notSubjectToSection16").lower() not in ("1", "true")):
        raise ValueError("empty_ownership_document")
    for i, tx in enumerate(table, 1):
        ids = sorted({n.attrib["id"] for n in tx.findall(".//footnoteId")})
        if any(k not in notes for k in ids):
            raise ValueError("missing_footnote")
        rows.append(dict(row=i, date=text(tx, "transactionDate/value"), sec_title=text(tx, "securityTitle/value"),
                         transaction_code=text(tx, "transactionCoding/transactionCode"),
                         change=text(tx, "transactionAmounts/transactionAcquiredDisposedCode/value"),
                         amount=text(tx, "transactionAmounts/transactionShares/value"),
                         price=text(tx, "transactionAmounts/transactionPricePerShare/value"),
                         ownership_type=text(tx, "ownershipNature/directOrIndirectOwnership/value"),
                         indirect_nature=text(tx, "ownershipNature/natureOfOwnership/value"), footnotes=ids))
    return dict(accession_number=record["accessionNumber"], form=record["form"], owners=sorted(set(owners)),
                accepted=record["acceptanceDateTime"], filing_date=record["filingDate"],
                date=text(root, "periodOfReport"), original_date=text(root, "dateOfOriginalSubmission"),
                notes=notes, remarks=text(root, "remarks"), checkbox=text(root, "aff10b5One"),
                non_deriv_trades=rows, derivatives=len(root.findall(".//derivativeTransaction")),
                source=record["source"])


def collect(symbol, cik, day, store):
    window = acquisition(symbol, cik, day, store)
    documents = window.pop("filings")
    window["records"] = []
    for key, doc in documents.items():
        try:
            window["records"].append(parse_filing(doc, cik, symbol))
        except (ValueError, KeyError, TypeError) as exc:
            window["failures"].append(dict(accession=key, reason=str(exc), source=doc["source"]))
            window["complete"] = False
    return window


def reconcile(window, cutoff, audit):
    """Replace only uniquely mapped correction rows. Retain original keys in the audit trail."""
    records = {}
    for f in window["records"]:
        key = f["accession_number"]
        if not key or records.setdefault(key, f) != f:
            raise ValueError("conflicting_accession")
        accepted = timestamp(f["accepted"])
        known = timestamp(f["source"]["retrieved"])
        filed = civil(f["filing_date"])
        day = accepted.tz_convert(NY).date()
        if not f["source"]["sha256"] or not accepted <= known <= cutoff:
            raise ValueError("acceptance_or_retrieval_unverified")
        if not civil(f["date"]) <= day <= filed <= cutoff.tz_convert(NY).date():
            raise ValueError("invalid_chronology")
        if f["form"] not in ("4", "4/A") or not f["owners"]:
            raise ValueError("invalid_filing")
    start = cutoff.tz_convert(NY).date() - pd.Timedelta(days=WINDOW-1)
    if set(window["required"]) != {k for k, f in records.items() if civil(f["filing_date"]) >= start}:
        raise ValueError("missing_filings")
    active = {}
    for key, f in sorted(records.items(), key=lambda item: timestamp(item[1]["accepted"])):
        local = {}
        for t in f["non_deriv_trades"]:
            i = t["row"]
            if type(i) is not int or i <= 0 or local.setdefault(i, t) != t:
                raise ValueError("conflicting_row")
            if civil(t["date"]) > timestamp(f["accepted"]).tz_convert(NY).date():
                raise ValueError("invalid_transaction_date")
        if f["form"] == "4/A":
            candidates = [k for k, p in records.items() if p["filing_date"] == f["original_date"]
                          and p["owners"] == f["owners"] and p["form"] == "4" and p["date"] == f["date"]
                          and timestamp(p["accepted"]) < timestamp(f["accepted"])]
            if (len(candidates) != 1 or not local or not re.search(r"\b(correct\w*|amend\w*|restat\w*)\b",
                                                                   f["remarks"], re.I)
                    or re.search(r"\b(omitted|additional|inadvertently omitted|add)\b", f["remarks"], re.I)):
                raise ValueError("amendment_unresolved")
            parent, replaced = candidates[0], {}
            fields = ("sec_title", "date", "transaction_code", "change", "ownership_type", "indirect_nature")
            for i, t in local.items():
                matches = [k for k, old in active.items() if k[0] == parent and
                           all(old[field] == t[field] for field in fields)]
                if len(matches) != 1 or matches[0] in replaced:
                    raise ValueError("amendment_unresolved")
                replaced[matches[0]] = i
            for old, i in replaced.items():
                del active[old]
                audit.append(dict(parent=parent, original_row=old[1], amendment=key, new_row=i))
        active.update({(key, i): t for i, t in local.items()})
    return records, active


def basis(issuer, report, cutoff):
    if (issuer.get("quoteType") != "EQUITY" or not issuer.get("prices") or "splits" not in issuer
            or not issuer.get("same_basis", True) or issuer.get("split_history_complete") is not True
            or re.search(r"\b(ADR|ADS|DEPOSITARY|DEPOSITORY RECEIPT)\b", str(issuer.get("longName")), re.I)):
        raise ValueError("basis_unknown")
    stamp = timestamp(issuer["retrieved"])
    end = last_session(report)
    if calendar().session_close(end) > cutoff:
        end = calendar().previous_session(end)
    actions = timestamp(issuer.get("split_retrieved", issuer["retrieved"]))
    if not calendar().session_close(end) <= min(stamp, actions) <= max(stamp, actions) <= cutoff:
        raise ValueError("share_vintage")
    shares = [(civil(d), number(q)) for d, q in issuer.get("shares", [])]
    if not shares:
        raise ValueError("missing_dated_shares")
    day = max(d for d, _ in shares)
    values = {v for d, v in shares if d == day}
    amount = number(issuer.get("sharesOutstanding"))
    if not 0 <= (end.date()-day).days <= SHARE_MAX_AGE or day > stamp.tz_convert(NY).date():
        raise ValueError("stale_or_future_shares")
    if values != {amount} or not amount or amount <= 0:
        raise ValueError("conflicting_shares")
    events = {civil(d): number(x) for d, x in issuer["splits"].items()}
    if any(d > stamp.tz_convert(NY).date() or not x or x <= 0 or x == 1 for d, x in events.items()):
        raise ValueError("invalid_split")
    if day in events:
        raise ValueError("ambiguous_split")
    return day, amount, events


def factor(tx, denominator, splits):
    if tx in splits or denominator in splits:
        raise ValueError("ambiguous_split")
    lo, hi = sorted([tx, denominator])
    scale = prod(v for d, v in splits.items() if lo < d < hi)
    if not number(scale) or scale <= 0:
        raise ValueError("invalid_split")
    return scale if tx < denominator else 1 / scale


def evidence(f, t, override):
    """Use affirmative statements linked to Table I. Silence and an unchecked box prove nothing."""
    plans, venues = set(), set()
    withholding = False
    linked = [f["notes"][ref].lower().replace("–", "-").replace("‑", "-") for ref in t["footnotes"]]
    for note in (sentence for item in linked for sentence in re.split(r"(?<=[.!?])\s+", item)):
        # A reference to a plan in general, or a mixed lot, cannot classify the entire row.
        if re.search(r"\b(includes|portion|some of|may be|might be|part of these)\b", note):
            continue
        plan = r"(?:the terms of |instructions set forth in )?(?:an? |the )?(?:previously established )?(?:rule )?10b5-1 (?:trading )?plan\b"
        if re.search(r"\b(?:not (?:made |executed |effected )?(?:under|pursuant to|subject to)|outside of) " + plan, note):
            plans.add(False)
        if re.search(r"\b(?:sold|purchased|made|executed|effected|conducted|reported|occurred|sale|purchase|transaction)"
                     r"(?: automatically| by a broker| shares of class \w common stock in the open market)?"
                     r" (?:pursuant to|under|in accordance with) " + plan, note):
            if not re.search(r"\bnot (?:sold|executed|made|effected|purchased)\b", note):
                plans.add(True)
        if re.search(r"\b(?:sold|purchased|executed|effected|made) (?:in|on) (?:the|multiple) open market\b", note):
            if not re.search(r"\bnot (?:sold|executed|made|effected|purchased)\b", note):
                venues.add("open market")
        if re.search(r"\b(?:sold|purchased|executed|effected|made) in (?:a )?private(?:ly negotiated)? "
                     r"(?:transaction|sale|purchase)\b", note) and "not " not in note:
            venues.add("private")
        if t["transaction_code"] == "S":
            if re.fullmatch(r"the reported sale was to cover tax withholding obligations"
                            r"(?: upon the vesting of restricted stock units)?\.?", note):
                withholding = True
            elif (re.search(r"\b(?:sold|sale of shares|sell.to.cover)\b[^.]{0,115}\b(?:cover|satisfy|fund)\b"
                            r"[^.]{0,48}\btax (?:withholding|liability|obligation)", note)
                  and not re.search(r"\bnot (?:sold|to cover|to satisfy|to fund)\b", note)):
                withholding = True
    if override:
        if override.get("conflict"):
            raise ValueError("conflicting_override")
        if override.get("venue") is not None:
            venues.add(override["venue"])
        if override.get("planned") is not None:
            plans.add(override["planned"])
    if len(venues) > 1:
        raise ValueError("conflicting_venue")
    if len(plans) > 1:
        raise ValueError("conflicting_plan")
    if False in plans and f["checkbox"].lower() in ("true", "1") and len(f["non_deriv_trades"]) == 1 and not f["derivatives"]:
        raise ValueError("conflicting_plan")
    return next(iter(plans), None), next(iter(venues), None), withholding


def supplements(windows, records, cutoff):
    """Optional evidence may clarify a source row. It cannot certify an index or missing document."""
    cutoff = timestamp(cutoff)
    accepted = {}
    for record in records:
        try:
            key, i = str(record["Accession"]).strip(), number(record["Row"])
            when = str(record["Available"]).strip()
            # Date-only disclosures are usable after that full New York day.
            known = (pd.Timestamp(civil(when), tz=NY) + pd.DateOffset(days=1)
                     if len(when) == 10 else timestamp(when))
            source = record["Source"]
            if not isinstance(source, str) or not source.strip() or i is None or i < 1 or int(i) != i:
                continue
            venue = str(record.get("Venue", "")).strip().lower()
            plan = str(record.get("Planned", "")).strip().lower()
            fields = {}
            if venue in ("open market", "private"):
                fields["venue"] = venue
            if plan in ("true", "false"):
                fields["planned"] = plan == "true"
            if not fields or known > cutoff:
                continue
            for symbol, window in windows.items():
                for doc in window.get("records", []):
                    if (key != doc["accession_number"] or i > len(doc["non_deriv_trades"])
                            or known < timestamp(doc["accepted"])):
                        continue
                    dst = accepted.setdefault(symbol, {}).setdefault((key, int(i)), {"sources": []})
                    if any(k in dst and dst[k] != v for k, v in fields.items()):
                        dst["conflict"] = True
                    dst.update(fields)
                    dst["sources"].append(dict(source=source, available=known.isoformat()))
        except (ValueError, TypeError, KeyError):
            continue
    return accepted


def checked_rows(symbol, window, issuer, cutoff, corrections):
    """Shared SEC window, identity, cutoff and amendment checks."""
    report = cutoff.tz_convert(NY).date()
    if not window:
        raise ValueError("missing_filings")
    if not window.get("complete") or window.get("failures"):
        failures = window.get("failures") or [{}]
        code = failures[0].get("reason", "")
        raise ValueError(code if re.fullmatch("[a-z_]+", code) else "incomplete_sec_window")
    if (window["symbol"] != symbol or symbol not in window["tickers"]
            or (issuer and issuer.get("symbol") != symbol)):
        raise ValueError("issuer_mismatch")
    if (civil(window["through"]) != report or (report-civil(window["index_from"])).days < WINDOW-1
            or not window["index"]):
        raise ValueError("window_unverified")
    for source in window["index"]:
        known = timestamp(source["retrieved"])
        if not source["sha256"] or known > cutoff or known.tz_convert(NY).date() != report:
            raise ValueError("incomplete_window")
    return reconcile(window, cutoff, corrections)


def market32(symbol, window, issuer, cutoff, config, overrides=None):
    counts, problems, decisions, corrections = Counter(), set(), [], []
    result = dict(score=None, recent_bp=None, prior_bp=None, acceleration_bp=None, broad_bp=None,
                  counts=counts, filing_dates=[], reason="", status=None, rows=decisions, amendments=corrections)
    try:
        cutoff = timestamp(cutoff)
        report = cutoff.tz_convert(NY).date()
        records, active = checked_rows(symbol, window, issuer, cutoff, corrections)
        result["filing_dates"] = sorted({f["filing_date"] for f in records.values()})
        counts["derivatives"] = sum(f["derivatives"] for f in records.values())
        if len(window["tickers"]) != 1:
            problems.add("multiple_securities")
        denominator = None
        try:
            denominator, shares, events = basis(issuer or {}, report, cutoff)
            result.update(shares=shares, shares_date=denominator.isoformat())
        except (TypeError, ValueError, KeyError, AttributeError) as exc:
            problems.add(str(exc) if re.fullmatch("[a-z_]+", str(exc)) else "basis_unknown")
        net = [[], []]
        for (key, i), t in active.items():
            day = civil(t["date"])
            age = (report - day).days
            if not 0 <= age < WINDOW:
                continue
            code = t["transaction_code"]
            decision = dict(accession=key, row=i, code=code, date=t["date"])
            decisions.append(decision)
            if code in EXCLUDED and len(code) == 1:
                counts["excluded_" + code] += 1
                decision["reason"] = "excluded_" + code
                continue
            errors = set()
            try:
                if code not in ("P", "S"):
                    raise ValueError("unknown_code")
                counts[code] += 1
                override = (overrides or {}).get((key, i))
                if override and (not override.get("sources") or any(
                        not proof.get("source") or timestamp(proof["available"]) > cutoff
                        for proof in override["sources"])):
                    raise ValueError("unverified_override")
                planned, venue, withholding = evidence(records[key], t, override)
                decision.update(planned=planned, venue=venue)
                if t["change"] != ("A" if code == "P" else "D"):
                    raise ValueError("invalid_trade")
                if planned is True or venue == "private" or withholding:
                    reason = "tax_withholding" if withholding else "planned" if planned is True else "private"
                    counts[reason] += 1
                    decision["reason"] = reason
                    continue
                if planned is not False:
                    errors.add("plan_unknown")
                if venue != "open market":
                    errors.add("venue_unknown")
                qty, price = number(t["amount"]), number(t["price"])
                if (not qty or qty <= 0 or not price or price <= 0 or t["ownership_type"] not in ("D", "I")):
                    errors.add("invalid_trade")
                if not re.fullmatch(r"(?:common(?: shares?| stock)?|ordinary shares?)(?:,? (?:par value |using )?\$[\d.,]+(?: par value(?: per share)?)?)?",
                                    t["sec_title"].strip(), re.I):
                    errors.add("security_unverified")
                if denominator is not None:
                    scale = factor(day, denominator, events)
                    decision["scale"] = scale
                else:
                    errors.add("basis_unknown")
                if not errors and "multiple_securities" not in problems:
                    signed = number(qty * scale * (1 if code == "P" else -1))
                    if signed is None:
                        raise ValueError("invalid_trade")
                    net[int(age >= WINDOW//2)].append(signed)
                    counts["verified_" + code] += 1
                    decision["signed_shares"] = signed
                elif "multiple_securities" in problems:
                    errors.add("multiple_securities")
            except ValueError as exc:
                errors.add(str(exc))
            decision["reason"] = ", ".join(sorted(errors)) or "verified"
            problems.update(errors)
        if not problems:
            r, p = (10000 * fsum(values) / shares for values in net)
            if number(r) is None or number(p) is None:
                raise ValueError("invalid_trade")
            result.update(recent_bp=r, prior_bp=p, acceleration_bp=r-p, score=decay_score(r, p, config),
                          status="market" if any(net) else "excluded_only" if decisions or counts["derivatives"]
                          else "verified_empty")
    except (KeyError, TypeError, ValueError, AttributeError, OverflowError) as exc:
        problems.add(str(exc) if isinstance(exc, ValueError) and re.fullmatch("[a-z_]+", str(exc))
                     else "invalid_evidence")
    result["reason"] = ", ".join(sorted(problems))
    return result
