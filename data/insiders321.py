"""Weighted reported Table I activity. Eligibility is independent of the stock chart cache."""
from collections import Counter
from datetime import datetime, timedelta
import re
from xml.etree import ElementTree as ET

from data.analytics import flow_buckets, stock_weight_policy, weighted_transaction
from data.candidate import decay_score
from data.insiders32 import NY, SHARE_MAX_AGE, WINDOW, basis, checked_rows, civil, evidence, factor
from data.market31 import timestamp
from data.measurements import last_session, number
from data.sec32 import document_root, index_rows, primary_url


def policy():
    return dict(stock=stock_weight_policy(), eligibility="single_listing_plain_shares_1",
                rows="reconciled_table_i_1", planned="include", venue="diagnostic",
                tax="weight_reported_code", basis="single_split_conversion")


# Explicit par-value text describes nominal value, never a share conversion factor.
_PAR = r"\$(?:\d+(?:\.\d+)?|\.\d+)(?:-\d+/\d+)?"
_TITLE = re.compile(
    rf"(?:(?P<first>{_PAR}) par value )?"
    rf"(?P<kind>common(?: shares?| stock)?|comm stock|ordinary shares?)"
    rf"(?:\s*(?:,|-)?\s*(?:par value )?(?P<last>{_PAR})(?: (?:par )?value)?(?: per share)?)?"
)


def security(title):
    m = _TITLE.fullmatch(" ".join(title.lower().split()))
    if not m or (m["first"] and m["last"]):
        raise ValueError("security_unverified")
    return ("ordinary" if m["kind"].startswith("ordinary") else "common", m["first"] or m["last"])


def attach_share_notices(window, issuer, store):
    """Read only outstanding units from the newest SEC 144 filing day, never proposed sales."""
    if (not window.get("complete") or window.get("failures") or len(window["tickers"]) != 1
            or not issuer or not store.submissions or issuer.get("symbol") != window["symbol"]):
        return
    try:
        end = last_session().date()
        start = end - timedelta(days=SHARE_MAX_AGE)
        shares = issuer.get("shares") or []
        if shares and max(civil(d) for d, _ in shares) >= start:
            return
        if (number(issuer.get("sharesOutstanding")) or 0) <= 0:
            return
        index = store.submissions["filings"]
        if any(civil(p["filingTo"]) >= start for p in index["files"]):
            return  # The recent page alone would not prove all same-day observations.
        rows = [r for r in index_rows(index["recent"]) if r["form"] in ("144", "144/A")
                and start <= civil(r["filingDate"]) <= end]
        if not rows or any(r["form"] == "144/A" for r in rows):
            return
        latest = max(r["filingDate"] for r in rows)
        notices = []
        for row in rows:
            if row["filingDate"] != latest:
                continue
            url = primary_url(window["cik"], row)
            root, source = store.read(url, document_root, immutable=True)
            if (root.tag != "edgarSubmission" or root.findtext("headerData/submissionType") != "144"
                    or root.findtext("formData/issuerInfo/issuerCik") != window["cik"]):
                raise ValueError("share_notice_identity")
            item, = root.findall("formData/securitiesInformation")
            signed = datetime.strptime(root.findtext("formData/noticeSignature/noticeDate"), "%m/%d/%Y")
            notices.append(dict(accession=row["accessionNumber"], filed=latest, signed=signed.date().isoformat(),
                                accepted=row["acceptanceDateTime"], source=source,
                                title=item.findtext("securitiesClassTitle"),
                                units=int(item.findtext("noOfUnitsOutstanding"))))
        window["share_notices"] = notices
    except (OSError, ValueError, TypeError, KeyError, AttributeError, ET.ParseError):
        window["share_notice_error"] = "share_notice_unverified"


def verified_basis(window, issuer, report, cutoff, config):
    try:
        return basis(issuer, report, cutoff), None
    except ValueError as exc:
        if config.legacy_activity or str(exc) not in ("missing_dated_shares", "stale_or_future_shares"):
            raise
        if window.get("share_notice_error"):
            raise ValueError("share_notice_unverified") from exc
        if not window.get("share_notices"):
            raise
    # Never replace a current, conflicting or future Yahoo observation.
    notices = window["share_notices"]
    date = civil(notices[0]["filed"])
    history = issuer.get("shares") or []
    if history:
        latest = max(civil(d) for d, _ in history)
        if latest >= date or {number(q) for d,q in history if civil(d) == latest} != {number(issuer["sharesOutstanding"])}:
            raise ValueError("conflicting_shares")
    kinds, observations = set(), []
    for n in notices:
        src = n["source"]
        accepted = timestamp(n["accepted"])
        if (civil(n["signed"]) != date or civil(n["filed"]) != date or accepted.tz_convert(NY).date() != date
                or not accepted <= timestamp(src["retrieved"]) <= cutoff or not src["sha256"]
                or not src["url"] or src.get("stale")):
            raise ValueError("share_notice_unverified")
        kinds.add(security(n["title"])[0])
        observations.append((n["signed"], n["units"]))
    if len(kinds) != 1:
        raise ValueError("ambiguous_units")
    return basis(dict(issuer, shares=observations), report, cutoff), kinds.pop()


def score_rows(rows, report, shares, config):
    """Production calculation after reconciliation and unit checks. Never accepts preweighted inputs."""
    if (number(shares) or 0) <= 0:
        raise ValueError("invalid_shares")
    seen, values, decisions, counts = set(), [], [], Counter()
    for row in rows:
        day = civil(row["date"])
        age = (report - day).days
        if not 0 <= age < WINDOW:
            continue
        key = row["accession"], row["row"]
        if not isinstance(key[0], str) or not key[0].strip() or type(key[1]) is not int or key[1] < 1 or key in seen:
            raise ValueError("invalid_or_duplicate_row")
        seen.add(key)
        audit = dict(accession=key[0], row=key[1], date=row["date"], code=row.get("transaction_code"),
                     change=row.get("change"), ownership_type=row.get("ownership_type"),
                     indirect_nature=row.get("indirect_nature"), amount=row.get("amount"),
                     sec_title=row.get("sec_title"), scale=row.get("scale"), age=age,
                     diagnostics=row.get("diagnostics", {}))
        decisions.append(audit)
        try:
            if "weighted_shares" in row:
                raise ValueError("expected_raw_shares")
            qty, scale = number(row.get("amount")), number(row.get("scale"))
            if qty is None or qty < 0:
                raise ValueError("invalid_quantity")
            if not re.fullmatch("[A-Z]", row.get("transaction_code") or ""):
                raise ValueError("invalid_code")
            if row.get("change") not in ("A", "D"):
                raise ValueError("invalid_direction")
            if row.get("ownership_type") not in ("D", "I"):
                raise ValueError("invalid_ownership")
            if not qty:
                audit["reason"] = "zero_quantity"
                counts["zero_quantity"] += 1
                continue
            if row.get("unit_error"):
                raise ValueError(row["unit_error"])
            if scale is None or scale <= 0:
                raise ValueError("invalid_scale")
            signed, coefficient, value = weighted_transaction(row, scale)
            audit.update(signed_shares=signed, coefficient=coefficient, weighted_shares=value,
                         bucket="recent" if age < WINDOW // 2 else "prior",
                         reason="weighted" if coefficient else "zero_weight")
            counts[row["transaction_code"]] += 1
            counts[audit["reason"]] += 1
            values.append((day, value))
        except ValueError as exc:
            audit["reason"] = str(exc)
    errors = sorted({d["reason"] for d in decisions
                     if d["reason"] not in ("weighted", "zero_weight", "zero_quantity")})
    result = dict(rows=decisions, counts=counts, reason=", ".join(errors), score=None,
                  recent_bp=None, prior_bp=None, status=None)
    if errors:
        return result
    recent, prior, n = flow_buckets(values, report, WINDOW)
    r, p = 10000 * recent / float(shares), 10000 * prior / float(shares)
    if number(r) is None or number(p) is None:
        raise ValueError("invalid_basis_points")
    score = decay_score(r, p, config)
    status = ("zero_quantity_only" if counts["zero_quantity"] and not n else
              "verified_empty" if not n else "zero_weight" if not counts["weighted"] else
              "offsetting" if r == p == 0 else "weighted_activity")
    result.update(score=score, status=status, recent_bp=r, prior_bp=p, recent_shares=recent,
                  prior_shares=prior, acceleration_bp=r-p)
    return result


def diagnostics(doc, trade, override, cutoff):
    """Row-linked statements provide context only. Do not infer plan status from the box."""
    notes = dict(filing_checkbox=doc["checkbox"])
    try:
        if override and (not override.get("sources") or any(
                not x.get("source") or timestamp(x["available"]) > cutoff for x in override["sources"])):
            override = None
            notes["warning"] = "unverified_override"
        planned, venue, tax = evidence(doc, trade, override)
        notes.update(planned=planned, venue=venue, withholding=tax or trade["transaction_code"] == "F")
    except (ValueError, TypeError, KeyError, AttributeError) as exc:
        notes["warning"] = str(exc)
    return notes


def stock_flow(symbol, window, issuer, cutoff, config, overrides=None):
    result = dict(score=None, status=None, reason="", counts=Counter(), filing_dates=[], rows=[],
                  amendments=[], recent_bp=None, prior_bp=None, acceleration_bp=None, broad_bp=None)
    try:
        cutoff = timestamp(cutoff)
        report = cutoff.tz_convert(NY).date()
        records, active = checked_rows(symbol, window, issuer, cutoff, result["amendments"])
        result["filing_dates"] = sorted({f["filing_date"] for f in records.values()})
        if (window.get("stale") or (issuer or {}).get("stale") or any(i.get("stale") for i in window["index"])
                or any(f.get("stale") or f["source"].get("stale") for f in records.values())):
            raise ValueError("stale_evidence")
        if not re.fullmatch(r"[0-9]{10}", window.get("cik") or ""):
            raise ValueError("missing_cik")
        if len(window["tickers"]) != 1:
            raise ValueError("multiple_securities")
        (denominator, shares, events), notice_kind = verified_basis(window, issuer or {}, report, cutoff, config)
        result.update(shares=shares, shares_date=denominator.isoformat())
        if notice_kind:
            result["share_notices"] = window["share_notices"]
        rows, kinds, par_values = [], set(), set()
        for (key, i), t in active.items():
            day = civil(t["date"])
            if not 0 <= (report - day).days < WINDOW:
                continue
            row = dict(t, accession=key, diagnostics=diagnostics(
                records[key], t, (overrides or {}).get((key, i)), cutoff))
            rows.append(row)
            if number(t.get("amount")) == 0:
                continue
            try:
                kind, par = security(t.get("sec_title") or "")
                kinds.add(kind)
                if par:
                    par_values.add(par)
                row["scale"] = factor(day, denominator, events)
            except ValueError as exc:
                row["unit_error"] = str(exc)
        if notice_kind and kinds != {notice_kind}:
            raise ValueError("share_notice_class_unverified")
        if len(kinds) > 1 or len(par_values) > 1:
            raise ValueError("ambiguous_units")
        result.update(score_rows(rows, report, shares, config))
        result["counts"]["derivatives"] = sum(f["derivatives"] for f in records.values())
        if result["score"] is not None and result["status"] == "verified_empty" and result["counts"]["derivatives"]:
            result["status"] = "derivatives_only"
    except (ValueError, KeyError, TypeError, AttributeError, OverflowError) as exc:
        result["reason"] = str(exc) if isinstance(exc, ValueError) and re.fullmatch("[a-z_]+", str(exc)) else "invalid_evidence"
        result["score"] = None
    return result
