"""Experimental scoring layer. No cross-sectional or investor inputs."""
from collections import Counter, defaultdict
from dataclasses import replace
from math import fsum
import json

import pandas as pd

from data.flow31 import verified_flow
from data.fundamentals31 import identities
from data.insiders31 import market31
from data.market31 import history31,liquidity31,source_status,timestamp
from data.measurements import calendar, date_only, fee_score, last_session, number, weighted_quarterly_growth
from data.scoring import STOCK_FLOW, composite


def grouped(mapping):
    from data.analytics import canonical_ticker
    lookup=defaultdict(dict)
    for name,item in mapping.items():
        lookup[canonical_ticker(name)][json.dumps(item,sort_keys=True,default=str)]=item
    return {name:next(iter(vals.values())) if len(vals)==1 else None for name,vals in lookup.items()}


def insider_observation(weights, market):
    """Original absolute ETF fractions. The fixed composite applies reliability once."""
    if len(weights) > 10 or any(not key or (number(w) or 0) <= 0 for key,w in weights.items()):
        raise ValueError("invalid_disclosed_weight")
    values = [(w, market[name]["score"]) for name,w in weights.items()
              if name in market and market[name]["score"] is not None]
    mass = fsum(w for w, _ in values)
    if not 0 <= mass <= fsum(weights.values()) <= 1:
        raise ValueError("invalid_disclosed_weight")
    if not values:
        return None, 0.
    if any(not 0 <= score <= 10 for _, score in values):
        raise ValueError("invalid_issuer_score")
    if all(x == values[0][1] for _, x in values):
        return values[0][1], mass
    return min(10., fsum(w*x for w, x in values)/mass), mass


def quarterly_inputs(holdings, tickers, report, cutoff, strict):
    """Keep one eligible fiscal pair per holding for both the report and quality scores."""
    inputs = holdings.attrs.get("quarterly_growth", {})
    result = {ticker: {} for ticker in tickers}
    for ticker in result:
        row = inputs.get(ticker) or {}
        if not row.get("end") or not row.get("prior"):
            continue
        try:
            end, prior = date_only(row["end"]), date_only(row["prior"])
            status = source_status({"observed": str(end.date()), **row}, cutoff)
        except (TypeError, ValueError, OverflowError):
            continue
        if end > report or abs((end - prior).days - 365) > 14:
            continue
        if status == "verified" or (not strict and status == "vintage_unknown"):
            result[ticker] = {**row, "Revenue": number(row.get("Revenue")),
                              "Net Income": number(row.get("Net Income"))}
    return result


def score31(*, config, evidence, report, end, holdings, factors, growth, stocks, shares, days,
            returns, close, rates, expense, reference, liquidity, venues, symbol32=None):
    from data.analytics import _quality_summary,compute_quality_metrics,metric_coverage_result
    revised = symbol32 is not None
    stock = revised and config.version == STOCK_FLOW
    config=replace(config,version=STOCK_FLOW if stock else "v3.2" if revised else "v3.1")
    evidence=evidence or {}
    cutoff=timestamp(evidence.get("cutoff") or (report.tz_localize("America/New_York")+pd.DateOffset(days=1)
                                                -pd.Timedelta(microseconds=1)))
    if cutoff.tz_convert("America/New_York").date()!=report.date():
        raise ValueError("report_cutoff_mismatch")
    sources=evidence.get("sources",{})
    statuses={k:source_status(sources.get(k),cutoff) for k in
              ("holdings","fundamentals","filings","prices","rates","fees","flows","reference","volume","spread")}
    if calendar(config.exchange).session_close(last_session(end,config.exchange))>cutoff:
        statuses["prices"]="close_after_cutoff"
    def valid(key):
        return statuses[key]=="verified" or (statuses[key]=="vintage_unknown" and not evidence.get("require_vintage"))
    if revised:
        from data.insiders32 import WINDOW, market32
        from data.insiders321 import stock_flow
        from data.market32 import activity_source, liquidity32
        days = WINDOW
        # Rank before eligibility. An excluded name cannot promote the eleventh holding.
        if len(holdings) > 10:
            holdings = holdings.sort_values(["Portfolio Weight", "Ticker"], ascending=[False, True]).head(10)
        statuses.pop("reference")
        statuses.pop("spread")
    h,issues=identities(holdings if valid("holdings") else holdings.iloc[:0],report)
    if revised and not h.empty:
        if fsum(h["Portfolio Weight"]) > 1:
            issues.append("invalid_total")
            h = h.iloc[:0]
    mass=float(h["Portfolio Weight"].sum())
    metadata=dict(provisional=bool(issues or h.empty),invalid_total=False,notes=", ".join(issues),
                  known_weight_total=mass,top_ten_weight=float(h["Portfolio Weight"].astype(float).nlargest(10).sum()))
    # Precomputed ratios can only be used when the input adapter attests their periods and units.
    if evidence.get("issuers"):
        from data.fundamentals31 import derive
        records=evidence["issuers"]
        derived={t:derive(raw,{},report) for t,raw in records.items()}
        factors=pd.DataFrame([{"Ticker":t,**values[0]} for t,values in derived.items()])
        growth=lambda name:pd.DataFrame(derived[name][1]) if name in derived else None
        evidence={**evidence,"qualified":True,"accounting":{k:v[2] for k,v in derived.items()},
                  "issuer_sources":{t:{"retrieved":r["retrieved"]} for t,r in records.items()}}
    qualified=evidence.get("qualified",False) and valid("fundamentals")
    if not valid("fundamentals"):
        h[["Trailing PE","Forward PE"]]=None
    trace=[]
    usable=factors if qualified else pd.DataFrame()
    if qualified and "Ticker" in factors and evidence.get("issuer_sources"):
        ok={k for k,m in evidence["issuer_sources"].items() if source_status(m,cutoff) in
            (("verified",) if evidence.get("require_vintage") else ("verified","vintage_unknown"))}
        usable=factors[factors.Ticker.isin(ok)]
        h.loc[~h.Ticker.isin(ok),["Trailing PE","Forward PE"]]=None
        original=growth
        growth=lambda t:original(t) if t in ok else None
    # A qualified D/E uses the same statement for both sides. Quote-level debt and
    # book value per share cannot override that measurement.
    usable=usable.drop(columns=["Book Value","Equity","Shares Outstanding","Total Debt"],errors="ignore")
    usable.attrs.pop("denominators",None)
    quarters = (quarterly_inputs(holdings, h.Ticker, report, cutoff, evidence.get("require_vintage"))
                if valid("fundamentals") else {t: {} for t in h.Ticker})
    metrics=compute_quality_metrics(h,usable,growth if qualified else None,metadata,oriented=True,
                                    multiplier=config.factor_multiplier,fixed=True,trace=trace,
                                    quarterly_growth=quarters if config.quarterly_growth else None)
    q,qr=_quality_summary(metrics)
    quality=dict(constituent_weight=mass,metric_weighted_coverage=qr,observed_score=q,
                 available_metric_weight=sum(r["Base allocation"] for r in metrics if r["Adjusted score"] is not None),
                 adjusted_score=5+qr*(q-5) if qr else None)
    unavailable=[r["Metric"] for r in metrics if r["Adjusted score"] is None]
    if "Revenue Growth" in unavailable and mass:
        unavailable.append("Quarterly revenue growth unavailable" if config.quarterly_growth else
                           "Annual revenue absent across the covered holdings")
    if revised:
        windows = evidence.get("sec32", {}) if evidence.get("cutoff") and valid("filings") else {}
        issuers = evidence.get("basis32", evidence.get("issuers", {}))
        market = {}
        measure = stock_flow if stock else market32
        ciks = Counter((windows.get(name) or {}).get("cik") for name in set(h.Ticker)) if stock else {}
        for name in sorted(set(h.Ticker)):
            window = windows.get(name)
            exposure = h[h.Ticker == name]
            ids = set(exposure["Issuer ID"]) - {""}
            cik = (window or {}).get("cik")
            if (len(exposure) != 1 or any(exposure["Share Class"]) or (stock and cik and ciks[cik] > 1) or
                    any(k.zfill(10) != (window or {}).get("cik") for k in ids)):
                window = {"failures": [{"reason": "ambiguous_security"}]}
            market[name] = measure(name, window, issuers.get(name), cutoff, config,
                                   evidence.get("overrides32", {}).get(name))
    else:
        transactions,amounts=grouped(stocks),grouped(shares)
        issuer_windows=grouped(evidence.get("filing_windows",{}))
        market={name:market31(transactions.get(name) if valid("filings") else None,amounts.get(name),
                              report,cutoff,config,issuer_windows.get(name),venues,days) for name in sorted(set(h.Ticker))}
    ins=metric_coverage_result("Insider Flow",[market[k]["score"] for k in h.Ticker],h,metadata,"Insider Flow",1.)
    covered=[t for t,info in market.items() if info["score"] is not None]
    if revised:
        unique = h.loc[~h.Ticker.duplicated(keep=False)]
        raw, m = insider_observation(dict(zip(unique.Ticker, unique["Portfolio Weight"])), market)
        ins.update({"Observed score": raw, "Portfolio coverage": m,
                    "Adjusted score": 5 + m*(raw-5) if m else None})
    ins.update({"Eligible issuers":", ".join(market),"Covered issuers":", ".join(covered),
                "Zero transactions":", ".join(t for t in covered if market[t].get("status")=="verified_empty"),
                "Filing dates":", ".join(sorted(set(d for t in covered for d in market[t]["filing_dates"]))),
                "Transaction start":str((report-pd.Timedelta(days=days-1)).date()),"Transaction end":str(report.date()),
                "Effective allocation":1. if covered else 0.})
    history=history31(returns if valid("prices") else pd.Series(dtype=float),close if valid("prices") else None,
                      end,config,rates if valid("rates") else None,inception=evidence.get("inception"),
                      status=evidence.get("price_status"))
    daily = evidence.get("daily") if valid("flows") else None
    if config.etfdb_activity:
        src = activity_source(symbol32, daily, "ETFdb", "USD")
        # ETFdb has a retrieval timestamp, but no separate publication timestamp.
        if not src.get("retrieved") or source_status(src, cutoff) not in ("verified", "vintage_unknown"):
            daily = None
    flow=verified_flow(daily,report,config,evidence.get("flow_available"))
    if not revised and liquidity is not None:
        liquidity=liquidity.drop(columns=[col for col,key in [("Dollar Volume","volume"),("Spread","spread")]
                                          if not valid(key) or not valid("prices")],errors="ignore")
    if revised:
        daily32 = evidence.get("daily32", evidence.get("daily"))
        price32 = evidence.get("market32") if evidence.get("cutoff") and valid("volume") else None
        liq = liquidity32(symbol32, price32, daily32 if valid("flows") else None, cutoff, config.exchange,
                          direct=config.etfdb_activity)
    else:
        liq=liquidity31(liquidity,reference if valid("reference") else None,end,config,cutoff)
    hrel=history["reliability"]
    observed={"Holdings Quality":q,"Return Trend":history["trend_score"],"Insider Flow":ins["Observed score"],
              "Expense Ratio":fee_score(expense) if valid("fees") else None,"Net Flows":flow[config.flow_variant],
              "Risk-Adj. Return":history["risk_score"],"Liquidity":liq["score"]}
    rel={"Holdings Quality":qr,"Insider Flow":ins["Portfolio coverage"] or 0.,
         "Liquidity":liq["reliability"],"Return Trend":hrel,"Risk-Adj. Return":hrel}
    reasons=sorted({r for t in market.values() for r in t["reason"].split(", ") if r})
    notes={"Holdings Quality":", ".join(issues+unavailable) or "All metric types represented",
           "Return Trend":", ".join(history["flags"]),"Risk-Adj. Return":", ".join(history["flags"]),
           "Insider Flow":", ".join(reasons),"Liquidity":", ".join(liq["flags"]),
           "Expense Ratio":statuses["fees"],"Net Flows":", ".join(flow["flags"]) or "Daily and total checks passed"}
    if revised:
        notes["Liquidity"] = liq["note"]
        notes["Insider Flow"] = " | ".join(f"{k} {v['status'] or v['reason']}" for k,v in market.items()) or "No Yahoo holdings"
        if stock:
            if config.etfdb_activity:
                origins = sorted({w["flow_source"] for w in flow["evidence"]["windows"].values()})
                notes["Net Flows"] = " · ".join(origins + flow["flags"])
            notes["Insider Flow"] = (f"Weighted reported insider activity over 180 days · {m:.2%} of assets · "
                                     + notes["Insider Flow"])
        ins["Notes"] = notes["Insider Flow"]
    model=composite(observed,rel,config=config,notes=notes)
    limit=min(1.,.46*mass+.26*hrel+.28)
    state=("Unavailable" if model["composite"] is None else "Insufficient evidence at current depth"
           if limit<config.review_threshold else "Review" if model["review"] else "Sufficient coverage")
    model.update(attainable_coverage=limit,evidence_state=state)
    table=pd.DataFrame([*metrics,ins]).astype(object)
    detail=dict(quality=quality,history=history,flow=flow,liquidity=liq,insiders=market,factors=trace,
                metrics=table.where(table.notna(),None),sources=sources,statuses=statuses,cutoff=cutoff.isoformat(),
                missing=notes,issues=issues,qualified=bool(qualified),issuer_sources=evidence.get("issuer_sources",{}),
                accounting=evidence.get("accounting",{}))
    if valid("fundamentals"):
        detail["report_growth"] = weighted_quarterly_growth(h, quarters, report)
    if config.quarterly_growth:
        detail["quarterly_growth"] = quarters
    if revised:
        detail["sec32"] = {k: windows.get(k) for k in market}
        detail["basis32"] = {k: issuers.get(k) for k in market}
        detail["overrides32"] = evidence.get("overrides32", {})
        detail["activity32"] = {"market": price32, "daily": daily32}
        if stock:
            from data.insiders321 import policy
            from data.prospective import encoded, hash_bytes
            detail["stock_policy"] = policy()
            recent_start = report - pd.Timedelta(days=WINDOW // 2 - 1)
            detail["insider_periods"] = {
                "Score observation quarter": str(report.to_period("Q")),
                "Insider prior start": ins["Transaction start"],
                "Insider prior end": str((recent_start - pd.Timedelta(days=1)).date()),
                "Insider recent start": str(recent_start.date()),
                "Insider recent end": ins["Transaction end"],
            }
            inputs = [config.version, model["config_hash"], detail["cutoff"],
                      h[["Ticker", "Portfolio Weight"]], detail["sec32"], detail["basis32"], detail["overrides32"]]
            if config.quarterly_growth:
                inputs.append(quarters)
            detail["evidence_key"] = hash_bytes(encoded(inputs))
    return model,detail,metadata
