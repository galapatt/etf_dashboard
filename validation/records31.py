"""Three disjoint populations. No downloads in this replay."""
import gzip
import json
from pathlib import Path

import pandas as pd

from data.fundamentals31 import derive
from data.measurements import dated
from validation.records import ROOT, examples, real_inputs, stress, unpack

DAY="2026-12-19"
CAPTURE=ROOT/("capture31-"+DAY)


def load(path):
    with gzip.open(path,"rt",encoding="utf-8") as f:
        return json.load(f)


def new_data(*, yahoo_only=False):
    def read(key):
        return load(CAPTURE/(key+".json.gz"))
    names=read("names")
    capture=read("cutoff")
    market=read("funds")
    ref=read("reference")
    rates=read("rates")
    info,windows,filings,provenance,metadata={},{},{},{},{}
    for index,ticker in enumerate(names):
        raw=read(f"issuer-{index}")
        sec=read(f"sec-{index}") if (CAPTURE/f"sec-{index}.json.gz").exists() else {}
        factors,growth,notes=derive(raw,sec,DAY)
        info[ticker]=dict(factors=factors,**{"Trailing PE":raw.get("trailingPE"),"Forward PE":raw.get("forwardPE"),
                 "shares":raw.get("sharesOutstanding"),"Book Value":raw.get("bookValue"),"debt":raw.get("totalDebt")},
                 growth=pd.DataFrame(growth).to_dict("split"))
        metadata[ticker]={"retrieved":max(raw["retrieved"],sec.get("retrieved",""))}
        provenance[ticker]=dict(**notes,operating_revenue=any("Operating Revenue" in x["items"] for x in raw.get("income",[])),
                               total_revenue=any("Total Revenue" in x["items"] for x in raw.get("income",[])),
                               sector=raw.get("sector"),errors=raw["errors"])
        filings[ticker]=sec.get("filings") if sec.get("complete") else None
        windows[ticker]=dict(complete=sec.get("complete",False),through=DAY,index_from=sec.get("index_from"),
                             retrieved=sec.get("filing_retrieved"))
        if "splits" in raw and not raw["splits"] and raw.get("quoteType")=="EQUITY":
            windows[ticker].update(shares_basis=ticker,event_basis=ticker)
    counts={}
    for f in market:
        provider=f.get("provider")
        if yahoo_only:
            f.pop("provider", None)
            f["holdings"] = sorted(f["holdings"], key=lambda h: (-h["Portfolio Weight"], h["Ticker"]))[:10]
        elif provider:
            f["top_feed"]=f["holdings"]
            f["holdings"]=sorted(provider["rows"],key=lambda r:-r["Portfolio Weight"])
        counts[f["etf"]]=f.get("count")
    raw={"issuers":info,"funds":market}
    extra={"counts":counts,"rates":rates["values"],"filings":filings,"reference":ref["rows"]}
    meta=dict(capture=capture,rate_stamp=rates["retrieved"],windows=windows,accounting=provenance,
              issuer_sources=metadata,reference=ref)
    return raw,extra,meta


def frozen():
    raw=load(ROOT/f"inputs-{DAY}.json.gz")
    extra=json.loads((ROOT/f"supplement-{DAY}.json").read_text(encoding="utf8"))
    return raw,extra,{}


def daily(f):
    data=dated(unpack(f["daily"]))
    data.attrs["published_flows"]={int(k):v for k,v in f.get("published",{}).items()}
    data.attrs["published_through"]=data.index.max()
    return data


def population(run,bundle):
    raw,extra,meta=bundle
    for f,(record,descr) in zip(raw["funds"],real_inputs(DAY,raw,extra)):
        evidence={"daily":daily(f),"inception":f.get("inception"),"qualified":run=="B"}
        if run=="B":
            names=[h["Ticker"] for h in f["holdings"]]
            close=record["adjusted_close"].index.max()
            provider=f.get("provider",{})
            stamps={k:{"retrieved":f["retrieved"]} for k in ["holdings","fees","prices","volume","flows"]}
            stamps["holdings"]=dict(observed=provider.get("observed"),retrieved=provider.get("retrieved",f["retrieved"]))
            stamps["flows"]["observed"]=str(evidence["daily"].index.max().date())
            for k in ("prices","volume"):
                stamps[k]["observed"]=str(close.date())
            stamps["reference"]={"observed":str(close.date()),"retrieved":max(x["retrieved"] for x in extra["reference"])}
            stamps["rates"]={"retrieved":meta["rate_stamp"]}
            proof={k:{t:meta[k][t] for t in names if t in meta[k]} for k in ("accounting","issuer_sources","windows")}
            stamps["fundamentals"]={"retrieved":max((x["retrieved"] for x in proof["issuer_sources"].values()),default=None)}
            stamps["filings"]={"retrieved":max((x["retrieved"] for x in proof["windows"].values() if x["retrieved"]),default=None)}
            evidence.update(cutoff=meta["capture"]["cutoff"],sources=stamps,filing_windows=proof.pop("windows"),**proof)
            descr["Venue"]=f.get("venue")
        else:
            snapshot=json.loads((ROOT/"snapshots"/DAY/(f["etf"]+"-3Y.json")).read_text())
            evidence["cutoff"]=snapshot["captured_at"]
        record["evidence31"]=evidence
        yield record,descr
    if run=="A":
        for record,descr in examples():
            record["evidence31"]={"qualified":True}
            yield record,descr
        yield from stress()
