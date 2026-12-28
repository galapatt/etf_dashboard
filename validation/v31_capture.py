"""Collect a separate, timestamped research cohort. Never update legacy inputs."""
import csv
import gzip
import hashlib
from io import StringIO
import json
from pathlib import Path
import re
from concurrent.futures import ThreadPoolExecutor

from bs4 import BeautifulSoup
import pandas as pd
import requests
import yfinance as yf

from data.public31 import issuer
from data.insider_data import safe_get_json
from data.analytics import get_indirect_weight
from data.measurements import calendar, last_session, number
from validation.capture import DAY, ROOT, fund, frame, universe
from validation.supplement import treasury, get_fund_holding_count

# Only the study uses this registry. The scorer takes arbitrary ETF evidence.
PROVIDERS = {"SOXX":"239705","ICLN":"239738","IDNA":"308878"}
BASE = ROOT / ("capture31-"+DAY)
LAST = last_session(DAY)
DIR = "https://www.nasdaqtrader.com/dynamic/SymDir/"


def stamp():
    return pd.Timestamp.now(tz="UTC").isoformat()


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def get(url):
    response = requests.get(url,timeout=22)
    response.raise_for_status()
    return response.content


def save(tag, payload):
    with gzip.open(BASE/(tag+".json.gz"), "xt",encoding="utf8") as f:
        json.dump(payload,f,allow_nan=False,default=lambda x:x.item())


def direct(symbol):
    url = f"https://www.ishares.com/us/products/{PROVIDERS[symbol]}/{symbol}"
    page = BeautifulSoup(get(url),"html.parser")
    href = next(a["href"] for a in page.select('a[href$="latest-holdings.csv"]'))
    source = requests.compat.urljoin(url,href)
    raw = get(source)
    text = raw.decode("utf-8-sig")
    date = pd.Timestamp(next(x[1] for x in csv.reader(StringIO(text)) if x and "Holdings as of" in x[0]))
    rows = []
    for row in csv.DictReader(StringIO(text[text.index("Ticker,Name,"):])):
        if row.get("Asset Class") != "Equity":
            continue
        name = row["Ticker"].strip()
        weight = number(row["Weight (%)"])
        if not name or not weight or weight <= 0:
            continue
        # Retain foreign exposure without guessing local ticker to ADR mappings.
        venue = row["Exchange"]
        if row["Market Currency"]!="USD" or not re.fullmatch(r"[A-Z]+",name):
            name = name+"@"+venue
        rows.append({"Ticker":name,"Portfolio Weight":weight/100,"Security ID":name+"|"+venue})
    if not rows or sum(r["Portfolio Weight"] for r in rows)>1.000000001 or date>LAST:
        raise ValueError("unusable_disclosure")
    return dict(rows=rows,observed=str(date.date()),retrieved=stamp(),url=source,sha256=digest(raw))


def capture_fund(symbol):
    item = fund(symbol)
    item["retrieved"] = stamp()
    item["count"] = get_fund_holding_count(symbol)
    if symbol in PROVIDERS:
        try:
            item["provider"] = direct(symbol)
        except Exception as e:
            item["errors"].append("direct "+str(e)[:95])
    try:
        t = yf.Ticker(symbol)
        item["venue"] = t.info.get("exchange")
        actions = t.history(period="6mo",auto_adjust=False,actions=True)
        item["actions"] = {str(d.date()):{k:float(v) for k,v in r.items() if v}
            for d,r in actions[[c for c in ("Dividends","Stock Splits","Capital Gains") if c in actions]].iterrows()
            if r.any() and d.date()<=LAST.date()}
    except Exception:
        item["errors"].append("actions")
    item["complete_at"]=stamp()
    return item


def reference():
    members,manifest = {},[]
    for file in ["nasdaqlisted","otherlisted"]:
        raw=get(DIR+file+".txt")
        lines=raw.decode().splitlines()
        manifest.append(dict(url=DIR+file+".txt",stamp=lines[-1],retrieved=stamp(),sha256=digest(raw)))
        for row in csv.DictReader(lines[:-1],delimiter="|"):
            name = row.get("Symbol",row.get("ACT Symbol",""))
            if row.get("Test Issue")=="N" and row.get("ETF")=="Y" and re.fullmatch("[A-Z]+",name):
                members[name]=row.get("Exchange","Q")
    names=sorted(members,key=lambda x:digest(("ETF-reference-v31/"+x).encode()))[:160]
    days=calendar().sessions_window(LAST,-40)
    def volume(name):
        item={"ETF":name,"Venue":members[name],"As Of":str(LAST.date()),"Available":DAY}
        try:
            prices=yf.Ticker(name).history(period="3mo",auto_adjust=False)
            prices.index=prices.index.tz_localize(None)
            values=(prices.Close*prices.Volume).reindex(days)
            item["volumes"]=[number(x) for x in values]
            for key,x in [("Median Dollar Volume",values.tail(20)),("Prior median",values.head(20))]:
                if x.ge(0).all():
                    item[key]=float(x.median())
        except Exception as e:
            item["error"]=type(e).__name__
        item["retrieved"]=stamp()
        return item
    with ThreadPoolExecutor(2) as pool:
        values=list(pool.map(volume,names))
    save("reference",dict(manifest=manifest,eligible=members,days=[str(d.date()) for d in days],rows=values))
    print("Reference",len(members),sum("Median Dollar Volume" in row for row in values),flush=True)


def sec(symbol,cik):
    result={}
    try:
        url=f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"
        facts=safe_get_json(url)["facts"]
        result.update(source=url,annual={},retrieved=stamp())
        for item in ("RevenueFromContractWithCustomerExcludingAssessedTax","Revenues","SalesRevenueNet","NetIncomeLoss"):
            rows=facts.get("us-gaap",{}).get(item,{}).get("units",{}).get("USD",[])
            result["annual"][item]=[{k:r.get(k) for k in ("start","end","val","filed","form")} for r in rows
                          if r.get("start") and r["end"]>=str(LAST.year-6) and r["filed"]<=DAY
                          and r["form"] in ("10-K","10-K/A","20-F","20-F/A")
                          and 335<=(pd.Timestamp(r["end"])-pd.Timestamp(r["start"])).days<=395]
    except Exception as e:
        result["statement_error"]=type(e).__name__
    try:
        index=safe_get_json(f"https://data.sec.gov/submissions/CIK{cik}.json")["filings"]
        start=str((pd.Timestamp(DAY)-pd.Timedelta(days=179)).date())
        recent=pd.DataFrame(index["recent"])
        for old in index["files"]:
            if old["filingTo"]>=start:
                recent=pd.concat([recent,pd.DataFrame(safe_get_json("https://data.sec.gov/submissions/"+old["name"]))])
        active=recent.loc[recent.form.isin(["4","4/A"]) & recent.filingDate.between(start,DAY)]
        cache_path=Path("forms/a4_forms")/(symbol+".json")
        cache=json.loads(cache_path.read_text(encoding="utf8")) if cache_path.exists() else []
        lookup={f.get("accession_number"):f for f in cache if not f.get("ERROR")}
        events=[]
        for _,row in active.iterrows():
            f=lookup.get(row.accessionNumber,{})
            record={"accession_number":digest(row.accessionNumber.encode())[:24],"form":row.form,
                    "date":row.reportDate,"filing_date":row.filingDate,"accepted":row.acceptanceDateTime,
                    "planned":f.get("planned"),"non_deriv_trades":None}
            if isinstance(f.get("non_deriv_trades"),list):
                tx=[]
                for i,t in enumerate(f["non_deriv_trades"],1):
                    w=get_indirect_weight(t.get("indirect_nature") or "")
                    tx.append({**{k:t.get(k) for k in ("date","transaction_code","change","amount","ownership_type",
                               "planned","market_verified","private","venue","execution_id")},
                               "row":i,"indirect_nature":{0.:"plan",.4:"spouse",.75:"trust",.25:"other"}[w]})
                record["non_deriv_trades"]=tx
            events.append(record)
        result.update(filings=events,filing_retrieved=stamp(),index_from=start,
                      complete=all(f["non_deriv_trades"] is not None for f in events))
    except Exception as e:
        result["index_error"]=type(e).__name__
    return result


def capture():
    BASE.mkdir(exist_ok=False)
    with ThreadPoolExecutor(3) as pool:
        funds=list(pool.map(capture_fund,universe()))
    save("funds",funds)
    print([(f["etf"],len(f.get("provider",{}).get("rows",[])),f["errors"]) for f in funds],flush=True)
    save("rates",dict(values=treasury(),retrieved=stamp()))
    names=sorted({h["Ticker"] for f in funds for h in f["holdings"]+f.get("provider",{}).get("rows",[]) if "@" not in h["Ticker"]})
    directory=json.loads(Path("assets/company_tickers.json").read_text())
    def disclosures():
        for i,name in enumerate(names):
            if name in directory:
                save(f"sec-{i}",sec(name,directory[name]))
                if i%20==0:
                    print("SEC",i,flush=True)
    save("names",names)
    with ThreadPoolExecutor(2) as tasks:
        ref=tasks.submit(reference)
        facts=tasks.submit(disclosures)
        with ThreadPoolExecutor(3) as pool:
            for i,(ticker,row) in enumerate(pool.map(lambda n:issuer(n,LAST),names)):
                save(f"issuer-{i}",row)
                if i%20==0:
                    print("Issuer",i,len(names),flush=True)
        ref.result()
        facts.result()
    save("cutoff",{"cutoff":stamp(),"captured":stamp()})


if __name__=="__main__":
    capture()
