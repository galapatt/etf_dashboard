"""Point-in-time inputs and identity rules for the experimental ETF model only."""
from collections import defaultdict
from math import fsum

import pandas as pd

from data.measurements import date_only, last_session, number

REVENUE = ("RevenueFromContractWithCustomerExcludingAssessedTax", "Revenues", "SalesRevenueNet")


def identities(frame, as_of):
    """Use stable security identity before any alias lookup. Never pick a conflicting first row."""
    from data.analytics import canonical_ticker, parse_percent_value
    rows, issues, aliases = defaultdict(set),set(),defaultdict(set)
    for item in frame.to_dict("records"):
        def text(key):
            value=item.get(key)
            return "" if pd.isna(value) else str(value).strip().upper()
        raw=text("Ticker")
        name=canonical_ticker(raw)
        if not name:
            issues.add("missing_ticker")
            continue
        if text("As Of") and date_only(text("As Of"))>date_only(as_of):
            continue
        sid,issuer,cls = text("Security ID"),text("Issuer ID"),text("Share Class")
        key=sid or ((issuer or name)+"|"+cls if cls else name)
        weight=number(item.get("Portfolio Weight"))
        if "Portfolio Weight" not in item:
            pct=number(parse_percent_value(item.get("Weight")))
            weight=pct/100 if pct is not None else None
        if not sid and not cls:
            aliases[key].add(raw)
        rows[key].add((name,issuer,cls,weight,number(item.get("Trailing PE")),number(item.get("Forward PE"))))
    output=[]
    for key in sorted(rows):
        if len(rows[key])!=1 or len(aliases[key])>1:
            issues.add("conflicting_exposure "+key)
            continue
        name,issuer,cls,weight,trailing,forward = next(iter(rows[key]))
        if weight is None or not 0<=weight<=1:
            issues.add("invalid_weight "+key)
            continue
        if weight:
            output.append({"Ticker":name,"Security ID":key,"Portfolio Weight":weight,
                           "Trailing PE":trailing,"Forward PE":forward,"Share Class":cls,"Issuer ID":issuer})
    if fsum(r["Portfolio Weight"] for r in output)>1+1e-9:
        issues.add("invalid_total")
        output=[]
    columns=["Ticker","Security ID","Portfolio Weight","Trailing PE","Forward PE","Share Class","Issuer ID"]
    return pd.DataFrame(output,columns=columns),sorted(issues)


def series_change(pairs, first, last, tolerance):
    anchors=[]
    for target in [first,last]:
        eligible=defaultdict(set)
        for day,raw in pairs:
            d=date_only(day)
            if 0<=(target-d).days<=tolerance:
                eligible[d].add(number(raw))
        if not eligible:
            return None,[]
        d=max(eligible)
        values=eligible[d]
        if len(values)!=1 or (next(iter(values)) or 0)<=0:
            return None,[]
        anchors.append((str(d.date()),next(iter(values))))
    return anchors[1][1]/anchors[0][1]-1,[d for d,_ in anchors]


def periods(rows,day):
    """Reject conflicting period duplicates, including conflicting aliases at the same priority."""
    result={}
    for row in rows:
        end=date_only(row["end"])
        if end>day or (row.get("filed") and date_only(row["filed"])>=day):
            continue
        values={k:number(v) for k,v in row["items"].items()}
        if end in result and result[end]!=values:
            result[end]={}
        else:
            result[end]=values
    return result


def first(row,*keys):
    return next((row[k] for k in keys if row.get(k) is not None),None)


def cash(rows):
    """Four verified quarters or one annual row. Dollar magnitudes share a statement basis."""
    if len(rows) not in (1,4):
        return None,None
    fcf,net=[],[]
    for r in rows:
        free=r.get("Free Cash Flow")
        if free is None:
            ocf=r.get("Operating Cash Flow")
            capex=first(r,"Capital Expenditure","Purchase Of PPE")
            if ocf is not None and capex is not None:
                free=ocf-abs(capex)
        fcf.append(free)
        issuance=r.get("Net Common Stock Issuance")
        if issuance is None:
            sale=first(r,"Common Stock Issuance","Issuance Of Capital Stock")
            purchase=r.get("Repurchase Of Capital Stock")
            if sale is not None and purchase is not None:
                issuance=abs(sale)-abs(purchase)
        div=first(r,"Common Stock Dividend Paid","Cash Dividends Paid")
        net.append(abs(div)-issuance if div is not None and issuance is not None else None)
    return tuple(fsum(series) if None not in series else None for series in (fcf,net))


def changes(series):
    consecutive={}
    dates=sorted(series)
    for a,b in zip(dates,dates[1:]):
        if 335<=(b-a).days<=395 and series[a] and series[b] is not None:
            consecutive[str(b.date())]=100*(series[b]-series[a])/abs(series[a])
    return dict(list(consecutive.items())[-3:])


def growth_data(raw,sec,day):
    """SEC annual USD facts first, then exact vendor fields. Operating revenue is diagnostic only."""
    data,source={},{}
    income=periods(raw.get("income",[]),day)
    for metric,tags in [("Revenue",REVENUE),("Net Income",("NetIncomeLoss",))]:
        for name in tags:
            facts=defaultdict(lambda:defaultdict(set))
            for fact in sec.get("annual",{}).get(name,[]):
                filed,end,start=map(lambda k:date_only(fact[k]),("filed","end","start"))
                if end<=filed<day and 334<=(end-start).days<=395 and fact.get("form") in ("10-K","10-K/A","20-F","20-F/A"):
                    facts[end][filed].add(number(fact["val"]))
            values={d:next(iter(v[max(v)])) if len(v[max(v)])==1 else None for d,v in facts.items()}
            if values and (day-max(values)).days<=550 and (result:=changes(values)):
                data[metric],source[metric]=result,"SEC "+name
                break
        if metric not in data and income and (day-max(income)).days<=550:
            names=("Total Revenue","Revenue") if metric=="Revenue" else ("Net Income",)
            values={d:first(r,*names) for d,r in income.items()}
            if result:=changes(values):
                data[metric],source[metric]=result,"annual "+names[0]
    return data,source


def derive(raw, sec, day):
    """Derive comparable fractions with explicit input periods and currency provenance."""
    day=date_only(day)
    end=last_session(day)
    notes={}
    momentum,notes["momentum_dates"]=series_change(raw.get("prices",[]),end-pd.DateOffset(years=1),
                                                    end-pd.DateOffset(months=1),7)
    share,notes["share_dates"]=series_change(raw.get("shares",[]),end-pd.DateOffset(years=3),end,31)
    if raw.get("splits") and not raw.get("split_adjusted_shares"):
        share=None
        notes["share_basis"]="split basis unresolved"
    growth,notes["growth"]=growth_data(raw,sec,day)
    balance=periods(raw.get("balance",[]),day)
    leverage=None
    if balance and (day-max(balance)).days<=185 and raw.get("financialCurrency"):
        latest=balance[max(balance)]
        debt,equity=latest.get("Total Debt"),latest.get("Stockholders Equity")
        if debt is not None and debt>=0 and (equity or 0)>0:
            leverage=debt/equity
            notes["balance"]=str(max(balance).date())
    cap=number(raw.get("marketCap"))
    same=bool(raw.get("currency")) and raw["currency"]==raw.get("financialCurrency")
    compatible=raw.get("same_basis",True) and not any(term in str(raw.get("longName","")).upper()
                                                       for term in (" ADR","DEPOSITARY","DEPOSITORY RECEIPT"))
    yields=[None,None]
    if same and compatible and cap and cap>0:
        for label,n,age in [("quarterly",4,185),("annual",1,550)]:
            dataset=periods(raw.get(label,[]),day)
            dates=sorted(dataset,reverse=True)[:n]
            if len(dates)!=n or (day-dates[0]).days>age or any(not 75<=(x-y).days<=105 for x,y in zip(dates,dates[1:])):
                continue
            for i,v in enumerate(cash([dataset[d] for d in dates])):
                if yields[i] is None and v is not None:
                    yields[i]=v/cap
                    notes[("fcf_dates","payout_dates")[i]]=[str(d.date()) for d in dates]
    else:
        notes["yields"]="currency, market cap or share basis unavailable"
    if not compatible:
        share=None
    notes["currencies"]=[raw.get("financialCurrency"),raw.get("currency")]
    return {"FCF Yield":yields[0],"Shareholder Yield":yields[1],"Momentum (12-1)":momentum,
            "3Y Share Change":share,"Leverage (D/E)":leverage},growth,notes
