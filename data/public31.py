"""Market and statement source adapter shared by Dash and the dated study."""
import pandas as pd
import yfinance as yf

from data.measurements import last_session,number,sessions


def statement(df,labels):
    return [{"end":str(d.date()),"items":{k:number(v) for k,v in col.items() if k in labels}}
            for d,col in df.items()] if df is not None else []


def issuer(symbol, last=None, ticker=None):
    last = last_session() if last is None else last
    t = ticker if ticker is not None else yf.Ticker(symbol)
    record={"errors":[]}
    try:
        info=t.info
        record["symbol"] = info.get("symbol")
        for k in ["currency","financialCurrency","marketCap","totalDebt","sharesOutstanding","bookValue",
                  "trailingPE","forwardPE","dividendYield","quoteType","exchange","sector","longName"]:
            record[k]=info.get(k)
    except Exception as e:
        record["errors"].append("info "+type(e).__name__)
    labels={"Free Cash Flow","Operating Cash Flow","Capital Expenditure","Purchase Of PPE",
            "Net Common Stock Issuance","Repurchase Of Capital Stock","Common Stock Issuance",
            "Issuance Of Capital Stock","Cash Dividends Paid","Common Stock Dividend Paid"}
    for tag,fun in [("income",lambda:statement(t.financials,{"Total Revenue","Operating Revenue","Net Income","Revenue"})),
                    ("annual",lambda:statement(t.cashflow,labels)),("quarterly",lambda:statement(t.quarterly_cashflow,labels)),
                    ("balance",lambda:statement(t.quarterly_balance_sheet,{"Total Debt","Stockholders Equity","Ordinary Shares Number"}))]:
        try:
            record[tag]=fun()
        except Exception as e:
            record["errors"].append(tag+" "+type(e).__name__)
    try:
        shares=t.get_shares_full(start=str((last-pd.DateOffset(years=3,days=40)).date()))
        record["shares"]=[[str(d.date()),number(x)] for d,x in shares.items()
                          if d.date()<=last.date() and (d.tz_localize(None)<last-pd.DateOffset(years=3)+pd.Timedelta(days=5)
                          or d.tz_localize(None)>last-pd.Timedelta(days=40))]
    except Exception:
        record["errors"].append("shares")
    try:
        prices=t.history(start=str((last-pd.DateOffset(years=3,days=35)).date()),auto_adjust=False,actions=True)
        record["splits"]={str(d.date()):float(v) for d,v in prices["Stock Splits"].items() if v and d.date()<=last.date()}
        record["prices"]=[[str(d.date()),number(x)] for d,x in prices["Adj Close"].items()
                          if d.date()<=last.date() and any(-12<=(d.tz_localize(None)-(last-pd.DateOffset(months=m))).days<=0 for m in [1,12])]
        grid = sessions(last-pd.Timedelta(days=179), last)
        history = prices["Stock Splits"].copy()
        history.index = history.index.tz_localize(None).normalize()
        record["split_history_complete"] = bool(not history.index.has_duplicates and
                                                  history.reindex(grid).notna().all())
    except Exception:
        record["errors"].append("prices")
    record["retrieved"]=pd.Timestamp.now(tz='UTC').isoformat()
    return symbol,record
