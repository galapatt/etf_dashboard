"""First-seen evidence and evaluation ledger. A later replay never backdates a collection."""
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import tempfile

import numpy as np
import pandas as pd

from data.scoring import ACTIVITY_VERSIONS, STOCK_FLOW
from data.market31 import timestamp, source_status
from data.measurements import calendar, date_only, last_session, sessions, historical_rates


def clean(x):
    if isinstance(x,pd.Series):
        x=x.to_frame()
    if isinstance(x,pd.DataFrame):
        return clean({"data":x.to_dict("split"),"attributes":x.attrs})
    if isinstance(x,dict):
        return {str(k):clean(v) for k,v in x.items()}
    if isinstance(x,(tuple,list,np.ndarray)):
        return [clean(v) for v in x]
    if isinstance(x,pd.Timestamp):
        return x.isoformat()
    if x is None or pd.isna(x):
        return None
    return x.item() if isinstance(x,np.generic) else x


def encoded(x):
    return json.dumps(clean(x),sort_keys=True,allow_nan=False,separators=(",",":")).encode()


def hash_bytes(value):
    return hashlib.sha256(value).hexdigest()


def publish(path,raw):
    path.parent.mkdir(exist_ok=True,parents=True)
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:
        f.write(raw)
    try:
        os.link(f.name,path)
        return True
    except FileExistsError:
        logging.getLogger(__name__).info("first_seen_collision %s",path)
        return False
    finally:
        Path(f.name).unlink()


def store_capture(folder, symbol, result, evidence, universe, *, captured_at=None, reference_id=None):
    if not re.fullmatch("[A-Z0-9][A-Z0-9.-]*",symbol) or symbol not in universe or len(set(universe))!=len(universe):
        raise ValueError("invalid_cohort")
    stamp=timestamp(captured_at or pd.Timestamp.now(tz="UTC"))
    version = result["version"] if result["version"] in ACTIVITY_VERSIONS else "v3.1"
    cutoff=timestamp(result[version]["cutoff"])
    day=date_only(result["report_date"])
    exchange=result["config"]["exchange"]
    if (not calendar(exchange).session_close(last_session(day,exchange))<=cutoff<=stamp
            or stamp.tz_convert("America/New_York").date()!=day.date()):
        raise ValueError("impossible_capture")
    sources=result[version]["sources"]
    for metadata in [*sources.values(),*result[version]["issuer_sources"].values()]:
        if source_status(metadata,cutoff) not in ("verified","vintage_unknown"):
            raise ValueError("unavailable_evidence")
    base=Path(folder)/("evidence" + version[1:].replace(".", ""))
    hashes={}
    for key,value in evidence.items():
        data=encoded(value)
        hashes[key]=hash_bytes(data)
        target=base/"objects"/hashes[key]
        if not publish(target,data) and hash_bytes(target.read_bytes())!=hashes[key]:
            raise ValueError("damaged_evidence")
    directory=Path(__file__).parent
    revision=hash_bytes(b"".join(p.name.encode()+p.read_bytes() for p in sorted(directory.glob("*.py"))))
    manifest=dict(schema=2,symbol=symbol,report_date=str(day.date()),cutoff=cutoff.isoformat(),
                  captured_at=stamp.isoformat(),universe=sorted(universe),sources=sources,objects=hashes,
                  reference_id=reference_id or hashes.get("reference"),revision=revision,config=result["config"],
                  period=result["period"],versions=result["versions"],verification=result[version]["statuses"])
    # One primary observation per day/configuration, independent of dashboard period.
    key=result["versions"][version]["config_hash"]
    destination = base/str(day.date())/key
    if version == STOCK_FLOW:
        manifest.update(version=version, stock_policy=result[version]["stock_policy"],
                        insider_key=result[version]["evidence_key"])
        manifest["evidence_key"] = hash_bytes(encoded([version, key, cutoff.isoformat(), hashes, manifest["insider_key"]]))
        destination = destination/manifest["evidence_key"]
    return publish(destination/(symbol+".json"),encoded(manifest))


def forward_path(prices, cutoff, evaluation, months, *, rates=None, terminal=None, exchange="XNYS"):
    """Total-return index. Terminal proceeds must use the same per-unit basis."""
    t,now=timestamp(cutoff),timestamp(evaluation)
    cal=calendar(exchange)
    start=cal.date_to_session(date_only(t.tz_convert(cal.tz)),direction="next")
    if cal.session_close(start)<=t:
        start=cal.next_session(start)
    target=start+pd.DateOffset(months=months)
    if target>cal.last_session:
        import exchange_calendars as xc
        cal=xc.get_calendar(exchange,start=start-pd.Timedelta(days=7),end=target+pd.Timedelta(days=7))
    end=cal.date_to_session(target,direction="previous")
    result={"start":str(start.date()),"end":str(end.date()),"status":"immature"}
    if cal.session_close(end)>now:
        return result
    final=None
    if terminal is not None and date_only(terminal["date"])<=end:
        if timestamp(terminal["available"])>now or terminal.get("proceeds") is None:
            return dict(result,status="censored_terminal")
        final=float(terminal["proceeds"])
        end=date_only(terminal["date"])
        if end<=start or not cal.is_session(end) or final<0 or not np.isfinite(final):
            return dict(result,status="invalid_terminal")
    if prices.index.has_duplicates:
        raise ValueError("duplicate_outcome_price")
    path=prices.reindex(cal.sessions_in_range(start,end)).astype(float)
    if final is not None:
        path.iloc[-1]=final
    if not np.isfinite(path).all() or (path.iloc[:-1]<=0).any() or (final is None and path.iloc[-1]<=0):
        return dict(result,status="censored")
    r=path.pct_change(fill_method=None).iloc[1:]
    annual=historical_rates(r.index,rates,7)
    excess=r-np.expm1(np.log1p(annual.fillna(0))/252)
    vol=excess.std()
    return dict(result,status="terminal" if final is not None else "complete",total=path.iloc[-1]/path.iloc[0]-1,
                drawdown=(path/path.cummax()-1).min(),sharpe=excess.mean()*np.sqrt(252)/vol if vol>1e-12 else None,
                rate_fallbacks=int(annual.isna().sum()))


def evaluate(cohorts,paths,evaluation,months,*,rates=None,terminals=None):
    """One predeclared model/configuration per call. Preserve unavailable members in the ledger."""
    ledger,stats=[],[]
    previous=None
    for cutoff,rows in sorted(cohorts.items(),key=lambda item:timestamp(item[0])):
        if timestamp(cutoff)>timestamp(evaluation):
            raise ValueError("future_evaluation_cohort")
        members={}
        for row in rows:
            symbol=row["ETF"]
            if symbol in members:
                raise ValueError("duplicate_evaluation_key")
            if timestamp(row["available"])>timestamp(cutoff):
                raise ValueError("future_score")
            members[symbol]=row["score"]
            outcome=forward_path(paths.get(symbol,pd.Series(dtype=float)),cutoff,evaluation,months,
                                 rates=rates,terminal=(terminals or {}).get(symbol))
            ledger.append(dict(cutoff=cutoff,ETF=symbol,score=row["score"],**outcome))
        values=pd.Series(members,dtype=float)
        def rho(a,b):
            pair=pd.concat([a,b],axis=1).dropna()
            return pair.iloc[:,0].rank().corr(pair.iloc[:,1].rank()) if len(pair)>1 and pair.nunique().min()>1 else None
        frame=pd.DataFrame(ledger)
        rows=frame.loc[frame.cutoff==cutoff].set_index("ETF")
        stat=dict(cutoff=cutoff,N=len(rows),stability=rho(values,previous) if previous is not None else None)
        previous=values
        for field in ("total","sharpe","drawdown"):
            data=rows.get(field,pd.Series(index=rows.index,dtype=float)).astype(float)
            paired=pd.concat([values.rename("score"),data.rename("y")],axis=1).dropna()
            ranks=paired.score.rank(pct=True)
            stat[field+"_n"]=len(paired)
            stat[field+"_ic"]=rho(values,data)
            stat[field+"_sd"]=paired.y.std() if len(paired)>1 else None
            stat[field+"_quintile_gap"]=(paired.y[ranks>.8].mean()-paired.y[ranks<=.2].mean()
                                          if len(paired)>=5 and (ranks>.8).any() and (ranks<=.2).any() else None)
        stats.append(stat)
    valid=[s["total_ic"] for s in stats if s["total_ic"] is not None]
    return dict(months=months,eligible_dates=len(valid),estimate=float(np.mean(valid)) if valid else None,
                dates=stats,ledger=ledger)
