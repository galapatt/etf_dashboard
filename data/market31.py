"""Cutoff, history and reference validation for v3.1."""
import numpy as np
import pandas as pd

from data.candidate import partial_liquidity
from data.measurements import calendar, date_only, dated, historical_rates, horizon_sessions, last_session, numeric


def timestamp(value):
    t=pd.Timestamp(value)
    if pd.isna(t) or t.tzinfo is None:
        raise ValueError("timezone_required")
    return t.tz_convert("UTC")


def source_status(metadata, cutoff):
    if not metadata:
        return "vintage_unknown"
    times={}
    for field in ("observed","published","retrieved"):
        value=metadata.get(field)
        if value is not None:
            if len(str(value))==10:
                if date_only(value)>date_only(cutoff.tz_convert("America/New_York")):
                    return "future_"+field
                times[field]=pd.Timestamp(value,tz="America/New_York").tz_convert("UTC")
            else:
                times[field]=timestamp(value)
            if times[field]>cutoff:
                return "future_"+field
    if list(times.values())!=sorted(times.values()):
        return "invalid_chronology"
    return "verified" if len(times)==3 and all(len(str(metadata[k]))>10 for k in times) else "vintage_unknown"


def history31(returns, close, end, config, rates=None, *, inception=None, status=None,
              drawdown_only=False, elapsed=False, drawdown_divisor=4., horizon=12):
    end=last_session(end,config.exchange)
    grid=horizon_sessions("1Y",end,config.exchange) if horizon==12 else calendar(config.exchange).sessions_in_range(
        last_session(end-pd.DateOffset(months=horizon),config.exchange),end)
    flags=[]
    result=dict(trend_score=None,risk_score=None,drawdown=None,sharpe=None,observations=0,reliability=0.,
                total_return=None,horizon_return=None,through=None,start=None,flags=flags,peak=None,trough=None,
                rate_fallbacks=0,rate_observations=0,expected=len(grid)-1,risk_fraction=1.)
    has_prices=close is not None and not close.empty
    result["basis"]="Adjusted close" if has_prices else "Supplied daily returns"
    if has_prices:
        px=numeric(dated(close)).reindex(grid)
        valid=px.dropna()
        if status=="terminal" and len(valid) and valid.iloc[-1]==0:
            flags.append("verified_terminal_loss")
            result["drawdown"]=-1.
            return result
        if (valid<=0).any():
            flags.append("invalid_close")
            return result
        if len(valid):
            result["observed_drawdown"]=float((valid/valid.cummax()-1).min())
        series=px.pct_change(fill_method=None).iloc[1:]
    elif returns.empty or pd.api.types.is_numeric_dtype(returns.index.dtype):
        flags.append("missing_dated_prices")
        return result
    else:
        series=numeric(dated(returns)).reindex(grid[1:])
        series=series.where(series>-1)
    if status in ("suspended","terminal","stale"):
        flags.append(status)
        return result
    if series.empty or pd.isna(series.iloc[-1]):
        flags.append("stale_endpoint")
        return result
    series=series.loc[series.first_valid_index():]
    if series.isna().any() or (has_prices and len(px.dropna())!=len(series)+1):
        flags.append("internal_gap")
        result["observations"]=int(series.count())
        return result
    n=len(series)
    start=grid[-n-1]
    if start!=grid[0]:
        if inception is not None:
            if abs((start-date_only(inception)).days)>7:
                flags.append("missing_start")
                return result
            flags.append("short_inception")
        else:
            flags.append("partial_unknown_start")
    h=1. if start==grid[0] else min(1.,n/(config.observations_per_year*horizon/12))
    wealth=np.r_[1.,np.cumprod(1+series.to_numpy(dtype=float))]
    if not np.isfinite(wealth).all() or (wealth<=0).any():
        flags.append("invalid_wealth")
        return result
    depths=wealth/np.maximum.accumulate(wealth)-1
    trough=int(np.argmin(depths))
    peak=int(np.argmax(wealth[:trough+1]))
    dd=float(depths[trough])
    total=float(wealth[-1]-1)
    result.update(total_return=total,horizon_return=total if start==grid[0] else None,observations=n,
                  reliability=h,drawdown=dd,trend_score=float(np.clip(5+12.5*total,0,10)),
                  start=str(start.date()),through=str(end.date()),peak=str(grid[-n-1+peak].date()),
                  trough=str(grid[-n-1+trough].date()))
    if series.eq(0).all():
        flags.append("flat_prices_check_staleness")
    annual=historical_rates(series.index,rates,config.max_rate_age_days)
    missing=int(annual.isna().sum())
    if missing:
        flags.append("constant_rate_fallback" if config.risk_free_annual else "zero_rate_fallback")
    result.update(rate_fallbacks=missing,rate_observations=n-missing)
    time=np.diff(grid[-n-1:].to_numpy())/np.timedelta64(1,"D")/365 if elapsed else 1/252
    rf=np.expm1(np.log1p(annual.fillna(config.risk_free_annual).to_numpy())*time)
    excess=series.to_numpy()-rf
    volatility=float(np.std(excess,ddof=1)) if n>1 else None
    result["excess_sd"]=volatility
    downside=float(np.clip(10+100*dd/drawdown_divisor,0,10))
    if volatility is None or not np.isfinite(volatility) or volatility<=1e-12:
        flags.append("undefined_excess_volatility")
        if drawdown_only:
            result.update(risk_fraction=1-config.sharpe_weight,risk_score=downside)
        return result
    sharpe=float(np.sqrt(252)*np.mean(excess)/volatility)
    result.update(sharpe=sharpe,risk_score=float(config.sharpe_weight*np.clip(5+1.8*sharpe,0,10)
                                                 +(1-config.sharpe_weight)*downside))
    return result


def liquidity31(history,reference,report,config,cutoff,allow_outside=False):
    end=last_session(report,config.exchange)
    if reference is not None and {"ETF","As Of","Available"}<=set(reference):
        reference=reference.copy()
        asof=pd.to_datetime(reference["As Of"],errors="coerce")
        available=pd.to_datetime(reference["Available"],errors="coerce")
        ok=(available>=asof)&(available<=date_only(report))&(asof==end)
        reference=reference.rename(columns={k:k.title() for k in ("published","retrieved")
                                            if k in reference and k.title() not in reference})
        for k in ("Published","Retrieved"):
            if k in reference:
                ok &= reference[k].map(lambda t: pd.notna(t) and calendar(config.exchange).session_close(end)<=timestamp(t)<=cutoff)
        if {"Published","Retrieved"}<=set(reference):
            ok &= pd.to_datetime(reference.Published,utc=True)<=pd.to_datetime(reference.Retrieved,utc=True)
        reference=reference[ok]
    result=partial_liquidity(history,reference,report,config)
    points=mass=0.
    for field,key,w in [("Median Spread","spread",config.spread_weight),
                        ("Median Dollar Volume","volume",1-config.spread_weight)]:
        pct=result[key+"_percentile"]
        if pct is None:
            continue
        peers=numeric(reference[field])
        peers=peers[peers.ge(0)]
        value=result[key+"_median"]
        outside=not peers.min()<=value<=peers.max()
        result.update({key+"_min":float(peers.min()),key+"_max":float(peers.max()),
                       key+"_ties":int(peers.eq(value).sum()),key+"_outside":bool(outside)})
        if outside:
            result["flags"].append(key+"_outside_support")
            if not allow_outside:
                continue
        mass+=w
        points+=w*(1-pct if key=="spread" else pct)
    result.update(reliability=mass,score=min(10.,10*points/mass) if mass else None)
    return result
