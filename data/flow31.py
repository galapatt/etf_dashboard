"""Fail-closed ETFdb evidence gates for v3.1. Legacy window logic is untouched."""
from math import fsum

import pandas as pd

from data.etf_flows import flow_metrics
from data.measurements import calendar, date_only, dated, last_session, number, sessions

COLUMNS = ["Ending AUM", "Net Flows", "Price Impact"]
CENT = .01


def positive_flow_weeks(values, through, exchange="XNYS"):
    """Count positive weekly USD totals over 12 complete exchange weeks."""
    friday = through.to_period("W-FRI").end_time.normalize()
    if last_session(friday, exchange) > through:
        friday -= pd.Timedelta(weeks=1)
    monday = friday - pd.Timedelta(weeks=11, days=4)
    days = sessions(monday, friday, exchange)
    flows = values.loc[monday:friday, "Net Flows"]
    # ETFdb may include zero-flow holidays. Never fill missing trading days.
    if flows.index.has_duplicates or flows.loc[~flows.index.isin(days)].ne(0).any():
        return None
    flows = flows.reindex(days)
    if flows.isna().any():
        return None
    weeks = flows.groupby(days.to_period("W-FRI"))
    if weeks.ngroups != 12:
        return None
    return sum(round(fsum(group), 2) > 0 for _, group in weeks)


def _check(data, start, end, exchange, published=None, require_total=False, *, direct=False):
    days = sessions(start,end,exchange)
    before = calendar(exchange).previous_session(days[0])
    opening = number(data["Ending AUM"].get(before))
    w = data.reindex(days)
    off = data.loc[before:end].index.difference(days.union(pd.DatetimeIndex([before])))
    flat = all(data.at[d,"Net Flows"] == data.at[d,"Price Impact"] == 0 and
               data.at[d,"Ending AUM"] == data["Ending AUM"].get(last_session(d,exchange))
               for d in off)
    calendar_ok = flat and not len(days.difference(data.index))
    amount_ok = w["Net Flows"].notna().all()
    flow = fsum(w["Net Flows"]) if amount_ok else None
    opening_ok = opening is not None and opening>0
    complete = opening_ok and w.notna().all().all() and w["Ending AUM"].gt(0).all()
    agreement = None
    total = tolerance = None
    if isinstance(published,(list,tuple)) and len(published)==2:
        value,precision = map(number,published)
        if value is not None and precision is not None and precision>=0:
            total,tolerance = value,precision
            if amount_ok:
                agreement = abs(flow-total)<=tolerance+CENT
    errors = {}
    residual = terminal = daily = None
    if complete:
        balances = w["Ending AUM"]
        diff = balances - balances.shift(fill_value=opening) - w["Net Flows"] - w["Price Impact"]
        errors = {str(day.date()):float(e) for day,e in diff.items() if abs(e)>CENT}
        residual = float(balances.iloc[-1]-opening-flow-fsum(w["Price Impact"]))
        terminal = abs(residual)<=CENT
        daily = not errors
    details = {}
    if direct:
        # ETFdb reports the total independently of its price-impact series.
        # Keep the accounting checks above as diagnostics for both sources.
        details = dict(daily_flow=flow, published_total=total, rounding_usd=tolerance,
                       flow_source="ETFdb published" if total is not None else "ETFdb daily")
        if total is not None:
            flow = total
        if not opening_ok:
            reason = "invalid_beginning_aum"
        elif total is None and not calendar_ok:
            reason = "missing_session" if flat else "invalid_off_calendar"
        elif flow is None:
            reason = "missing_flow"
        else:
            reason = ""
    elif not flat:
        reason = "invalid_off_calendar"
    elif not calendar_ok:
        reason = "missing_session"
    elif not opening_ok:
        reason = "invalid_beginning_aum"
    elif not complete:
        reason = "incomplete_accounting"
    elif not daily or not terminal or agreement is False:
        reason = "conflicting_evidence"
    elif require_total and agreement is None:
        reason = "missing_published_total"
    else:
        reason = ""
    return dict(start=start,end=end,aum_date=before,aum=opening,flow=flow,method="ETFdb",currency="USD",
                sessions=len(days),calendar_ok=calendar_ok,off_calendar=[str(d.date()) for d in off],
                amounts_complete=bool(amount_ok),published_ok=agreement,daily_ok=daily,cumulative_ok=terminal,
                residual_usd=residual,residual_bp=10000*residual/opening if complete else None,
                first_failure=next(iter(errors),None),daily_errors=errors,reason=reason,verified=not reason,**details)


def verify_windows(daily, report, config, *, available=None):
    day = date_only(report)
    release = day if available is None else date_only(available)
    output = dict(windows={},available=release,report_date=day,through=None)
    if daily is None or daily.empty:
        return output
    values = dated(daily).reindex(columns=COLUMNS).apply(lambda s:s.map(number)).astype(float)
    values = values.loc[:day]
    if values.empty:
        return output
    through = last_session(values.index[-1],config.exchange)
    extra = values.loc[values.index>through]
    bad_tail = any(row["Net Flows"]!=0 or row["Price Impact"]!=0 or
                   row["Ending AUM"]!=values["Ending AUM"].get(through) for _,row in extra.iterrows())
    output["through"]=through
    if not bad_tail and through <= release <= day and len(sessions(through,day,config.exchange))-1 <= config.max_flow_lag:
        output["positive_weeks"] = positive_flow_weeks(values, through, config.exchange)
    # Published totals refer only to their own dated endpoint.
    endpoint = date_only(daily.attrs.get("published_through",daily.index.max()))
    totals = daily.attrs.get("published_flows",{}) if endpoint==through else {}
    boundaries = [through-pd.DateOffset(months=i) for i in range(4)]
    for m in (1,3):
        row = _check(values,boundaries[m],through,config.exchange,totals.get(m,totals.get(str(m))),True,
                     direct=config.etfdb_activity)
        if bad_tail:
            row.update(reason="invalid_off_calendar",verified=False)
        elif not through<=release<=day:
            row.update(reason="unavailable_as_of",verified=False)
        elif len(sessions(through,day,config.exchange))-1>config.max_flow_lag:
            row.update(reason="stale_flow",verified=False)
        output["windows"][m]=row
    output["prior_months"]=[_check(values,boundaries[m],boundaries[m-1]-pd.Timedelta(days=1),config.exchange,
                                   direct=config.etfdb_activity)
                            for m in (3,2)]
    return output


def verified_flow(daily, report, config, available=None):
    source=verify_windows(daily,report,config,available=available)
    measured=flow_metrics(source,report,scales=config.flow_scales,weights=config.flow_weights,
                          max_lag=config.max_flow_lag,exchange=config.exchange)
    measured["evidence"]=source
    if not source["windows"]:
        measured["flags"]=["missing_daily_evidence"]
    elif config.etfdb_activity:
        windows = source["windows"].values()
        if any(w["daily_ok"] is False or w["cumulative_ok"] is False for w in windows):
            measured["flags"].append("aum_discrepancy")
        if any(w["published_ok"] is False for w in windows):
            measured["flags"].append("published_daily_difference")
    return measured
