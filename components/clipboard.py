import re
import json
from io import StringIO

import pandas as pd
from data.measurements import number, report_activity_changes, report_price_metrics
from data.scoring import ACTIVITY_VERSIONS, EVIDENCE_VERSIONS, FIXED_V3, STOCK_FLOW
from components.score_view import selected_score
from components.score_notes import component_notes, quality_points


PERCENT_TEXT_RE = re.compile(r"^\s*[-+]?\d[\d,]*(?:\.\d+)?%\s*$")
PERCENT_POINT_COLUMNS = {
    "Quarterly Turnover % of AUM",
    "Avg Daily Turnover % of AUM",
    "QoQ Volume Change %",
    "QoQ Avg Daily Volume Change %",
    "QoQ Total Volume Change %",
    "Quarterly Share Turnover %",
    "Quarter Return %",
}


def _percent_text_to_decimal(value):
    if not isinstance(value, str) or not PERCENT_TEXT_RE.match(value):
        return value
    cleaned = value.replace("%", "").replace(",", "").strip()
    try:
        return float(cleaned) / 100.0
    except ValueError:
        return value


def _display_name(column: dict) -> str:
    name = column.get("name") or column.get("id", "")
    if isinstance(name, list):
        return " ".join(str(part) for part in name if part)
    return str(name)


def table_copy_tsv(
    data,
    columns=None,
    percent_point_columns: set[str] | None = None,
) -> str:
    """Return TSV text with percent-looking values converted to decimals."""
    df = pd.DataFrame(data or [])
    if df.empty:
        return ""

    column_ids = None
    if columns:
        column_ids = [column["id"] for column in columns if column.get("id") in df.columns]
        labels = [_display_name(column) for column in columns if column.get("id") in df.columns]
        df = df[column_ids]
        df.columns = labels

    percent_point_columns = percent_point_columns or set()
    for column in df.columns:
        converted = df[column].map(_percent_text_to_decimal)
        if column in percent_point_columns:
            numeric = pd.to_numeric(converted, errors="coerce")
            converted = converted.where(numeric.isna(), numeric / 100.0)
        df[column] = converted

    buffer = StringIO()
    df.to_csv(buffer, sep="\t", index=False, na_rep="")
    return buffer.getvalue()


ACTIVITY_FIELDS = (
    "Total Shares Traded", "Quarterly Turnover % of AUM", "Avg Daily Volume",
    "Avg Daily Turnover % of AUM", "QoQ Volume Change %", "Total Dollar Volume",
    "Avg Daily Dollar Volume", "Quarter Return %",
)


def report_scores(scores):
    scores = selected_score(scores)
    model = scores.model
    components = model["components"].set_index("Component")["Score"]
    return {
        "Composite Score": model["composite"],
        **({"Liquidity": components.get("Liquidity")} if scores.version in ACTIVITY_VERSIONS else {}),
        "Holdings Quality": components.get("Holdings Quality"),
        "Return Trend": components.get("Return Trend"),
        "Insider Flow": components.get("Insider Flow"),
        "ETF Activity": components.get("ETF Activity"),
        "Expense Ratio Score": components.get("Expense Ratio"),
        "Risk-Adjusted Return": components.get("Risk-Adj. Return"),
    }


def audit_fields(scores, flows, latest):
    """Dated measurement details shared by the Excel and clipboard exports."""
    view = selected_score(scores, flows)
    scores, flows, model = view.result, view.flows, view.model

    def iso(value):
        date = pd.to_datetime(value, errors="coerce")
        return date.date().isoformat() if pd.notna(date) else None

    row = {"Score Version": view.version, "Effective Coverage": model["effective_coverage"],
           "Review Coverage": model["review"], "Source As Of": scores["source_as_of"],
           "Data Available": scores["available"], "Flows Through": iso(flows.get("through")),
           "Flow Available": iso(flows.get("available")), "Requested Period": scores["period"]}
    for field, value in scores["config"].items():
        if field in ("factor_multiplier", "insider_recent_weight", "insider_scale", "include_planned",
                     "sharpe_weight", "spread_weight", "max_rate_age_days", "spread_days", "volume_sessions",
                     "legacy_activity", "legacy_growth"):
            continue
        row[f"Config {field}"] = ", ".join(map(str, value)) if isinstance(value, (tuple,list)) else value
    for name in ("Complete", "Flags", "Return Start", "Return End", "Sessions", "Expected Sessions",
                 "Full Quarter Return", "Original Return", "Original Volume Change",
                 "QoQ Total Volume Change %", "Quarterly Share Turnover %"):
        row[f"Activity {name}"] = latest.get(name)
    for m in (1, 3):
        window = flows.get("windows", {}).get(m, {})
        for key in ("start", "end", "aum_date"):
            row[f"Flow {key.replace('_', ' ').title()} ({m}M)"] = iso(window.get(key))
        for key in ("verified", "method", "reason", "raw_flow", "raw_aum"):
            row[f"Flow {key.replace('_', ' ').title()} ({m}M)"] = window.get(key)
    for position, window in enumerate(flows.get("prior_months", []), 1):
        for key in ("start", "end", "aum_date"):
            row[f"Prior month {position} {key}"] = iso(window.get(key))
        for key in ("flow", "aum", "reason"):
            row[f"Prior month {position} {key}"] = window.get(key)
    for label, group in (("Flow", view.flow), ("Returns", view.detail["history"]),
                         ("Liquidity", view.detail["liquidity"]), ("Expense fraction", scores["fees"]),
                         ("Fee scenario score", scores["fee_scenarios"])):
        for field, value in group.items():
            row[f"{label} {field}"] = ", ".join(value) if isinstance(value, list) else value
    insider = view.detail["metrics"].set_index("Metric").loc["Insider Flow"]
    for field in ("Eligible issuers", "Covered issuers", "Zero transactions", "Filing dates",
                  "Transaction start", "Transaction end"):
        row[f"Insider {field}"] = insider[field]
    for version, result in scores["versions"].items():
        if version in EVIDENCE_VERSIONS:
            continue
        row[f"{version} composite"] = result["composite"]
        row[f"{version} coverage"] = result["effective_coverage"]
        for component in result["components"].to_dict("records"):
            for field in ("Observed score", "Coefficient", "Reliability", "Contribution", "Notes"):
                row[f"{version} {component['Component']} {field}"] = component[field]
    # Everything new follows the last legacy v2 field, including configuration.
    if "v3" in scores:
        model = scores["versions"]["v3"]
        candidate = scores["v3"]
        row["v3 observed composite"] = model["observed_composite"]
        row["v3 review"] = model["review"]
        row["v3 formula"] = model["formula"]
        row["v3 selected period CAGR"] = candidate["selected_cagr"]
        for field, value in scores["config"].items():
            if field in ("legacy_activity", "legacy_growth") and view.version != STOCK_FLOW:
                continue
            if view.version == STOCK_FLOW and field == "include_planned":
                row["Legacy P/S config include_planned"] = value
                continue
            if "Config " + field not in row:
                row["Config " + field] = value
        for group in ("quality", "history", "liquidity"):
            for field, value in candidate[group].items():
                row[f"v3 {group} {field}"] = ", ".join(value) if isinstance(value, list) else value
        for metric in candidate["metrics"].to_dict("records"):
            for field in ("Observed score", "Portfolio coverage", "Adjusted score", "Base allocation"):
                row[f"v3 metric {metric['Metric']} {field}"] = metric[field]
        for field in ("recent_bp", "prior_bp", "acceleration_bp", "counts", "reason"):
            row[f"v3 insider {field}"] = json.dumps({k: v[field] for k,v in candidate["insiders"].items()},
                                                     sort_keys=True, allow_nan=False)
    for version, model in scores["versions"].items():
        row[f"{version} formula"] = model["formula"]
        row[f"{version} configuration hash"] = model["config_hash"]
    for version in EVIDENCE_VERSIONS:
        if version not in scores:
            continue
        meta = scores[version]
        model = scores["versions"][version]
        for name in ("composite","observed_composite","effective_coverage","attainable_coverage","evidence_state","review"):
            row[f"{version} "+name.replace("_"," ")]=model[name]
        for part in model["components"].to_dict("records"):
            for key in ("Observed score","Coefficient","Reliability","Score","Contribution","Notes"):
                row[f"{version} {part['Component']} {key}"]=part[key]
        row[f"{version} cutoff"]=meta["cutoff"]
        for group in ("quality","history","liquidity","sources","statuses","missing"):
            for field,value in meta[group].items():
                row[f"{version} {group} {field}"]=json.dumps(value,default=str) if isinstance(value,(dict,list)) else value
        for metric in meta["metrics"].to_dict("records"):
            for key in ("Portfolio coverage","Observed score","Adjusted score"):
                row[f"{version} {metric['Metric']} {key}"]=metric[key]
        for m,window in meta["flow"]["evidence"]["windows"].items():
            for field,value in window.items():
                if field in ("flow", "aum") and not window["verified"]:
                    row[f"{version} {m}M raw unverified {field}"] = value
                    value = None
                row[f"{version} {m}M {field}"]=json.dumps(value) if isinstance(value,(dict,list)) else str(value) if isinstance(value,pd.Timestamp) else value
        for key in ("reason","broad_bp","recent_bp","prior_bp","acceleration_bp","counts"):
            row[f"{version} insider {key}"]=json.dumps({k:v[key] for k,v in meta["insiders"].items()},default=str)
    if view.version == STOCK_FLOW:
        row.update(view.detail["insider_periods"])
        row["Insider methodology"] = "Weighted reported insider activity over 180 days"
        row["Insider evidence key"] = view.detail["evidence_key"]
        row["Insider stock policy"] = json.dumps(view.detail["stock_policy"], sort_keys=True)
        for field in ("status", "recent_shares", "prior_shares", "shares_date", "share_notices"):
            row[f"{STOCK_FLOW} insider {field}"] = json.dumps(
                {ticker:item.get(field) for ticker,item in view.detail["insiders"].items()}, sort_keys=True)
    # Keep the historical comparison columns intact. These fields describe the headline.
    row["Observed Composite"] = view.model["observed_composite"]
    row["Attainable Coverage"] = view.model.get("attainable_coverage")
    row["Evidence State"] = view.model.get("evidence_state")
    row["Scored Period"] = "1Y" if view.version in FIXED_V3 else scores["period"]
    row["Chart Period Return"] = scores["history"]["total_return"]
    if view.version in EVIDENCE_VERSIONS:
        row["Score Cutoff"] = view.detail["cutoff"]
        row["Source Statuses"] = json.dumps(view.detail["statuses"], sort_keys=True)
        row["Disclosed Holdings Weight (T)"] = view.quality["constituent_weight"]
        row["Joint Quality Coverage (q)"] = view.quality["metric_weighted_coverage"]
        row["Quality Completeness (q/T)"] = view.completeness
        for m, window in flows["windows"].items():
            row[f"Flow Status ({m}M)"] = window["status"]
        for name, value in component_notes(view).items():
            row[f"Score notes · {name}"] = value
        for metric, impact in quality_points(view).items():
            row[f"Quality contribution · {metric}"] = impact
    return row


def latest_report_row(activity, flows, scores, holdings, *, etf, expense_ratio=None):
    """Combine the last completed activity quarter with the current ETF snapshot."""
    view = selected_score(scores, flows)
    inputs = view.detail.get("activity32", {})
    market = activity.attrs.get("market32", inputs.get("market"))
    spy = activity.attrs.get("spy_close")
    daily = (flows or {}).get("_daily31", inputs.get("daily"))
    scores, flows = view.result, view.flows
    report_date = pd.Timestamp(scores.get("report_date") or flows.get("report_date") or pd.Timestamp.now(tz="America/New_York"))
    if not activity.empty and scores.get("report_date"):
        periods = pd.PeriodIndex(activity["Quarter"], freq="Q")
        activity = activity.loc[periods.end_time.normalize() <= report_date].sort_values("Quarter")
    latest = activity.iloc[-1] if not activity.empty else {}
    row = {"ETF": etf, "Quarter": latest.get("Quarter"), "Report Date": report_date.date().isoformat()}
    row.update({field: latest.get(field) for field in ACTIVITY_FIELDS})
    windows = flows.get("windows", {})
    for months in (1, 3):
        # ETFdb rates are already fractions, just like concentration.
        rate = windows.get(months, {}).get("rate")
        if scores.get("report_date") and view.version not in EVIDENCE_VERSIONS:
            pct = view.flow[f"r{months}_pct"]
            rate = pct / 100 if pct is not None else None
        row[f"Inflow ({months}M) % of Beginning AUM"] = rate

    row.update(report_scores(view))
    coverage = scores["coverage"]
    # A lower bound would look like a complete concentration in a standalone row.
    row["Top Ten Concentration"] = None if coverage["provisional"] else coverage["top_ten_weight"]
    counts = holdings.get("Number of Holdings", pd.Series(dtype=float)).dropna()
    row["Number of Holdings"] = counts.iloc[0] if not counts.empty else None
    row["Expense Ratio %"] = scores["fees"]["total"] if scores.get("report_date") else expense_ratio
    row["Holdings Quality Coverage %"] = view.quality["metric_weighted_coverage"]
    metrics = view.detail["metrics"].set_index("Metric")
    row["Insider Flow Coverage %"] = metrics.at["Insider Flow", "Portfolio coverage"]
    for months in (1, 3):
        window = windows.get(months, {})
        row[f"Net Flow ({months}M) USD"] = window.get("flow")
        row[f"Beginning AUM ({months}M) USD"] = window.get("aum")
    if scores.get("report_date"):
        row.update(audit_fields(view, flows, latest))
    if view.version in EVIDENCE_VERSIONS:
        row.update(view.detail.get("report_growth", {}))
        row.update(report_price_metrics(market, spy, report_date))
        row.update(report_activity_changes(activity))
        row["Positive Net Flow Weeks (12W)"] = flows.get("positive_weeks")
        through = flows.get("through")
        if daily is not None and through is not None and "Ending AUM" in daily:
            amount = number(daily["Ending AUM"].get(through))
            if amount and amount > 0:
                row["AUM USD"] = amount
    for name in PERCENT_POINT_COLUMNS | {"Activity QoQ Total Volume Change %", "Activity Quarterly Share Turnover %"}:
        if row.get(name) is not None:
            row[name] /= 100
    return {key: None if pd.isna(value) else value for key, value in row.items()}


def report_copy_tsv(row):
    """One stable quarterly summary for both dashboard choices. Keep audit data in Excel."""
    version = row.get("Score Version")
    if version not in EVIDENCE_VERSIONS:
        return table_copy_tsv([row])

    def formatted(key, spec=".4f", *, percent=False):
        value = row.get(key)
        if value is None or pd.isna(value):
            return ""
        return format(float(value) * (100 if percent else 1), spec)

    summary = {
        "ETF": row["ETF"],
        "Report Date": pd.Timestamp(row["Report Date"]).date().isoformat(),
        "Annualized Volatility 3M %": formatted("Annualized Volatility 3M %", percent=True),
        "Distance From 200D MA %": formatted("Distance From 200D MA %", percent=True),
        "AUM USD": formatted("AUM USD", ".2f"),
        "Top Ten Concentration %": formatted("Top Ten Concentration", percent=True),
        "Composite Score": formatted("Composite Score"),
    }
    for name in ("Holdings Quality", "Insider Flow"):
        summary[name + " Score"] = formatted(f"{version} {name} Score")
    summary["Expense Ratio %"] = formatted("Expense Ratio %", percent=True)
    summary["Risk-Adj. Return Score"] = formatted(f"{version} Risk-Adj. Return Score")
    summary["Positive Net Flow Weeks (12W)"] = formatted("Positive Net Flow Weeks (12W)", ".0f")
    summary["Liquidity Score"] = formatted(f"{version} Liquidity Score")
    for key in ("Effective Coverage", "Holdings Quality Coverage %", "Insider Flow Coverage %",
                "Return 1M %", "Return 3M %", "Return 1Y %",
                "Weighted Revenue Growth %", "Weighted Net Income Growth %",
                "Excess Return vs SPY 1M %", "Excess Return vs SPY 3M %",
                "Drawdown From 52W High %", "Dollar Volume Change %"):
        summary["Effective Coverage %" if key == "Effective Coverage" else key] = formatted(key, percent=True)
    summary["Turnover Change (pp)"] = formatted("Turnover Change (pp)")
    summary["Net Flow Acceleration (pp)"] = formatted("Flow accel_pp")
    summary["Net Flow (1M) USD"] = formatted("Net Flow (1M) USD", ".2f")
    for m in (1, 3):
        summary[f"Net Flow ({m}M) % of Beginning AUM"] = formatted(
            f"Inflow ({m}M) % of Beginning AUM", percent=True)
    return pd.DataFrame([summary]).to_csv(sep="\t", index=False, lineterminator="\n")


def latest_report_tsv(activity, flows, scores, holdings, *, etf, expense_ratio=None):
    row = latest_report_row(activity, flows, scores, holdings, etf=etf, expense_ratio=expense_ratio)
    return report_copy_tsv(row)
