import dash_bootstrap_components as dbc
from dash import dcc, html, dash_table
from dash.dash_table.Format import Format, Scheme, Sign, Symbol

from components.clipboard import PERCENT_POINT_COLUMNS, table_copy_tsv, latest_report_row, report_copy_tsv
from components.score_view import ScoreView, selected_score
from components.score_notes import component_notes, insider_rows, largest_moves, quality_points
from data.scoring import ACTIVITY_VERSIONS, EVIDENCE_VERSIONS, FIXED_V3, STOCK_FLOW, classification


def latest_report_controls(etf, activity, flows, scores, holdings, *, expense_ratio=None):
    view = selected_score(scores, flows)
    row = latest_report_row(activity, flows, view, holdings, etf=etf, expense_ratio=expense_ratio)
    return report_copy_controls(row, view.flows.get("through"))


def report_copy_controls(row, through):
    report = report_copy_tsv(row)
    compact = row.get("Score Version") in EVIDENCE_VERSIONS
    flow_label = f"ETFdb flows through {through:%b %d, %Y}" if through is not None else "Flows unavailable"
    if compact:
        heading = f"{row['ETF']} · Quarterly report · {row['Report Date']}"
        description = f"{flow_label} · 30 columns · Growth uses the latest quarter YoY · Scores out of 10 · Changes marked pp are percentage points"
    else:
        quarter = row["Quarter"] or "Quarter unavailable"
        heading = f"{row['ETF']} · {quarter} activity · Current scores and holdings"
        description = f"{flow_label} · Percentages as decimals except flow rates in pct and acceleration in pp · Unavailable fields blank"
    return html.Div([
        html.Div([
            html.Strong(heading),
            html.Div(description, className="small"),
        ]),
        html.Div([
            dcc.Clipboard(id="copy-latest-report", content=report,
                          title="Copy report headers and one row for Excel",
                          className="btn btn-primary copy-latest-report"),
            dcc.Clipboard(id="copy-latest-row", content=report.partition("\n")[2],
                          title="Copy the same row without headers",
                          className="btn btn-outline-info copy-latest-row"),
        ], className="d-flex gap-2 flex-wrap"),
    ], className="d-flex justify-content-between align-items-center gap-2 flex-wrap mb-3")


def copy_table_control(content: str):
    return html.Div(
        [
            html.Span("Copy TSV", className="me-1"),
            dcc.Clipboard(
                content=content,
                title="Copy table with percentages as decimals",
                style={"display": "inline-block", "fontSize": 18, "verticalAlign": "middle"},
            ),
        ],
        className="d-inline-flex align-items-center",
        style={"color": "#b8c7d9", "fontSize": "13px"},
    )


def returns_chart(fig_line, fig_corr):
    return dbc.Row([
        dbc.Col([dcc.Graph(figure=fig_line)], width=6),
        dbc.Col([dcc.Graph(figure=fig_corr)], width=6),
    ], className="mt-4")


def fund_flow_section(etf, summary, metrics=None):
    variant = "score"
    if isinstance(summary, ScoreView):
        if summary.version in ("v2", *FIXED_V3):
            variant = summary.result["config"]["flow_variant"]
        summary, metrics = summary.flows, summary.flow
    heading = html.H5(f"{etf} · ETF fund flows", className="mb-1")
    source = html.A("ETFdb", href=f"https://etfdb.com/etf/{etf}/", target="_blank")
    if not summary or not summary.get("windows"):
        return html.Div([heading, source, " flow data unavailable."], className="mt-4")

    def dollars(value):
        if value is None:
            return "N/A"
        for divisor, suffix in ((1e9, "B"), (1e6, "M"), (1e3, "K"), (1, "")):
            if abs(value) >= divisor or divisor == 1:
                return f"{'-' if value < 0 else ''}${abs(value)/divisor:,.2f}{suffix}"

    cards = []
    for months, row in summary["windows"].items():
        flow, rate = row["flow"], row["rate"]
        color = "#00bc8c" if flow and flow > 0 else "#ff6377" if flow and flow < 0 else "inherit"
        status = row["status"]
        partial = summary.get("partial", {}).get(months)
        comparison = None
        if partial and partial["flow"] is not None:
            rate_text = f" ({partial['rate']:+.2%})" if partial["rate"] is not None else ""
            comparison = html.Div(html.Small(
                f"Partial report window · {partial['start']:%b %d} – {summary['through']:%b %d} · "
                f"{dollars(partial['flow'])}{rate_text} · Beginning AUM {dollars(partial['aum'])}"
            ), className="mt-2 pt-2 border-top")
        rejected = status in ("Missing", "Quarantined")
        if rejected:
            reason = row["reason"].replace("_", " ")
            if row.get("daily_ok") is False or row.get("cumulative_ok") is False:
                reason += " · Failed AUM reconciliation"
        cards.append(dbc.Col(html.Div([
            html.Div([html.Strong(f"Net inflow ({months}M)"),
                      dbc.Badge(status, color="warning" if rejected or status == "Partial" else "secondary",
                                className="ms-2") if status != "Available" else None]),
            html.Div("Unavailable") if rejected else
            html.Div([dollars(flow), html.Small(f"  ({rate:+.2%})" if rate is not None else "")],
                     style={"color": color, "fontSize": "1.5rem", "fontWeight": 600}),
            html.Small(reason) if rejected else
            html.Small(f"{row['start']:%b %d, %Y} – {summary['through']:%b %d, %Y} · Beginning AUM {dollars(row['aum'])}"),
            comparison,
        ], className="border rounded p-3 h-100"), xs=12, md=6))
    evidence, variants = [], []
    if metrics:
        score = metrics.get("score")
        evidence.append(f"Flow score {score:.2f}/10" if score is not None else "Flow score unavailable")
        for key, label in (("levels_score", "Levels only"), ("disjoint_score", "Disjoint months"),
                           ("nested_score", "Nested")):
            if key == variant:
                evidence.append(label)
            elif metrics.get(key) is not None:
                variants.append(f"{label} {metrics[key]:.2f}/10")
        if "reliability" in metrics:
            evidence.extend([f"Reliability {metrics['reliability']:.0%}",
                             f"Contribution {metrics['contribution']:+.4f}"])
        for label, key, unit in (("Prior monthly rate", "prior_pct", "%"), ("Acceleration", "accel_pp", " pp")):
            if metrics.get(key) is not None:
                evidence.append(f"{label} {metrics[key]:.2f}{unit}")
        evidence.extend(filter(None, [metrics["direction"], metrics["change"], metrics["method"]]))
        if not any(w["status"] in ("Missing", "Quarantined") for w in summary["windows"].values()):
            evidence.extend(flag.replace("_", " ") for flag in metrics["flags"])
    through = summary.get("through")
    return html.Div([
        heading,
        html.Div([source, f" through {through:%b %d, %Y}" if through is not None else " · No daily evidence",
                  f" · Report date {summary['report_date']:%b %d, %Y}"]),
        dbc.Row(cards, className="g-2 mt-1"),
        html.Div(" · ".join(evidence), className="mt-2"),
        html.Details([html.Summary("Other flow variants"), " · ".join(variants)]) if variants else None,
        html.Small("Percentages use beginning AUM. Negative values indicate outflows. "
                   "Only verified windows count toward this flow score."),
    ], className="mt-4")


def etf_activity_section(activity_display, etf):
    dollar_cols = {"Total Dollar Volume", "Avg Daily Dollar Volume"}
    percent_cols = PERCENT_POINT_COLUMNS
    columns = []
    for c in activity_display.columns:
        if c in {"Full Quarter Return", "Observed Return", "Original Return", "Original Volume Change"}:
            continue
        col = {"name": "QoQ Avg Daily Volume Change %" if c == "QoQ Volume Change %" else c, "id": c}
        if c in dollar_cols:
            col.update({
                "type": "numeric",
                "format": Format(
                    nully="N/A",
                    precision=0,
                    scheme=Scheme.fixed,
                    group=True,
                    groups=3,
                    group_delimiter=",",
                ).symbol(Symbol.yes).symbol_prefix("$")
            })
        elif c in percent_cols:
            col.update({
                "type": "numeric",
                "format": Format(precision=2, scheme=Scheme.fixed, nully="N/A").symbol(Symbol.yes).symbol_suffix("%")
            })
        elif hasattr(activity_display[c], "dtype") and activity_display[c].dtype.kind in "fiu":
            col.update({
                "type": "numeric",
                "format": Format(
                    precision=0,
                    scheme=Scheme.fixed,
                    group=True,
                    groups=3,
                    group_delimiter=",",
                )
            })
        columns.append(col)

    style_data_conditional = []
    for c in ["QoQ Volume Change %", "Quarter Return %"]:
        if c not in activity_display.columns:
            continue
        style_data_conditional.extend([
            {
                "if": {"filter_query": f"{{{c}}} > 0", "column_id": c},
                "color": "#00c853"
            },
            {
                "if": {"filter_query": f"{{{c}}} < 0", "column_id": c},
                "color": "#ff1744"
            },
        ])

    return html.Div([
        html.Div(
            [
                html.H5(f"{etf} Quarterly ETF Trading Activity", className="mb-0"),
                copy_table_control(table_copy_tsv(
                    activity_display.to_dict("records"),
                    columns,
                    percent_point_columns=PERCENT_POINT_COLUMNS,
                )),
            ],
            className="d-flex justify-content-between align-items-center mb-3",
        ),
        html.Small("AUM turnover uses traded dollars divided by same-day assets. Share turnover uses shares traded divided by same-day outstanding shares. "
                   "Quarterly turnover sums daily rates. Returns cover the dates shown. Partial quarters are excluded from comparisons."),
        dash_table.DataTable(
            id="etf-activity-table",
            columns=columns,
            data=activity_display.astype(object).where(activity_display.notna(), None).to_dict("records"),
            page_size=8,
            style_table={
                "overflowX": "auto",
                "width": "100%",
                "backgroundColor": "rgb(30, 30, 30)"
            },
            style_cell={
                "backgroundColor": "rgb(30, 30, 30)",
                "color": "white",
                "textAlign": "left",
                "padding": "6px",
                "whiteSpace": "normal",
                "height": "auto",
                "border": "1px solid rgb(50, 50, 50)"
            },
            style_header={
                "backgroundColor": "rgb(45, 45, 45)",
                "color": "white",
                "fontWeight": "bold",
                "borderBottom": "2px solid rgb(80, 80, 80)"
            },
            style_data_conditional=style_data_conditional # type: ignore
        )
    ], className="mt-4")


def _point_column(name):
    return {"name": name, "id": name, "type": "numeric",
            "format": Format(precision=4, scheme=Scheme.fixed, sign=Sign.positive, nully="Unavailable")}


def metric_score_details(score_result, previous=None):
    view = selected_score(score_result)
    coverage = view.result["coverage"]
    metrics = view.detail["metrics"]
    if metrics is None:
        return html.Div()
    top_weight = coverage.get("top_ten_weight")
    top_label = "Unavailable" if top_weight is None else f"{top_weight:.2%}"
    if coverage.get("provisional") and top_weight is not None:
        top_label += " (known lower bound; provisional)"
    summary = view.quality
    observed = summary.get("observed_score")
    effective = summary.get("metric_weighted_coverage")
    adjusted = summary.get("adjusted_score")
    summary_text = (
        "Holdings Quality — observed: " + (f"{observed:.2f}/10" if observed is not None else "Unavailable")
        + "; metric-weighted coverage: " + (f"{effective:.2%}" if effective is not None else "Unavailable")
        + "; adjusted: " + (f"{adjusted:.2f}/10" if adjusted is not None else "Unavailable")
    )
    columns = [{"name": name, "id": name} for name in ("Component", "Metric")]
    for name in ("Observed score", "Portfolio coverage", "Adjusted score", "Base allocation", "Effective allocation"):
        percent = name in {"Portfolio coverage", "Base allocation", "Effective allocation"}
        columns.append({"name": name, "id": name, "type": "numeric",
                        "format": Format(precision=2, scheme=Scheme.percentage if percent else Scheme.fixed,
                                         nully="Unavailable")})
    records = metrics.to_dict("records")
    if view.version in EVIDENCE_VERSIONS:
        points = quality_points(view)
        insider = view.model["components"].set_index("Component")["Contribution"].get("Insider Flow", 0.)
        columns.append(_point_column("Score impact (pts)"))
        if previous:
            columns.append(_point_column("Δ vs last load"))
        for row in records:
            name = row["Metric"]
            impact = insider if name == "Insider Flow" else points.get(name, 0.)
            row["Score impact (pts)"] = impact
            if previous:
                prior = previous["points"] if name == "Insider Flow" else previous["quality"]
                row["Δ vs last load"] = impact - prior.get(name, 0.)
    columns.extend({"name": name, "id": name} for name in ("Status", "Notes"))
    return html.Div([
        html.H6("Portfolio evidence by metric", className="mt-4"),
        html.Small("The eight quality impacts add up to Holdings Quality. Insider Flow is a separate component.")
        if view.version in EVIDENCE_VERSIONS else None,
        html.Div(f"Top-ten portfolio weight: {top_label}"),
        html.Div(summary_text, className="mt-2"),
        html.Small("Fixed metric weights include missing metrics with zero evidence. "
                   f"Available metric weight {summary.get('available_metric_weight', 0):.1%}."
                   if view.version in FIXED_V3 else
                   "Metric-weighted coverage combines different sets of holdings. Each metric is adjusted once. Unavailable allocations are redistributed."),
        html.Div(copy_table_control(table_copy_tsv(records, columns)), className="d-flex justify-content-end"),
        dash_table.DataTable(
            id="etf-metric-score-table", columns=columns, data=records,
            style_table={"overflowX": "auto", "width": "100%", "marginTop": "12px"},
            style_cell={"backgroundColor": "rgb(30, 30, 30)", "color": "white", "textAlign": "left",
                        "padding": "6px", "whiteSpace": "normal", "height": "auto", "border": "1px solid rgb(50, 50, 50)"},
            style_header={"backgroundColor": "rgb(45, 45, 45)", "color": "white", "fontWeight": "bold"},
        ),
    ])


def score_comparison(score_result):
    view = selected_score(score_result)
    versions = view.result["versions"]
    cards = []
    rows = []
    labels = {"original_v1": "Original v1", "v1": "Measured v1", "v2": "Experimental v2",
              "v3": "Experimental v3", "v3.1":"Experimental v3.1", "v3.2":"Experimental v3.2",
              STOCK_FLOW:"ETF v3.2.1"}
    for key, result in versions.items():
        score = result["composite"]
        cards.append(dbc.Col([
            html.Strong(labels[key]), html.Div(f"{score:.2f} / 10" if score is not None else "Unavailable"),
            html.Small(f"{result['effective_coverage']:.3%} coverage"),
            dbc.Badge("Review", color="warning", className="ms-2") if result["review"] else None,
            html.Div(f"Observed {result['observed_composite']:.2f} / 10", className="small")
            if key in FIXED_V3 and result["observed_composite"] is not None else None,
            html.Div(f"Attainable {result['attainable_coverage']:.1%} · {result['evidence_state']}",className="small")
            if key in EVIDENCE_VERSIONS else None,
            html.Small("No observed evidence. Model fallbacks only.") if not result["effective_coverage"] and score is not None else None,
        ], xs=12, md=True))
        for component in result["components"].to_dict("records"):
            rows.append({"Version": labels[key], **component})
    fields = ["Version", "Component", "Observed score", "Coefficient", "Reliability", "Contribution", "Notes"]
    columns = [{"name": field, "id": field} for field in fields]
    for col in columns[2:6]:
        percent = col["id"] in ("Coefficient", "Reliability")
        col.update(type="numeric", format=Format(precision=2 if percent else 3, nully="Unavailable",
                                                 scheme=Scheme.percentage if percent else Scheme.fixed))
    checks = []
    if view.version in EVIDENCE_VERSIONS:
        checks.append(html.Div(f"Cutoff {view.detail['cutoff']}"))
        history = view.detail["history"]
        liquidity = view.detail["liquidity"]
        checks.append(html.Div(f"Scored prices · {history['basis']} · "
                               f"{history['observations']} of {history['expected']} sessions"))
        evidence = (liquidity["note"] if view.version in ACTIVITY_VERSIONS else
                    f"{liquidity['volume_reference_n']} volume and {liquidity['spread_reference_n']} spread references")
        checks.append(html.Div(f"Liquidity · {liquidity['reliability']:.0%} reliability · {evidence}"))
        checks.extend(html.Div(f"{key} · {status} · {view.detail['sources'].get(key, {})}")
                      for key, status in view.detail["statuses"].items())
        for m, w in view.detail["flow"]["evidence"]["windows"].items():
            checks.append(html.Div(f"{m}M · published {w['published_ok']} · daily {w['daily_ok']} · "
                                   f"cumulative {w['cumulative_ok']} · residual USD {w['residual_usd']} · "
                                   f"first failure {w['first_failure'] or 'none'}"))
    if view.version in FIXED_V3:
        checks.extend(html.Div(f"{ticker} · {insider['reason']}")
                      for ticker, insider in view.detail["insiders"].items() if insider["reason"])
    return html.Div([
        dbc.Row(cards, className="g-2 my-2"),
        html.Details([html.Summary(f"{view.version} source checks and reconciliation"), *checks]) if checks else None,
        html.Details([
            html.Summary("Compare component contributions"),
            html.Small("Add contributions to 5 to reproduce each score. Coverage measures the observed share of the model."),
            html.Div(copy_table_control(table_copy_tsv(rows, columns)), className="d-flex justify-content-end"),
            dash_table.DataTable(id="etf-version-table", data=rows, columns=columns, style_table={"overflowX": "auto"},
                                 style_cell={"textAlign": "left", "padding": "6px", "backgroundColor": "#1e1e1e",
                                             "whiteSpace": "normal", "color": "white"},
                                 style_header={"fontWeight": "bold", "backgroundColor": "#2d2d2d"}),
        ]),
    ])


def _coverage_panel(view):
    model = view.model
    threshold = view.result["config"]["review_threshold"]
    quality = view.quality
    history = view.detail["history"]
    warnings = list(view.detail["issues"])
    missing = [flag.split("_")[0] for flag in view.detail["liquidity"]["flags"]
               if flag.endswith("_reference_missing")]
    if missing:
        warnings.append("Missing liquidity reference for " + " and ".join(missing))
    if history["rate_fallbacks"]:
        warnings.append(f"Rate fallback for {history['rate_fallbacks']} sessions")
    unknown = sum(status == "vintage_unknown" for status in view.detail["statuses"].values())
    if unknown:
        warnings.append(f"Unknown source vintages ({unknown})")
    unavailable = [part["Component"] for part in model["components"].to_dict("records") if part["Score"] is None]
    if unavailable:
        warnings.insert(0, "Unavailable components · " + ", ".join(unavailable))
    return html.Div([
        html.Div([
            html.Strong(f"Effective coverage {model['effective_coverage']:.3%}"),
            dbc.Badge("Review" if model["review"] else "Sufficient coverage",
                      color="warning" if model["review"] else "success", className="mx-2"),
            f"Threshold {threshold:.0%} · Ideal attainable ceiling {model['attainable_coverage']:.2%}",
        ]),
        html.Strong(model["evidence_state"]) if model["evidence_state"] not in ("Review", "Sufficient coverage") else None,
        html.Div([
            f"Disclosed holdings weight T {quality['constituent_weight']:.2%} · "
            f"Joint quality coverage q {quality['metric_weighted_coverage']:.2%}",
            f" · Completeness q/T {view.completeness:.2%} (diagnostic only)" if view.completeness is not None else None,
        ]),
        html.Small(f"One-year score window · {history['observations']} sessions · "
                   f"{history['start']} to {history['through']} · Window return {history['total_return']:+.2%}"
                   if history["total_return"] is not None else
                   "One-year score window unavailable"),
        html.Div([html.Strong("Watchouts"), html.Ul([html.Li(w) for w in warnings], className="mb-0")],
                 className="small mt-1") if warnings else None,
    ])


def _insider_breakdown(view, stocks):
    rows = insider_rows(view, stocks)
    if not rows:
        return html.Div("Insider Flow requires disclosed holdings with usable fund weights.")
    loaded = sum(r["Rows"] or 0 for r in rows)
    scored = sum(r["Issuer score"] is not None for r in rows)
    summary = f"Insider Flow · {loaded:,} reported transaction rows · {scored} of {len(rows)} issuers scored"
    return html.Details([
        html.Summary(summary),
        html.Small("Weighted reported insider activity over 180 days. The net column sums the two split-adjusted "
                   "weighted share buckets. Purchases and sales are counts of P and S rows only."
                   if view.version == STOCK_FLOW else "Reported activity includes non-derivative rows from the 180-day window. "
                   "Net shares use reported P purchases minus S sales, before verification or split adjustments. "
                   "Verified flows use basis points of shares outstanding for the last and prior 90 days."),
        html.Div(copy_table_control(table_copy_tsv(rows)), className="d-flex justify-content-end"),
        dash_table.DataTable(
            id="insider-coverage-table", data=rows,
            columns=[{"id": key, "name": key, **({"type": "numeric",
                      "format": Format(precision=2, scheme=Scheme.fixed, nully="Unavailable")}
                      if key in ("Issuer score", "Recent bp", "Prior bp") else {})} for key in rows[0]],
            style_table={"overflowX": "auto"},
            style_cell={"backgroundColor": "#1e1e1e", "color": "white", "textAlign": "left",
                        "whiteSpace": "normal", "height": "auto", "padding": "6px"},
            style_header={"backgroundColor": "#2d2d2d", "fontWeight": "bold"},
        ),
    ], className="my-2")


def _score_drivers(view, records, previous, stocks, changes):
    score = view.model["composite"]
    points = {r["Component"]: r["Contribution"] for r in records}
    baseline = view.result["versions"]["v1"]
    reference = previous["composite"] if previous else baseline["composite"]
    label = "last load" if previous else "Measured v1"
    comparison = None
    if score is not None and reference is not None:
        delta = score - reference
        comparison = html.Div([
            html.Strong(f"{delta:+.4f} points vs {label} ({reference:.2f})"),
            " · " + (largest_moves(changes) or "No component changes at displayed precision"),
            html.Div(f"ETF Activity drops out of {view.version} ({changes['ETF Activity']:+.4f} points).",
                     className="small") if not previous and changes.get("ETF Activity") else None,
        ])
    return html.Div([
        html.H6("Score drivers", className="mt-3 mb-1"),
        html.Div("Largest contributions from a neutral 5 · " + (largest_moves(points) or "All neutral"))
        if score is not None else html.Div("No verified coverage. The composite is unavailable."),
        comparison,
        html.A("View insider flow chart", href="#insider-output") if stocks is not None else None,
        _insider_breakdown(view, stocks) if stocks is not None else None,
    ])


def etf_score_section(score_result, *, stocks=None, previous=None):
    view = selected_score(score_result)
    score = view.model["composite"]
    observed = view.model["observed_composite"]
    components = view.model["components"]
    revised = view.version in EVIDENCE_VERSIONS
    records = components.to_dict("records")
    delta_column = "Δ vs last load" if previous else "Δ vs Measured v1"
    if revised:
        notes = component_notes(view)
        baseline = view.result["versions"]["v1"]
        prior = previous["points"] if previous else baseline["components"].set_index("Component")["Contribution"].to_dict()
        changes = {name: -value for name, value in prior.items()}
        for row in records:
            name = row["Component"]
            row["Notes"] = notes[name]
            changes[name] = row["Contribution"] - prior.get(name, 0.)
            row[delta_column] = changes[name] if score is not None else None
    columns = [
        {"name": "Component", "id": "Component"},
        {"name": "Weight", "id": "Weight"},
        {"name": "Score used in composite", "id": "Score", "type": "numeric",
         "format": Format(precision=2, scheme=Scheme.fixed, nully="Unavailable")},
        {"name": "Effective allocation", "id": "Effective allocation", "type": "numeric",
         "format": Format(precision=2, scheme=Scheme.percentage)},
        _point_column("Contribution"),
        *([_point_column(delta_column)] if revised else []),
        {"name": "Notes", "id": "Notes"},
    ]

    return html.Div([
        dbc.Row([
            dbc.Col([
                html.H5("Adjusted composite" if revised else f"ETF Composite Score · {view.version}", className="mb-2"),
                dbc.Badge(f"Provisional · {view.version}", color="warning") if revised else None,
                html.Div([
                    html.Span(f"{score:.2f}" if score is not None else "Unavailable", style={"fontSize": "34px", "fontWeight": "700", "marginRight": "8px"}),
                    html.Span("/ 10" if score is not None else "", style={"fontSize": "18px", "color": "#b8c7d9"}),
                    dbc.Badge(classification(score), color="info", className="ms-3") if score is not None else None,
                    dbc.Badge("Provisional", color="warning", className="ms-2") if not revised and view.result["provisional"] else None,
                ]),
                html.Small(f"Observed {observed:.2f} / 10") if revised and observed is not None else None,
            ], xs=12, md=4),
            dbc.Col(_coverage_panel(view) if revised else [
                html.H6("Watchouts", className="mb-2"),
                html.Ul([html.Li(alert) for alert in view.result["alerts"]], className="mb-0")
            ], xs=12, md=8)
        ], className="align-items-start"),
        _score_drivers(view, records, previous, stocks, changes) if revised else html.Div(),
        score_comparison(view),
        html.Div(
            copy_table_control(table_copy_tsv(records, columns)),
            className="d-flex justify-content-end",
        ),
        dash_table.DataTable(
            id="etf-score-table",
            columns=columns,
            data=records,
            style_table={
                "overflowX": "auto",
                "width": "100%",
                "backgroundColor": "rgb(30, 30, 30)",
                "marginTop": "12px"
            },
            style_cell={
                "backgroundColor": "rgb(30, 30, 30)",
                "color": "white",
                "textAlign": "left",
                "padding": "6px",
                "whiteSpace": "normal",
                "height": "auto",
                "border": "1px solid rgb(50, 50, 50)"
            },
            style_header={
                "backgroundColor": "rgb(45, 45, 45)",
                "color": "white",
                "fontWeight": "bold",
                "borderBottom": "2px solid rgb(80, 80, 80)"
            },
            style_data_conditional=[
                {
                    "if": {"filter_query": "{Score} >= 7", "column_id": "Score"},
                    "color": "#00c853",
                    "fontWeight": "bold"
                },
                {
                    "if": {"filter_query": "{Score} < 5", "column_id": "Score"},
                    "color": "#ff1744",
                    "fontWeight": "bold"
                },
            ] # type: ignore
        ),
        metric_score_details(view, previous),
    ], className="mt-4")


def holdings_chart(df_display, style_rules):
    df_display = df_display.drop(columns=["Portfolio Weight"], errors="ignore")
    columns = [{"name": c, "id": c} for c in df_display.columns]
    for column in columns:
        if column["id"] in {"1Y Return", "3Y Return", "5Y Return"}:
            column.update({"type": "numeric", "format": Format(precision=2, scheme=Scheme.percentage, nully="N/A")})
        if column["id"] in {"Trailing PE", "Forward PE", "Current Price", "Target Price"}:
            column.update({"type": "numeric", "format": Format(precision=2, scheme=Scheme.fixed)})
    # === Bottom full-width dataframe ===
    return dbc.Row([
        dbc.Col(
            html.Div([
                html.Div(
                    copy_table_control(table_copy_tsv(df_display.to_dict("records"))),
                    className="d-flex justify-content-end mb-2",
                ),
                dash_table.DataTable(
                    id='holdings-table',
                    columns=columns,
                    data=df_display.to_dict("records"),
                    page_size=25,
                    style_data_conditional=style_rules,
                    style_table={
                        "overflowX": "auto",
                        "width": "100%",
                        "backgroundColor": "rgb(30, 30, 30)"
                    },
                    style_cell={
                        "backgroundColor": "rgb(30, 30, 30)",
                        "color": "white",
                        "textAlign": "left",
                        "padding": "6px",
                        "whiteSpace": "normal",
                        "height": "auto",
                        "border": "1px solid rgb(50, 50, 50)"
                    },
                    style_header={
                        "backgroundColor": "rgb(45, 45, 45)",
                        "color": "white",
                        "fontWeight": "bold",
                        "borderBottom": "2px solid rgb(80, 80, 80)"
                    }
                ),
            ]),
            width=12
        )
    ], className="mt-4")


def build_columns(df):
    pct_cols = {
        "Shareholder Yield", "FCF Yield", "Momentum (12-1)", "3Y Share Change",
        "Dividend Yield", "Buyback Yield", "Dilution Yield"
    }
    ratio_cols = {"Leverage (D/E)"}
    num_cols   = {"Factor Score"}

    columns = []
    for c in df.columns:
        if c.startswith("s_"):        # drop component score columns
            continue

        col = {"name": c, "id": c}

        if c in pct_cols:
            col["type"]   = "numeric"
            col["format"] = Format(scheme=Scheme.percentage, precision=2)

        elif c in ratio_cols:
            col["type"]   = "numeric"
            col["format"] = Format(precision=2, scheme=Scheme.fixed).symbol(Symbol.yes).symbol_suffix("x")

        elif c in num_cols:
            col["type"]   = "numeric"
            col["format"] = Format(precision=2, scheme=Scheme.fixed)

        columns.append(col)
    return columns


def factor_model_section(factor_display):
    columns = build_columns(factor_display)
    return html.Div([
        html.Div(
            [
                html.H5("Factor Model Exposure (from Quarterly Cash Flows)", className="mb-0"),
                copy_table_control(table_copy_tsv(factor_display.to_dict("records"), columns)),
            ],
            className="d-flex justify-content-between align-items-center mb-3",
        ),
        dash_table.DataTable(
            id='factor-model-table',
            columns=columns,
            data=factor_display.to_dict("records"),
            page_size=25,
            style_table={
                "overflowX": "auto",
                "width": "100%",
                "backgroundColor": "rgb(30, 30, 30)"
            },
            style_cell={
                "backgroundColor": "rgb(30, 30, 30)",
                "color": "white",
                "textAlign": "left",
                "padding": "6px",
                "whiteSpace": "normal",
                "height": "auto",
                "border": "1px solid rgb(50, 50, 50)"
            },
            style_header={
                "backgroundColor": "rgb(45, 45, 45)",
                "color": "white",
                "fontWeight": "bold",
                "borderBottom": "2px solid rgb(80, 80, 80)"
            },
            style_data_conditional=[
                {
                    "if": {"filter_query": '{Signal} = "BUY"', "column_id": "Signal"},
                    "color": "#00c853",
                    "fontWeight": "bold"
                },
                {
                    "if": {"filter_query": '{Signal} = "SELL"', "column_id": "Signal"},
                    "color": "#ff1744",
                    "fontWeight": "bold"
                },
                {
                    "if": {"filter_query": '{Signal} = "HOLD"', "column_id": "Signal"},
                    "color": "#ffd600",
                    "fontWeight": "bold"
                },
                {
                    "if": {"filter_query": "{Factor Score} > 0.15", "column_id": "Factor Score"},
                    "color": "#00c853"
                },
                {
                    "if": {"filter_query": "{Factor Score} < -0.20", "column_id": "Factor Score"},
                    "color": "#ff1744"
                },
            ] # type: ignore
        )
    ], className="mt-4")

def insider_section(bar_fig, version=None):
    return html.Div([
        html.H5("Insider/10% Owner Flows (scraped from SEC)", className="mb-3"),
        html.Small("Click a bar for the transaction history. The chart includes weighted trades from cached "
                   "filings even when the stock is ineligible for scoring.")
        if version in EVIDENCE_VERSIONS else None,
        dbc.Row(dcc.Graph(figure=bar_fig, id="insider-bar-chart"), className="mt-4"),
        html.Div(id="net-shares-output"),
        html.Hr(),
        html.H6(id="time-series-header", className="mb-3"),
        html.A("View SEC Filing",
            id="sec-link",
            target="_blank",   # opens in new tab
            style={"display": "none"},
        ),
        dcc.Loading(
        [html.Div(id="quarter-dropdown-container",
                  children=[
                      dcc.Dropdown(id="quarter-dropdown", clearable=False,
                        style={"width": "180px", "color": "#000"},
        )],
        style={"display": "none"}), # hidden until first click
        dcc.Graph(id="insider-line-chart", style={"display": "none"})],
        type="circle"
        )
    ])
