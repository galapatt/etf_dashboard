import dash_bootstrap_components as dbc
from dash import dcc, html, dash_table
from dash.dash_table.Format import Format, Scheme, Symbol

def returns_chart(fig_line, fig_corr):
    return dbc.Row([
        dbc.Col([dcc.Graph(figure=fig_line)], width=6),
        dbc.Col([dcc.Graph(figure=fig_corr)], width=6),
    ], className="mt-4")


def etf_activity_section(activity_display, etf):
    dollar_cols = {"Total Dollar Volume", "Avg Daily Dollar Volume"}
    percent_cols = {
        "Volume % Current Shares Out",
        "Avg Daily Volume % Current Shares Out",
        "QoQ Volume Change %",
        "Quarter Return %",
    }
    columns = []
    for c in activity_display.columns:
        col = {"name": c, "id": c}
        if c in dollar_cols:
            col.update({
                "type": "numeric",
                "format": Format(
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
                "format": Format(precision=2, scheme=Scheme.fixed).symbol(Symbol.yes).symbol_suffix("%")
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
        html.H5(f"{etf} Quarterly ETF Trading Activity", className="mb-3"),
        dash_table.DataTable(
            id="etf-activity-table",
            columns=columns,
            data=activity_display.to_dict("records"),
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


def etf_score_section(score_result):
    score = score_result["score"]
    label = score_result["label"]
    components = score_result["components"]
    alerts = score_result["alerts"]

    return html.Div([
        dbc.Row([
            dbc.Col([
                html.H5("ETF Composite Score", className="mb-2"),
                html.Div([
                    html.Span(f"{score:.1f}", style={"fontSize": "34px", "fontWeight": "700", "marginRight": "8px"}),
                    html.Span("/ 10", style={"fontSize": "18px", "color": "#b8c7d9"}),
                    dbc.Badge(label, color="info", className="ms-3")
                ]),
            ], width=3),
            dbc.Col([
                html.H6("Watchouts", className="mb-2"),
                html.Ul([html.Li(alert) for alert in alerts], className="mb-0")
            ], width=9)
        ], className="align-items-start"),
        dash_table.DataTable(
            id="etf-score-table",
            columns=[
                {"name": "Component", "id": "Component"},
                {"name": "Weight", "id": "Weight"},
                {"name": "Score", "id": "Score", "type": "numeric", "format": Format(precision=1, scheme=Scheme.fixed)},
                {"name": "Notes", "id": "Notes"},
            ],
            data=components.to_dict("records"),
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
        )
    ], className="mt-4")


def holdings_chart(df_display, style_rules):
    # === Bottom full-width dataframe ===
    return dbc.Row([
        dbc.Col(
            dash_table.DataTable(
                id='holdings-table',
                columns=[{"name": c, "id": c} for c in df_display.columns],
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
    return html.Div([
        html.H5("Factor Model Exposure (from Quarterly Cash Flows)", className="mb-3"),
        dash_table.DataTable(
            id='factor-model-table',
            columns=build_columns(factor_display),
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

def insider_section(bar_fig):
    return html.Div([
        html.H5("Insider/10% Owner Flows (scraped from SEC)", className="mb-3"),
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
