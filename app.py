# Project: ETF Dashboard (Dash)
# File: app.py

from dash import Dash, dash, dcc, html, Input, Output, dash_table
from dash.dependencies import Input, Output, State
from dash.exceptions import PreventUpdate
import dash_bootstrap_components as dbc
import base64
from dataclasses import replace
import os
import plotly.graph_objs as go
import json
from io import BytesIO, StringIO
from xml.sax.saxutils import escape
from zipfile import ZIP_DEFLATED, ZipFile
import numpy as np
import pandas as pd

from components.ui_layout import etf_activity_section, etf_score_section, factor_model_section, holdings_chart, insider_section, returns_chart, fund_flow_section, report_copy_controls
from components.score_view import selected_score
from components.score_notes import score_snapshot
from data.etf_flows import get_fund_flows
from data.market32 import spy_adjusted_close
from data.measurements import display_growth
from components.clipboard import latest_report_row, table_copy_tsv
from data.scoring import ACTIVITY_VERSIONS, DEFAULT_SCORE_VERSION, EVIDENCE_VERSIONS, STOCK_FLOW, ScoreConfig
from data.insiders32 import collect, supplements
from data.insiders321 import attach_share_notices
from data.sec32 import Documents, now
from data.analytics import known_etf, yahoo_top_ten
from data.snapshots import save_snapshot, supplemental_inputs
from data.prospective import store_capture
from components.tables import build_table_columns_by_ticker, fetch_yoy_financials, get_top_holdings_with_performance
from components.charts import combined_chart, corr_heatmap, create_line_chart, rolling_insider_chart, yoy_compare_bar, generate_quarter_options
from data.analytics import canonical_ticker, compute_etf_score, get_etf_trading_activity, get_expense_ratio, get_top_holdings, get_daily_returns, get_daily_prices, run_factor_model, transactions_to_cumm_ts, validate_and_classify_ticker
from data.insider_data import get_insider_trades, refresh_company_tickers, live_filing_window, load_cik_key, load_saved_trades


app = Dash(__name__, external_stylesheets=[dbc.themes.FLATLY])
server = app.server

DAYS = 180


def dashboard_score_config():
    version = os.getenv("ETF_SCORE_VERSION", DEFAULT_SCORE_VERSION)
    if version == "v3.2":
        app.logger.warning("The v3.2 dashboard slot now uses %s. Use ScoreConfig(version='v3.2') for replay.", STOCK_FLOW)
        version = STOCK_FLOW
    return ScoreConfig(version=version, **json.loads(os.getenv("ETF_SCORE_PARAMETERS", "{}")))


SCORING = dashboard_score_config()


def etf_score_config(use_stock_flow):
    """Select only the two dashboard choices. Preserve pinned historical replays."""
    if SCORING.version in ("v3.1", STOCK_FLOW) and type(use_stock_flow) is bool:
        return replace(SCORING, version=STOCK_FLOW if use_stock_flow else "v3.1")
    return SCORING


def cached_chart_filings(ticker):
    """Read the SEC loader's local cache, including tickers with the same CIK."""
    if not isinstance(ticker, str) or not ticker or os.path.basename(ticker) != ticker:
        return []
    try:
        cik = load_cik_key(ticker)
    except (OSError, ValueError, AttributeError):
        cik = None
    try:
        filings = load_saved_trades(ticker, cik)
        return filings if isinstance(filings, list) else []
    except (OSError, ValueError, TypeError) as exc:
        app.logger.warning("insider_chart_cache_unavailable %s %s", ticker, exc)
        return []


def build_export_dataframe(chart_data: dict, corr_freq: str) -> pd.DataFrame:
    df_returns = pd.read_json(StringIO(chart_data["prices_json"]), orient="split")
    df_holdings = pd.read_json(StringIO(chart_data["holdings_json"]), orient="records")
    df_factors = pd.read_json(StringIO(chart_data["factor_json"]), orient="records")

    tickers = chart_data["tickers"]
    benchmark = chart_data.get("benchmark") or tickers[0]
    source_label = chart_data.get("source_label", "Export")

    corr = df_returns.corr()
    corr_values = {}
    for ticker in tickers:
        if benchmark in corr.columns and ticker in corr.index and ticker != benchmark:
            corr_values[ticker] = corr.loc[ticker, benchmark]
        elif ticker in corr.columns:
            peers = corr.loc[ticker].drop(labels=[ticker], errors="ignore")
            corr_values[ticker] = peers.mean() if not peers.empty else None
        else:
            corr_values[ticker] = None

    holdings_by_ticker = df_holdings.set_index("Ticker").to_dict("index") if "Ticker" in df_holdings.columns else {}
    factors_by_ticker = df_factors.set_index("Ticker").to_dict("index") if "Ticker" in df_factors.columns else {}
    source_fund_holdings = ""
    if "Number of Holdings" in df_holdings.columns:
        fund_holding_counts = df_holdings["Number of Holdings"].dropna()
        if not fund_holding_counts.empty:
            source_fund_holdings = fund_holding_counts.iloc[0]

    fund_data = chart_data.get("etf_scores", {})
    score_columns = ("Composite Score", "Holdings Quality", "Return Trend", "Insider Flow",
                     "ETF Activity", "Expense Ratio Score", "Risk-Adjusted Return")
    rows = []
    for ticker in tickers:
        holding = holdings_by_ticker.get(ticker, {})
        factor = factors_by_ticker.get(ticker, {})
        rows.append({
            "ETF / Theme": source_label,
            "Stock": ticker,
            **({key: fund_data[key] for key in score_columns if key in fund_data} if ticker == benchmark else {}),
            "Weight (%)": holding.get("Weight", ""),
            "Number of Holdings": holding.get("Number of Holdings", source_fund_holdings if ticker == benchmark else ""),
            "Correlation": corr_values.get(ticker),
            "Sector": factor.get("Sector", ""),
            "Factor Score": factor.get("Factor Score", ""),
            "FCF Yield": factor.get("FCF Yield", ""),
            "Shareholder Yield": factor.get("Shareholder Yield", ""),
            "Momentum (12-1)": factor.get("Momentum (12-1)", ""),
            "3Y Share Change": factor.get("3Y Share Change", ""),
            "Leverage (D/E)": factor.get("Leverage (D/E)", ""),
            "1Y Return": holding.get("1Y Return", ""),
            "3Y Return": holding.get("3Y Return", ""),
            "Recent Revenue": holding.get("Recent Revenue", ""),
            "Current Price": holding.get("Current Price", ""),
            "Target Price": holding.get("Target Price", ""),
            "Recommendation": holding.get("Recommendation", ""),
            "Trailing PE": holding.get("Trailing PE", ""),
            "Forward PE": holding.get("Forward PE", ""),
            **({key: value for key, value in fund_data.items()
                if key not in score_columns and key != "Number of Holdings"} if ticker == benchmark else {}),
        })

    return pd.DataFrame(rows)


def excel_column_name(index: int) -> str:
    name = ""
    while index:
        index, remainder = divmod(index - 1, 26)
        name = chr(65 + remainder) + name
    return name


def xlsx_cell(cell_ref: str, value) -> str:
    if value is None or pd.isna(value):
        return f'<c r="{cell_ref}"/>'
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return f'<c r="{cell_ref}"><v>{value}</v></c>'
    return f'<c r="{cell_ref}" t="inlineStr"><is><t>{escape(str(value))}</t></is></c>'


def write_simple_xlsx(buffer: BytesIO, df: pd.DataFrame, sheet_name: str = "Stocks") -> None:
    rows = [list(df.columns)] + df.astype(object).where(pd.notna(df), None).values.tolist()
    sheet_rows = []

    for row_idx, row in enumerate(rows, start=1):
        cells = [
            xlsx_cell(f"{excel_column_name(col_idx)}{row_idx}", value)
            for col_idx, value in enumerate(row, start=1)
        ]
        sheet_rows.append(f'<row r="{row_idx}">{"".join(cells)}</row>')

    widths = []
    for col_idx, column in enumerate(df.columns, start=1):
        values = [column] + df[column].astype(str).replace("nan", "").tolist()
        width = min(max(len(value) for value in values) + 2, 42)
        widths.append(
            f'<col min="{col_idx}" max="{col_idx}" width="{width}" customWidth="1"/>'
        )

    worksheet_xml = f'''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
<cols>{"".join(widths)}</cols>
<sheetData>{"".join(sheet_rows)}</sheetData>
</worksheet>'''

    workbook_xml = f'''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
<sheets><sheet name="{escape(sheet_name)}" sheetId="1" r:id="rId1"/></sheets>
</workbook>'''

    rels_xml = '''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>
</Relationships>'''

    workbook_rels_xml = '''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/>
</Relationships>'''

    content_types_xml = '''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
<Default Extension="xml" ContentType="application/xml"/>
<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>
<Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>
</Types>'''

    with ZipFile(buffer, "w", ZIP_DEFLATED) as archive:
        archive.writestr("[Content_Types].xml", content_types_xml)
        archive.writestr("_rels/.rels", rels_xml)
        archive.writestr("xl/workbook.xml", workbook_xml)
        archive.writestr("xl/_rels/workbook.xml.rels", workbook_rels_xml)
        archive.writestr("xl/worksheets/sheet1.xml", worksheet_xml)


app.layout = dbc.Container([
    html.H2("ETF Dashboard"),

dbc.Row([
    dbc.Col([
        # dbc.InputGroup([
        html.Label("Enter ETF Ticker:"),
        html.Div(
            dbc.Checkbox(id="use-v321", label="Use v3.2.1", value=SCORING.version == STOCK_FLOW,
                         persistence=True, persistence_type="session"),
            className="d-inline-block ms-2" if SCORING.version in ("v3.1", STOCK_FLOW) else "d-none",
            title="Use stock-weighted Insider Flow and ETF activity Liquidity. Clear for v3.1.",
        ),
        dbc.Input(id="etf-input", placeholder="Enter ETF (e.g., VOO)", type="text", value="")
            # dbc.Button("Load Data", id="load-button", n_clicks=0,
            #            style={"backgroundColor": "#111", "color": "#8cb4ff"})
    ],
        width=3
    ),
    dbc.Col([
        html.Label("Stock List (comma separated):"),
        dbc.Input(id="stock-list-input", placeholder="AAPL, MSFT, GOOGL", type="text", value="")
    ], width=6),
    dbc.Col([
        dbc.Button("Load Data", id="load-button", n_clicks=0,
                   style={"backgroundColor": "#111", "color": "#8cb4ff", "marginTop": "24px"}),
        dbc.Button(
            "Export Excel",
            id="export-excel-button",
            n_clicks=0,
            color="success",
            disabled=True,
            style={"marginTop": "24px", "marginLeft": "8px"}
        ),
        dcc.Download(id="excel-download")
    ], width=3)
], className="mt-4"),
    dbc.Row([
        dbc.Col([
            html.Label("Select Time Period:"),
            dcc.Dropdown(
                id='time-period',
                options=[
                    {"label": "1Y", "value": "1Y"},
                    {"label": "3Y", "value": "3Y"},
                    {"label": "5Y", "value": "5Y"},
                    {"label": "7Y", "value": "7Y"},
                    {"label": "10Y", "value": "10Y"},
                ],
                value='1Y',
                clearable=False,
                disabled=True
            )
        ], width=3),
    dbc.Col([
        html.Label("Return Aggregation Method:"),
        dcc.Dropdown(
            id="cum-method",
            options=[
                {"label": "Cum Sum", "value": "cumsum"},
                {"label": "Cum Product", "value": "cumprod"},
                ],
                value="cumprod",
                clearable=False,
                disabled=True
            )
        ], width=3),
        dbc.Col([
            html.Label("Correlation Frequency:"),
            dcc.Dropdown(
                id="corr-frequency-dropdown",
                options=[
                    {"label": "Daily", "value": "Daily"},
                    {"label": "Weekly", "value": "Weekly"},
                    {"label": "Monthly", "value": "Monthly"},
                ],
                value="Daily",
                clearable=False,
                style={"marginBottom": "10px"},
                disabled=True
            )
        ], width=6)
    ], className="mt-4"),

    html.Hr(),
    dcc.Store(id="ui-state"),
    dcc.Store(id="holdings-store"),
    dcc.Store(id="chart-data-store"),
    dcc.Loading(
        id="loading", type="circle",
        children=[html.Div(id='combined-chart-output'),
                  html.Div(id="financial-compare-section"),
                  html.Div(id="factor-model-output"),
                  ]
    ),
    dcc.Loading(html.Div(id="insider-output"), type="circle"),
], fluid=True)


@app.callback(
    Output('combined-chart-output', 'children'),
    Output('insider-output', 'children'),
    Output('ui-state', 'data'),
    Output('holdings-store', 'data'),
    Output('factor-model-output', 'children'),
    Output('chart-data-store', 'data'),
    Input('load-button', 'n_clicks'),
    State('etf-input', 'value'),
    State("stock-list-input", "value"),
    Input('time-period', 'value'),
    Input('cum-method', 'value'),
    Input('corr-frequency-dropdown','value'),
    State('ui-state', 'data'),
    State('use-v321', 'value'),
    prevent_initial_call=True
)

def update_chart(n_clicks, etf, stock_list, period, cum_method, corr_freq, ui_state=None, use_v321=None):

    if n_clicks is None or n_clicks == 0:
        raise PreventUpdate

    etf = (etf or "").strip().upper()
    stock_list = (stock_list or "").strip()

    # ❌ neither provided
    if not etf and not stock_list:
        return dbc.Alert(
            "Please enter either an ETF ticker OR a list of stocks.",
            color="danger"
        ), {
            "inputs_disabled": True
        }, None, None, None, None

    # ❌ both provided
    if etf and stock_list:
        return dbc.Alert(
            "Please enter only ONE input: ETF OR Stock List (not both).",
            color="danger"
        ), {
            "inputs_disabled": True
        }, None, None, None, None

    try:
        scoring = etf_score_config(use_v321 if etf else False)
    except ValueError:
        return (dbc.Alert("The current ETF_SCORE_PARAMETERS conflict with v3.2.1. "
                          "Clear Use v3.2.1 or restart with the standard parameters.", color="warning"),
                None, {"inputs_disabled": False}, None, None, None)
    revised = bool(etf) and scoring.version in ACTIVITY_VERSIONS
    flows, disclosure, sec32, stamps = None, None, {}, {}
    # ✅ ETF or stocks are provided
    if etf:
        if not validate_and_classify_ticker(etf)[1] and not (revised and known_etf(etf)):
            return dbc.Alert(
                f"The ticker '{etf}' is not a valid ETF. Please check the ticker and try again.",
                color="danger"
            ), {
            "inputs_disabled": True
        }, None, None, None, None
        try:
            if revised:
                disclosure = yahoo_top_ten(etf)
                stamps["holdings"] = {"retrieved": now(), "source": "Yahoo"}
                holdings = [canonical_ticker(t) for t in disclosure.index]
            else:
                holdings = get_top_holdings(etf)
        except Exception as exc:
            app.logger.warning("holdings_unavailable %s %s", etf, exc)
            holdings = []
        if revised:
            try:
                flows = get_fund_flows(etf)
            except Exception as exc:
                app.logger.warning("daily_flows_unavailable %s %s", etf, exc)
            etf_activity_display = get_etf_trading_activity(etf, activity32=True, daily=(flows or {}).get("_daily31"))
            stamps["volume"] = getattr(etf_activity_display.attrs.get("market32"), "attrs", {}).get("source32", {})
        else:
            etf_activity_display = get_etf_trading_activity(etf)
        market = etf_activity_display.attrs.get("market32")
        if scoring.version in EVIDENCE_VERSIONS and market is not None and not market.empty:
            try:
                etf_activity_display.attrs["spy_close"] = (
                    market["Adj Close"] if etf == "SPY" else spy_adjusted_close(market.index.max()))
            except Exception as exc:
                app.logger.warning("spy_comparison_unavailable %s", exc)
        etf_activity_output = (
            dbc.Alert(f"Could not load ETF trading activity for {etf}.", color="warning")
            if etf_activity_display.empty
            else etf_activity_section(etf_activity_display, etf)
        )
        tickers = [etf] + holdings        
        source_label = etf
    else:
        etf_activity_output = None
        holdings = []
        for t in stock_list.split(","):
            stock = t.strip().upper()
            if not stock:
                continue
            if not validate_and_classify_ticker(stock)[0]:
                return dbc.Alert(
                    f"The ticker '{stock}' is not a valid stock ticker. Please check the ticker and try again.",
                    color="danger"
                ), {"inputs_disabled": True}, None, None, None, None
            holdings.append(canonical_ticker(stock))
        tickers = holdings
        source_label = "Custom Stock List"

    if tickers is None:
        return dbc.Alert(
            f"Error loading holdings. Please check the etf/tickers and try again.",
            color="danger"
        ), {
            "inputs_disabled": True
        }, None, None, None, None

    try:
        df_returns, ret_warnings = get_daily_returns(tickers, period)
    except Exception as exc:
        if not revised:
            raise
        app.logger.warning("returns_unavailable %s %s", etf, exc)
        df_returns, ret_warnings = pd.DataFrame(), ["Price history unavailable."]
    stamps["prices"] = {"retrieved": now()}
    fees = df_returns.attrs.get("fees", {}).get(etf, {})
    expense_ratio = fees.get("total")
    if etf and expense_ratio is None:
        expense_ratio = get_expense_ratio(etf)
    stamps["fees"] = {"retrieved": now()}
    ret_warnings = [dbc.Alert(warn, color="primary") for warn in ret_warnings] # type: ignore

    fig_line = combined_chart(df_returns, tickers, agg_method=cum_method) # type: ignore

    try:
        df_prices = get_daily_prices(tickers, period, corr_freq)
    except Exception as exc:
        if not revised:
            raise
        app.logger.warning("correlation_unavailable %s %s", etf, exc)
        df_prices = pd.DataFrame(columns=tickers, dtype=float)

    fig_corr = corr_heatmap(df_prices, corr_freq)

    try:
        if revised and (disclosure is None or disclosure.empty):
            raise ValueError("missing_yahoo_holdings")
        options = {"yahoo_holdings": disclosure} if revised else {}
        df_display, style_rules = get_top_holdings_with_performance(etf, tickers, **options)
    except Exception as exc:
        app.logger.warning("holding_metrics_unavailable %s %s", etf, exc)
        df_display, style_rules = pd.DataFrame(columns=["Ticker", "Portfolio Weight", "Total Shares"]), []
        if revised and disclosure is not None:
            df_display = pd.DataFrame({"Ticker": holdings, "Portfolio Weight": disclosure["Holding Percent"].values,
                                       "Total Shares": None})
    outstanding_shares = { row['Ticker']: row['Total Shares'] for _,row in df_display.iterrows()}

    factor_display = run_factor_model(tickers)
    stamps["fundamentals"] = {"retrieved": now()}
    df_display = df_display.drop(columns=["Total Shares"])
    stocks = {}
    chart_stocks = {}
    # SEC throttles bursts aggressively, so insider requests must stay serialized.
    warnings = []
    try:
        ready = bool(holdings and refresh_company_tickers())
    except Exception as exc:
        app.logger.warning("issuer_directory_unavailable %s", exc)
        ready = False
    if holdings and not ready:
        warnings.append(dbc.Alert("SEC directory unavailable. Insider coverage excluded.", color="warning"))
    for tick in holdings:
        trades = None
        if ready:
            try:
                if revised:
                    store = Documents()
                    try:
                        cik = load_cik_key(tick)
                    except ValueError:
                        cik = None
                    sec32[tick] = collect(tick, cik, pd.Timestamp.now(tz="America/New_York").date(), store)
                    if any(canonical_ticker(raw) == tick and raw != tick for raw in disclosure.index):
                        sec32[tick]["failures"].append({"reason": "ambiguous_security"})
                    if scoring.version == STOCK_FLOW and not scoring.legacy_activity:
                        attach_share_notices(sec32[tick], factor_display.attrs.get("sources31", {}).get(tick), store)
                    # Reuse this request's index for the existing long-history chart.
                    if store.submissions is not None:
                        _, trades = get_insider_trades(tick, submissions=store.submissions)
                else:
                    _, trades = get_insider_trades(tick)
            except Exception as exc:
                app.logger.warning("issuer_filings_unavailable %s %s", tick, exc)

        # Keep usable activity on the chart even if an incomplete fetch excludes the issuer from scoring.
        error = next((str(t.get("ERROR")) if isinstance(t, dict) else "Invalid filing"
                      for t in trades or [] if not isinstance(t, dict) or "ERROR" in t), None)
        if trades is not None and error is None:
            stocks[tick] = trades
            chart_stocks[tick] = trades
            if not trades:
                warnings.append(dbc.Alert(f"No Form 4 filings returned for {tick}", color="primary"))
            elif any(trade.get("stale") for trade in trades):
                warnings.append(dbc.Alert(f"Cached trades for {tick} are excluded from scoring.", color="warning"))
            continue

        if ready:
            stocks[tick] = None
        available = [t for t in trades or [] if isinstance(t, dict) and "ERROR" not in t]
        chart_stocks[tick] = available or cached_chart_filings(tick)
        if chart_stocks[tick]:
            source = "partial" if available else "cached"
            warning_text = f"{tick} uses {source} filings for the chart only."
            if not revised:
                warning_text += " Insider scoring excluded."
        elif not ready:
            continue
        elif scoring.version == STOCK_FLOW and sec32.get(tick, {}).get("complete"):
            warning_text = f"Chart history unavailable for {tick}. The score uses separate SEC filings."
        elif not error:
            warning_text = f"Insider data unavailable for {tick}"
        elif "not found in company_tickers.json" in error:
            warning_text = f"Insider Flow not applicable for {tick}: not SEC-covered."
        elif "Too many requests" in error or "timed out" in error:
            warning_text = f"Insider Flow temporarily unavailable for {tick}. SEC request did not complete."
        else:
            warning_text = f"Error loading insider trades for {tick}: {error}"
        warnings.append(dbc.Alert(warning_text, color="warning"))

    bar_fig = rolling_insider_chart(chart_stocks, outstanding_shares, DAYS)
    if not revised:
        flows = get_fund_flows(etf) if etf else None
    report_date = pd.Timestamp.now(tz="America/New_York").date()
    extra = {}
    if etf:
        try:
            extra = supplemental_inputs(etf, etf_activity_display, report_date,
                                        **({"activity32": True} if revised else {}))
        except (OSError, ValueError, KeyError, AttributeError) as exc:
            app.logger.warning("supplement_unavailable %s", exc)
            warnings.append(dbc.Alert("Optional market data files could not be used. Check rates, liquidity and trade venues.", color="warning"))
    supplemental_rows = []
    if revised and os.getenv("ETF_TRADE_VENUES"):
        try:
            supplemental_rows = pd.read_csv(os.environ["ETF_TRADE_VENUES"], dtype=str).to_dict("records")
        except (ValueError, OSError):
            warnings.append(dbc.Alert("Trade venue evidence unavailable.", color="warning"))
    collected=pd.Timestamp.now(tz="America/New_York").isoformat()
    daily31 = flows.get("_daily31") if flows else None
    evidence31={"cutoff":collected,"daily":daily31,"issuers":factor_display.attrs.get("sources31",{}),
                "sources":{key:{"retrieved":collected} for key in
                           ("holdings","prices","fees","flows","fundamentals","filings","volume")}}
    if os.getenv("ETF_FILING_WINDOWS"):
        try:
            with open(os.environ["ETF_FILING_WINDOWS"],encoding="utf-8") as stream:
                windows=json.load(stream)
            if not isinstance(windows,dict) or any(not isinstance(w,dict) for w in windows.values()):
                raise ValueError("invalid_window_metadata")
            if revised:
                for name, metadata in windows.items():
                    if name in sec32 and isinstance(metadata.get("rows"), list):
                        supplemental_rows.extend(metadata["rows"])
            else:
                evidence31["filing_windows"]=windows
        except (ValueError,OSError):
            warnings.append(dbc.Alert("Filing window metadata unavailable. Check ETF_FILING_WINDOWS.",color="warning"))
    elif etf:
        windows, indexed = {}, {}
        for ticker, filings in stocks.items():
            proof = live_filing_window(ticker, filings, evidence31["issuers"].get(ticker, {}), report_date, DAYS)
            if proof is not None:
                windows[ticker], indexed[ticker] = proof
        if windows:
            evidence31.update(filing_windows=windows, indexed_filings={**stocks, **indexed})
    if revised:
        collected = pd.Timestamp.now(tz="America/New_York").isoformat()
        report_date = pd.Timestamp(collected).date()
        evidence31["cutoff"] = collected
        if daily31 is not None:
            stamps["flows"] = daily31.attrs.get("source32", {})
        stamps["filings"] = {"retrieved": max((s["retrieved"] for w in sec32.values()
                                              for s in w["index"] + [f["source"] for f in w["records"]]), default=None)}
        evidence31.update(sec32=sec32, overrides32=supplements(sec32, supplemental_rows, collected),
                          market32=etf_activity_display.attrs.get("market32"), sources=stamps)
    score_result = compute_etf_score(
        source_label,
        df_display,
        factor_display,
        df_returns,
        etf_activity_display if etf else pd.DataFrame(),
        expense_ratio,
        stocks,
        outstanding_shares,
        DAYS,
        fetch_yoy_financials,
        as_of=report_date, period=period, flows=flows, config=scoring, fee_details=fees,
        custom_list=not etf, evidence31=evidence31, **extra,
    )
    if etf and os.getenv("ETF_SNAPSHOT_DIR"):
        try:
            save_snapshot(os.environ["ETF_SNAPSHOT_DIR"], etf, score_result)
            store_capture(os.environ["ETF_SNAPSHOT_DIR"],etf,score_result,
                          {"holdings":df_display,"factors":factor_display,"prices":df_returns,
                           "activity":etf_activity_display,"flows":daily31,"fee":fees,"filings":stocks,
                           "shares":outstanding_shares,"evidence31":evidence31,**extra},[etf])
        except (ValueError, OSError, TypeError) as exc:
            app.logger.warning("snapshot_failed %s", exc)
            warnings.append(dbc.Alert("Could not save the dated score snapshot.", color="warning"))
    view = selected_score(score_result, flows)
    next_state = {"inputs_disabled": False}
    previous = None
    if etf and view.version in EVIDENCE_VERSIONS:
        current = score_snapshot(view, etf)
        prior = (ui_state or {}).get("score", {})
        if (prior.get("ticker") == etf and prior.get("config") == current["config"]
                and prior.get("composite") is not None and current["composite"] is not None):
            previous = prior
        next_state["score"] = current
    score_output = etf_score_section(view, stocks=stocks, previous=previous)
    flow_output = report_controls = None
    report = {}
    if etf:
        flow_output = fund_flow_section(etf, view)
        report = latest_report_row(etf_activity_display, flows, view, df_display,
                                   etf=etf, expense_ratio=expense_ratio)
        report_controls = report_copy_controls(report, view.flows.get("through"))
    chart_data = {
        "etf_scores": report,
        "tickers": tickers,
        "benchmark": etf or tickers[0],
        "source_label": source_label,
        "prices_json": df_prices.to_json(date_format="iso", orient="split", double_precision=15),
        "holdings_json": df_display.to_json(orient="records", double_precision=15),
        "factor_json": factor_display.to_json(orient="records", double_precision=15),
    }

    return html.Div([
        report_controls,
        score_output,
        flow_output,
        html.Hr(),
        etf_activity_output,
        html.Hr() if etf_activity_output else None,
        returns_chart(fig_line, fig_corr),
    html.Div(ret_warnings, className="mt-4"),
    html.Hr(),
    holdings_chart(df_display, style_rules),
    ]), html.Div([
        html.Hr(),
        insider_section(bar_fig, version=view.version),
        html.Div(warnings, className="mt-4"),
    ]), next_state, holdings, factor_model_section(factor_display), chart_data


def as_plotly_list(values) -> list:
    if values is None:
        return []
    if isinstance(values, dict):
        if "bdata" in values and "dtype" in values:
            try:
                decoded = base64.b64decode(values["bdata"])
                return np.frombuffer(decoded, dtype=np.dtype(values["dtype"])).tolist()
            except Exception:
                return []
        try:
            return [values[key] for key in sorted(values, key=lambda k: int(k))]
        except (TypeError, ValueError):
            return list(values.values())
    return list(values)


def as_float(value) -> float:
    if isinstance(value, dict):
        decoded = as_plotly_list(value)
        value = decoded[0] if decoded else 0
    return float(value or 0)


def get_clicked_insider_shares(clickData, bar_figure) -> tuple[str, tuple[float, float]]:
    if not clickData or not clickData.get("points"):
        raise PreventUpdate

    ticker = clickData["points"][0]["x"]
    shares = [0.0, 0.0]

    for trace_idx, trace in enumerate((bar_figure or {}).get("data", [])[:2]):
        x_values = as_plotly_list(trace.get("x", []))
        y_values = as_plotly_list(trace.get("y", []))
        try:
            point_idx = x_values.index(ticker)
        except ValueError:
            continue
        if point_idx < len(y_values):
            shares[trace_idx] = as_float(y_values[point_idx])

    if not any(shares):
        for idx, point in enumerate(clickData.get("points", [])[:2]):
            shares[idx] = as_float(point.get("y"))

    return ticker, (shares[0], shares[1])


@app.callback(
    Output("insider-line-chart", "figure"),
    Output("insider-line-chart", "style"),
    Output("net-shares-output", "children"),
    Output("quarter-dropdown-container", "style"),
    Output("quarter-dropdown", "options"),
    Output("quarter-dropdown", "value"),
    Output("time-series-header", "children"),
    Input("insider-bar-chart", "clickData"),
    State("insider-bar-chart", "figure"),
    prevent_initial_call=True,
)

def on_bar_click(clickData, bar_figure):

    if clickData is None:
        raise PreventUpdate
    
    ticker, both_shares = get_clicked_insider_shares(clickData, bar_figure)
    net_shares = both_shares[0] + both_shares[1]

    net_shares_stmt = dbc.Alert([f"{ticker} · Net weighted shares over {DAYS} days · {both_shares[0]:,.2f} + ({both_shares[1]:,.2f}) = ",
                                 html.B(f"{net_shares:,.2f}")], color="dark", style={"backgroundColor": "#222", "color": "white"},
                                 dismissable=True) #

    ts, dots, q_ends = transactions_to_cumm_ts(cached_chart_filings(ticker), net_shares)
    if ts.empty:
        return (go.Figure(), {"display": "none"}, net_shares_stmt, {"display": "none"},
                [], None, f"No cached transaction history available for {ticker}.")
    options = generate_quarter_options(ts["date"].min().strftime("%m/%d/%Y"))
    default_val = options[0]["value"]
    line_fig = create_line_chart(ticker, ts, dots, q_ends)

    return line_fig, {"display": "block"}, net_shares_stmt, {"display": "block"}, options, default_val, f"{ticker} Insider Time Series"

@app.callback(
    Output("insider-line-chart", "figure", allow_duplicate=True),
    Input("quarter-dropdown", "value"),
    State("insider-bar-chart", "clickData"),
    State("insider-bar-chart", "figure"),
    prevent_initial_call=True,
)
def on_quarter_change(quarter_start, clickData, bar_figure):
    if clickData is None or quarter_start is None:
        raise PreventUpdate

    ticker, both_shares = get_clicked_insider_shares(clickData, bar_figure)
    net_shares  = both_shares[0] + both_shares[1]

    ts, dots, q_ends = transactions_to_cumm_ts(cached_chart_filings(ticker), net_shares, start_date=quarter_start)
    if ts.empty:
        raise PreventUpdate

    return create_line_chart(ticker, ts, dots, q_ends)

@app.callback(
    Output("sec-link", "href"),
    Output("sec-link", "style"),
    Input("insider-line-chart", "clickData"),
    prevent_initial_call=True,
)
def open_sec_filing(clickData):
    points = (clickData or {}).get("points")
    data = points and points[0].get("customdata")
    if not data or len(data) < 6 or not data[5]:
        raise PreventUpdate
    return data[5], {"display": "block"}


@app.callback(
    Output("excel-download", "data"),
    Input("export-excel-button", "n_clicks"),
    State("chart-data-store", "data"),
    State("corr-frequency-dropdown", "value"),
    prevent_initial_call=True
)
def export_excel(n_clicks, chart_data, corr_freq):
    if not n_clicks or not chart_data:
        raise PreventUpdate

    export_df = build_export_dataframe(chart_data, corr_freq)
    source_label = chart_data.get("source_label", "export").replace(" ", "_")
    filename = f"{source_label}_stock_export.xlsx"

    def write_excel(buffer):
        write_simple_xlsx(buffer, export_df)

    return dcc.send_bytes(write_excel, filename)


@app.callback(
    Output("time-period", "disabled"),
    Output("cum-method", "disabled"),
    Output("corr-frequency-dropdown", "disabled"),
    Input("ui-state", "data"),
    prevent_initial_call=True
)
def toggle_inputs(ui_state):
    if not ui_state:
        return True, True, True

    disabled = ui_state.get("inputs_disabled", False)
    return disabled, disabled, disabled


@app.callback(
    Output("export-excel-button", "disabled"),
    Input("chart-data-store", "data"),
    Input("ui-state", "data"),
    prevent_initial_call=True
)
def toggle_export_button(chart_data, ui_state):
    if not chart_data or (ui_state and ui_state.get("inputs_disabled", False)):
        return True
    return False

@app.callback(
    Output("financial-compare-section", "children"),
    Input("holdings-store", "data"),
    prevent_initial_call=True
)
def render_compare_dropdowns(holdings):

    if not holdings:
        raise PreventUpdate

    options = [{"label": t, "value": t} for t in holdings]

    return dbc.Card(
        dbc.CardBody([

            html.H5("Compare Financial Growth", className="mb-3"),

            dbc.Row([
                dbc.Col([
                    html.Label("Stock A"),
                    dcc.Dropdown(
                        id="stock-a",
                        options=options, # type: ignore
                        value=holdings[0],
                        clearable=False
                    )
                ], width=3),

                dbc.Col([
                    html.Label("Stock B"),
                    dcc.Dropdown(
                        id="stock-b",
                        options=options, # type: ignore
                        value=holdings[1] if len(holdings) > 1 else holdings[0],
                        clearable=False
                    )
                ], width=3),
            ], className="mt-4"),

            dcc.Graph(id="financial-compare-bar"),
            html.Div(
                [
                    html.Span("Copy TSV", className="me-1"),
                    dcc.Clipboard(
                        id="financial-compare-copy",
                        title="Copy table with percentages as decimals",
                        style={"display": "inline-block", "fontSize": 18, "verticalAlign": "middle"},
                    ),
                ],
                className="d-flex justify-content-end align-items-center mb-2",
                style={"color": "#b8c7d9", "fontSize": "13px"},
            ),
            dash_table.DataTable(id="financial-compare-table",
            merge_duplicate_headers=True, # type: ignore
            style_table={"overflowX": "auto"},
            style_header={"backgroundColor": "#000", "textAlign": "center"},
            style_cell={"backgroundColor": "#000", "textAlign": "center"},
        )],
        style={
            "backgroundColor": "#000000"
        }),
        className="mt-4",
        style={
            "backgroundColor": "#000000",
            "border": "1px solid #222"
        }
    )

@app.callback(
    Output("financial-compare-bar", "figure"),
    Output("financial-compare-table", "data"),
    Output("financial-compare-table", "columns"),
    Output("financial-compare-table", "style_data_conditional"),
    Output("financial-compare-table", "style_header_conditional"),
    Input("stock-a", "value"),
    Input("stock-b", "value"),
)
def update_financial_compare(stock_a, stock_b):

    if not stock_a or not stock_b:
        return go.Figure(), [], [], [], []

    df_a = display_growth(fetch_yoy_financials(stock_a))
    df_b = display_growth(fetch_yoy_financials(stock_b))

    fig = yoy_compare_bar(stock_a, stock_b, df_a, df_b)
    if not fig.data:
        return fig, [], [], [], []
    table_df = build_table_columns_by_ticker(stock_a, stock_b, df_a, df_b)

    # Flatten columns for DataTable IDs
    flat_columns = ["_".join(col) for col in table_df.columns] # type: ignore
    table_df_flat = table_df.copy()
    table_df_flat.columns = flat_columns

    # Reset index so metric becomes a column
    table_df_flat = table_df_flat.reset_index()
    table_df_flat = table_df_flat.rename(columns={"index": "Metric"})

    # Build column definitions
    columns = [
        {"name": ["", "Metric"], "id": "Metric"}
    ]

    columns += [
        {"name": list(col), "id": "_".join(col)}
        for col in table_df.columns # type: ignore
    ]

    data = table_df_flat.astype(object).where(table_df_flat.notna(), None).to_dict("records")

    # --- Dynamic Color Matching From Bar Chart ---
    # Extract ticker -> color from Plotly traces
    color_map = {
        trace.name: trace.marker.color # type: ignore
        for trace in fig.data
    }
    # Build mapping from ticker to column IDs
    ticker_to_cols = {ticker: [] for ticker in color_map.keys()}

    for col in table_df_flat.columns: # type: ignore
        for ticker in color_map.keys():
            if col.startswith(ticker + "_"):
                ticker_to_cols[ticker].append(col)

    style_data_conditional = []
    style_header_conditional = []

    for ticker, cols in ticker_to_cols.items():
        color = color_map[ticker]
        # Data cells
        for c in cols:
        # Bold Total columns
            if c.endswith("_Total"):
                style_data_conditional.append({
                    "if": {"column_id": c},
                    "color": color,
                    "fontWeight": "bold"   # combine fontWeight and color in one rule
                })
            else:
                style_data_conditional.append({
                    "if": {"column_id": c},
                    "color": color
                })

        # Column headers
        for c in cols:
            style_header_conditional.append({
                "if": {"column_id": c},
                "color": color,
                "fontWeight": "700"
            })

    style_header_conditional.append({
        "if": {"header_index": 0},
        "fontWeight": "bold",
        "fontSize": "16px",
    })
    style_data_conditional.insert(0, {
    "if": {"column_id": "Metric"},
        "color": "#ffffff"
    })
    style_header_conditional.insert(0, {
        "if": {"column_id": "Metric"},
        "color": "#ffffff",
        "fontWeight": "bold"
    })

    return fig, data, columns, style_data_conditional, style_header_conditional


@app.callback(
    Output("financial-compare-copy", "content"),
    Input("financial-compare-copy", "n_clicks"),
    State("financial-compare-table", "data"),
    State("financial-compare-table", "columns"),
    prevent_initial_call=True,
)
def copy_financial_compare_table(_, data, columns):
    if not data or not columns:
        raise PreventUpdate

    labels = []
    for column in columns:
        name = column.get("name") or column.get("id", "")
        labels.append(" ".join(str(part) for part in name if part) if isinstance(name, list) else str(name))
    percent_point_columns = {label for label in labels if label != "Metric"}
    return table_copy_tsv(data, columns, percent_point_columns=percent_point_columns)


# cloudflared tunnel --url http://localhost:8050
if __name__ == '__main__':
    app.run(
        host="127.0.0.1",
        port=8050,
        debug=False,
        use_reloader=False,
    )
