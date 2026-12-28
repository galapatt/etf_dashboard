# ETF Dashboard

## Overview
A dashboard application for tracking and analyzing Exchange Traded Funds (ETFs).

## Getting Started

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Installation
```bash
git clone https://github.com/galapatt/etf_dashboard.git
cd etf_dashboard
pip install -r requirements.txt
```

### Usage

Start Dash from the repository root in PowerShell. To restart after changing the score version, stop the running server with Ctrl+C and run the command again.

```powershell
.\venv\Scripts\python.exe app.py
```

Open http://127.0.0.1:8050/ and load the ETF again.

## Features
- Real-time ETF price tracking
- Portfolio analysis
- Performance metrics
- Data visualization

## Documentation
- [ETF scoring guide](docs/ETF_SCORE_EXPLANATION.md) covers component weights, coverage and missing data.
- [Scoring formulas](docs/ETF_V321_MATH.md) describe the v3.2.1 calculations and evidence rules.

## ETF score · v3.2.1

As of December 28, Holdings Quality scores revenue and net income growth using each holding's latest reported quarter versus the same quarter a year earlier. Its notes show weighted rates, holding counts and quarter ends. The bar chart stays annual. Use `ScoreConfig(version="v3.2.1", legacy_growth=True)` to replay the prior annual method.

Insider Flow can confirm current Yahoo shares outstanding with recent [SEC Form 144 evidence](docs/ETF_V321_MATH.md#sec-confirmation-when-yahoo-share-history-is-stale) when dated Yahoo history is missing or stale. Proposed sales never count as trades. The dashboard shows the confirming date in the issuer notes.

As of December 27, Net Flows uses ETFdb's published totals or complete daily sums. The dashboard calculates Liquidity from dollar volume and daily turnover. AUM discrepancies remain visible under source checks. Replay the December 20 rules with `ScoreConfig(version="v3.2.1", legacy_activity=True)`.

Dash defaults to **v3.2.1**. The existing **Use v3.2.1** checkbox starts checked in a fresh session. Clear it and click **Load Data** to use v3.1. Recheck it and reload to return. The badge identifies the loaded version. Measured v1 remains the legacy library default for callers that omit configuration.

The **adjusted composite** starts at 5 and adds each component's contribution. Holdings quality, trend, insiders, expense ratio, net flows, risk and liquidity have fixed weights of 32%, 18%, 14%, 13%, 10%, 8% and 5%, respectively. Missing evidence contributes zero and pulls the score toward 5. With zero coverage the score is **Unavailable**. The secondary **observed composite** averages only the evidence available, weighted by each component's weight and reliability.

Coverage below 80% requires review. The ideal attainable ceiling shows how much evidence the current holdings depth and price history could support. Disclosed holdings weight **T** uses the ETF's actual constituent weights. Joint quality coverage **q** measures usable quality evidence across those weights. **q/T** describes completeness within the disclosure and never scales the score. A verified zero flow scores 5 with full flow reliability. Missing or quarantined flows have no score or reliability. The scored one-year window is separate from chart-period returns and historical trading activity.

**Score drivers** shows how many points each component adds to or subtracts from 5. The first load compares the selected version with Measured v1. Load the same ETF again in the same tab to compare with the previous calculation. The comparison resets when you switch ETFs, change the model configuration or refresh the browser. The metric table breaks the quality contribution down by factor.

Select **View insider flow chart** under Score drivers to compare net weighted shares over the latest and previous 90 days. Click a bar for the stock's history, choose a starting quarter, then click a transaction marker to open its SEC filing link. The chart skips blank holdings rows and uses available trades even if the SEC refresh is incomplete. Warnings identify partial or cached data.

Expand **Insider Flow** to see the reported activity, weighted shares, basis points and issuer exclusions. v3.2.1 uses the existing stock weights and ownership rules once on reconciled non-derivative Form 4 transactions. Planned trades, awards, exercises and tax dispositions count under their reported codes. Venue and plan statements are diagnostic. Incomplete evidence and ambiguous units remain unavailable. Holdings Quality and Insider Flow use the same unrenormalized Yahoo top ten or fewer.

For immediate rollback, stop Dash with Ctrl+C and run the following in PowerShell.

```powershell
$env:ETF_SCORE_VERSION = "v3.1"
.\venv\Scripts\python.exe app.py
```

Remove the environment override with `Remove-Item Env:ETF_SCORE_VERSION -ErrorAction SilentlyContinue` and restart to restore the production default. Check the browser checkbox if a session preference remains. Supported dashboard versions are `original_v1`, `v1`, `v2`, `v3`, `v3.1` and `v3.2.1`. A legacy v3.2 startup value logs a migration warning and uses v3.2.1. For the strict historical model, supply `ScoreConfig(version="v3.2")` to `compute_etf_score`. Existing historical results and snapshots remain separate.

## Validation

Run `python -m unittest discover -s tests -v` from the repository root. Tests that replay historical audits skip when their local archives are absent.

Git ignores generated comparisons, workbooks and review packages in `outputs/`. Historical captures and briefs stay local under `validation/`. The dashboard runs without those files.

With the corresponding archives in place, run `python -m validation.compare321` and `python -m validation.verify_etf_v321` for the December 20 audit. Run `python -m validation.compare_quarterly_growth` to compare growth scores using December 28 statements and fixed December 20 non-growth components.

## Historical Measured v1 selection score

The ETF score combines the following components on a 0–10 scale:

| Component | Weight |
| --- | ---: |
| Holdings Quality (coverage-adjusted) | 32% |
| Return Trend | 18% |
| ETF Activity | 15% |
| Insider Flow | 14% |
| Expense Ratio | 13% |
| Risk-Adjusted Return | 8% |

The overall score is the weighted average of applicable components. Excluded components have their weights removed, and the remaining weights are rescaled.

### Usable Portfolio Coverage

Top-ten portfolio weight describes the fund exposure examined by the dashboard. Each metric separately measures the exposure with usable observations, using source-precision ETF weights as fractions:

```text
Coverage = sum(weights with valid observations)
Observed score = sum(weight × holding metric score) / Coverage
Adjusted score = 5 + Coverage × (Observed score − 5)
```

For top-ten weight of 60%, usable revenue coverage of 45%, and observed revenue score of 8, the adjusted revenue score is **6.35**. The remaining 55% is assumed neutral. The dashboard displays all three metric results separately and applies the adjustment only once, before blending metrics.

Holdings Quality uses base allocations of 21% FCF yield, 18% shareholder yield, 12% momentum, 6% share change, 3% leverage, 20% revenue growth, 10% income growth, and 10% PE improvement. Metrics with zero usable weighted coverage show **Unavailable** and are excluded; remaining allocations are normalized. If all quality metrics are unavailable, the entire 32% component is excluded.

Each valid factor uses `clamp(5 + 12 × signed factor signal)` with the existing thresholds and contribution directions. Clipping each factor before blending changes calculation order and can change results even with complete data. The separate stock Factor Score and BUY/HOLD/SELL model retain their existing formulas.

Insider Flow retains its 14% allocation, scores each holding relative to its own shares outstanding, and uses the same portfolio coverage adjustment. Successful empty trade responses count as valid neutral observations; failures, unsupported holdings, invalid shares, and malformed in-window transactions do not.

Missing or invalid weights produce **Provisional** results using known weights only, with coverage labeled as a lower bound. If no usable weights exist, including custom stock lists, an unweighted observed mean may be shown, but coverage and adjusted scores are unavailable. No weights are invented. Totals above 100% beyond floating-point tolerance invalidate coverage and adjusted scores.

The Holdings Quality summary shows **metric-weighted coverage**, since different metrics can cover different holdings. Tables display effective allocations; Copy TSV exports coverage and allocations as fractions. Calculations use full precision, rounding only for display. Total holdings count has no scoring effect.

## Project Structure
```
etf_dashboard/
├── app.py
├── assets/
├── components/
├── data/
├── docs/
├── src/
├── tests/
├── validation/
├── requirements.txt
└── README.md
```

## Contributing
Pull requests are welcome. For major changes, please open an issue first.

## License
MIT License

# Cash Flow Factor Model — Reference Guide

## Overview

This model scores stocks across five factors derived from cash flow statements, price history, and balance sheet data. Each factor is mapped to a score between –1 (bad) and +1 (good) using fixed thresholds, then combined into a weighted composite Factor Score that drives the BUY / HOLD / SELL signal.

---

## Factors

### 1. FCF Yield — Weight: +0.35
**What it measures:** How much free cash flow the company generates relative to its market value. The highest-weighted factor, grounded in Novy-Marx (2013).

**Formula:** `FCF TTM / Market Cap`

**Data source:** `ticker.quarterly_cashflow` — row `"Free Cash Flow"`. Falls back to Operating Cash Flow minus Capital Expenditure if Free Cash Flow is not available.

**Time period:** TTM (trailing twelve months) — sum of the 4 most recent quarterly periods.

**Thresholds:**

| Rating | Value |
|--------|-------|
| Bad | < 0.5% |
| Neutral | 1.5% |
| Good | ≥ 3.5% |

**Missing data:** If the row is entirely absent or all NaN → `N/A` in the table, treated as neutral (0.0) in scoring.

---

### 2. Shareholder Yield — Weight: +0.30
**What it measures:** Total cash returned to shareholders via dividends and buybacks, minus dilution from new share issuance. Based on Faber (2013).

**Formula:** `Dividend Yield + Buyback Yield − Dilution Yield`

**Data sources:**
- **Dividend Yield** — `ticker.info["dividendYield"]`, divided by 100 (yfinance returns e.g. 0.92 meaning 0.92%)
- **Buyback Yield** — quarterly cashflow row `"Net Common Stock Issuance"` (negative values = buybacks). Falls back to `"Repurchase Of Capital Stock"` / `"Repurchase Of Stock"` / `"Purchase Of Stock"`
- **Dilution Yield** — positive values from the same issuance rows, or `"Issuance Of Capital Stock"` / `"Common Stock Issuance"`

All cashflow values converted to USD using a live FX rate before dividing by market cap.

**Time period:** TTM — sum of the 4 most recent quarterly periods.

**Thresholds:**

| Rating | Value |
|--------|-------|
| Bad | < 0.5% |
| Neutral | 1.5% |
| Good | ≥ 4.0% |

**Missing data:** If buyback/dilution rows are absent but a dividend exists, Shareholder Yield = Dividend Yield alone. If all three components are absent → `N/A`.

---

### 3. Momentum (12-1) — Weight: +0.20
**What it measures:** Price return over the past 12 months, skipping the most recent month. The skip avoids short-term reversal noise. Based on Jegadeesh & Titman (1993).

**Formula:** `Price 1 month ago / Price 12 months ago − 1`

**Data source:** `ticker.history(period="13mo")` — uses `Close` prices at `iloc[0]` (12 months ago) and `iloc[-21]` (approximately 1 month ago, ~21 trading days).

**Time period:** 12-month window, ending 1 month before today.

**Thresholds:**

| Rating | Value |
|--------|-------|
| Bad | < –10% |
| Neutral | +5% |
| Good | ≥ +20% |

> **Note:** The good threshold caps at +20%, so strong momentum years (e.g. semis in 2024) hit the ceiling early. Consider switching to rank-based normalization within your universe for this factor, as momentum is regime-dependent.

**Missing data:** Requires at least 252 trading days of history. If not available → `N/A`, treated as neutral.

---

### 4. 3Y Share Change — Weight: −0.10
**What it measures:** Change in share count over 3 years. Increasing shares = dilution = penalized. Based on Pontiff & Woodgate (2008).

**Formula:** `Shares today / Shares 36 months ago − 1`

**Data source:** `ticker.get_shares_full()` — returns a monthly time series of shares outstanding.

**Time period:** 36 months (true 3-year). Falls back to 12 months if fewer than 36 observations are available.

**Thresholds:**

| Rating | Value |
|--------|-------|
| Bad (dilution) | > +5% |
| Neutral | 0% |
| Good (buyback) | ≤ −3% |

**Missing data:** If share history unavailable → `N/A`, treated as neutral.

---

### 5. Leverage (D/E) — Weight: −0.05
**What it measures:** Total debt relative to book equity. High leverage is penalized, especially when combined with large buyback programs financed by debt. Based on Fama & French (2015).

**Formula:** `Total Debt × FX Rate / (Book Value Per Share × Shares Outstanding)`

**Data sources:** All from `ticker.info`:
- `"totalDebt"` — reported in the company's local currency, converted to USD
- `"bookValue"` — per share, in USD (yfinance normalizes this)
- `"sharesOutstanding"`

**Time period:** Point-in-time (most recent reported balance sheet).

**Thresholds:**

| Rating | Value |
|--------|-------|
| Bad | > 2.0× |
| Neutral | 1.0× |
| Good | ≤ 0.4× |

**Missing data:** If any of the three inputs are absent or equity is zero → `N/A`, treated as neutral.

> **Known issue:** Foreign ADRs (e.g. TSM) can show distorted leverage if `totalDebt` is in local currency and not properly converted. The FX adjustment mitigates this, but verify manually for non-USD reporters.

---

## FX Handling

For tickers whose financials are reported in a non-USD currency (detected via `ticker.info["financialCurrency"]`), a live exchange rate is fetched using `yfinance` (e.g. `TWDUSD=X`). All cashflow values are multiplied by this rate before dividing by market cap. If the FX rate cannot be fetched, the ticker is skipped entirely.

---

## Scoring

Each raw factor value is passed through `score_factor()`, which maps it linearly to [–1, +1] using the three anchors (bad, neutral, good). Values outside the range are clamped to ±1. Missing values return 0.0 (neutral — no reward, no penalty).

The weighted composite is:

```
Factor Score = (s_FCF Yield × 0.35)
             + (s_Shareholder Yield × 0.30)
             + (s_Momentum × 0.20)
             − (s_3Y Share Change × 0.10)
             − (s_Leverage × 0.05)
```

Absolute weights sum to 1.0. Negative weights on Share Change and Leverage mean higher raw values produce lower scores.

---

## Signal

| Condition | Signal |
|-----------|--------|
| Factor Score > 0.15 | BUY |
| Factor Score < –0.20 | SELL |
| Otherwise | HOLD |

---

## Key Limitations

- **Small universe:** Z-score and rank normalization are unreliable below ~30 stocks. Fixed thresholds (used here) are more robust at small universe sizes.
- **Sector mixing:** Comparing raw FCF yield across sectors (e.g. tech vs. mining) is imperfect. Sector-neutral scoring is the proper fix for larger universes.
- **Momentum ceiling:** The +20% good threshold caps strong performers. Consider rank-based normalization for this factor specifically.
- **Point-in-time leverage:** Balance sheet data is as of the last reported quarter, not TTM-averaged.
- **yfinance reliability:** Data can occasionally be stale, mis-labelled, or missing rows. Always sanity-check outliers with the debug print statements in the code.
