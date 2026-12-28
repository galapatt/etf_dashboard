# ETF Score Explanation

**The dashboard defaults to v3.2.1.** Its comparison contains six versions. The [v3.2.1 mathematical guide](ETF_V321_MATH.md) specifies the current insider methodology and retained v3.2 liquidity calculation. The historical descriptions below apply to the versions identified. Start with the headline score and its coverage, then open **Compare component contributions** to see why the versions differ. Each score uses public fund and issuer data independently. Fund weights here mean constituent fractions disclosed by the ETF. The scorer has no investor-specific inputs.

| Dashboard label | `ETF_SCORE_VERSION` | What it measures |
| --- | --- | --- |
| Original v1 | `original_v1` | Replays the previous calculations using the available snapshot. |
| Measured v1 | `v1` | Keeps the original weights and corrects return, activity, risk and coverage measurements. |
| Experimental v2 | `v2` | Uses the corrected measurements, replaces trading activity with net flows and liquidity, and keeps each component’s weight fixed when data are missing. |
| Experimental v3 | `v3` | Keeps v2’s seven positive coefficients. Corrects two factor signs, fixes metric weights, isolates verified market trades and scores trend and risk on a common trailing year. |
| ETF v3.2.1 | `v3.2.1` | Uses stock transaction and ownership weights and v3.2 activity-based liquidity. |
| Experimental v3.1 | `v3.1` | Keeps v3 coefficients and scales. Checks dated evidence, transaction uniqueness, accounting identities and reference support. |

The score ranges from 0 to 10. **5 is the neutral starting point.** Coverage tells you how much of the model has usable evidence. A fund can score close to 5 because its observations are neutral, because data are limited, or both.

## Reading the dashboard

| Unrounded score | Label |
| --- | --- |
| 7.5 through 10 | Constructive |
| 6.0 to below 7.5 | Mixed / Positive |
| 4.5 to below 6.0 | Neutral / Watch |
| Below 4.5 | Caution |
| No composite | Unavailable |

The label uses the full-precision score. The headline rounds to one decimal and the comparison rounds to two. A displayed 6.0 can still have the **Neutral / Watch** label if the underlying score is just below 6.

- **Review** appears when effective coverage is below 80% by default. The flag does not change the score.
- **Provisional** indicates a problem with the portfolio weights, such as missing, duplicate or invalid holdings. Known exposure may be a lower bound.
- **Unavailable** means a measurement could not be calculated. The component notes identify any fallback used by v1.

## Component weights

| Component | Both v1 versions | v2 through v3.2.1 | Main input |
| --- | ---: | ---: | --- |
| Holdings Quality | 32% | 32% | Constituent factors, growth and valuation |
| Return Trend | 18% | 18% | Selected period through v2, trailing 12 months in v3 and v3.1 |
| ETF Activity | 15% | 0% | Quarterly trading activity and return |
| Insider Flow | 14% | 14% | Weighted reported activity in v3.2.1. Historical v3 through v3.2 use verified market purchases and sales |
| Expense Ratio | 13% | 13% | Disclosed annual fund expense |
| Risk-Adjusted Return | 8% | 8% | Sharpe-like return and maximum drawdown |
| Net Flows | 0% | 10% | Net fund creations and redemptions relative to beginning assets |
| Liquidity | 0% | 5% | Median daily dollar volume and daily turnover in v3.2 and v3.2.1. Historical versions use reference distributions |
| **Total** | **100%** | **100%** | |

ETF Activity remains visible in v2 for context. Its contribution is zero. V3 and later versions omit it from the scoring table. The activity report remains available. Trading volume measures shares changing hands, fund flows measure money entering or leaving the ETF, and insider flow measures transactions at the underlying companies.

## How the composite is calculated

Each component has an **observed score** before adjustment, a **reliability** between 0 and 1, and a **coefficient** from the table above. Use fractions in the formulas, so 32% is 0.32. A **contribution** is the number of points a component adds to or subtracts from 5.

```text
Adjusted score     = 5 + reliability × (observed score − 5)
Effective coverage = sum(coefficient × reliability)
Composite          = 5 + sum(contributions)
```

The dashboard calculates coverage from the original coefficients for every version. Missing observations have zero reliability. A v1 fallback can affect the composite while adding no coverage.

### V1 uses the weights of applicable components

For an observed component, v1 uses its adjusted score. For a missing component, it follows the table below. The denominator includes components that use a fallback and excludes components marked **Excluded**.

```text
Effective allocation = coefficient / sum(applicable coefficients)
Contribution         = effective allocation × (score used − 5)
```

For example, if Insider Flow alone is excluded, the applicable coefficients sum to 86%. Holdings Quality then receives 32% / 86% = **37.21%** of the v1 composite. The coverage calculation still uses its original 32% coefficient.

### V2 and later versions keep the coefficients fixed

```text
Effective allocation = coefficient × reliability
Contribution         = coefficient × reliability × (observed score − 5)
```

These models skip missing terms before multiplication. The observed score stays blank, the contribution is zero and the remaining weights stay fixed. For holdings and insiders, supply the observed score and reliability once. The adjusted component already includes that adjustment.

The **observed composite** is the evidence-weighted mean before shrinking toward 5. It answers how the measured evidence scored. It is a diagnostic. The headline, ranks and labels use the adjusted composite. Let `w` be the coefficient, `r` reliability, `s` the unadjusted observation and `C` effective coverage.

```text
C                    = sum(w × r)
Observed composite   = sum(w × r × s) / C             when C > 0
Adjusted composite   = 5 + sum(w × r × (s − 5))
                     = 5 + C × (observed composite − 5)
```

At zero coverage both composites are **Unavailable** in v2, v3 and v3.1. There is no qualitative rating. The v1 headline uses its own fallback and exclusion rules above. With no evidence, measured v1 returns 4.861111 from fallbacks alone. With every other component fully observed at 5, missing Activity gives 4.925 and neutral Activity gives 5.

### What happens when a component is unavailable

| Missing component | Original v1 | Measured v1 | v2, v3 and v3.1 |
| --- | --- | --- | --- |
| Holdings Quality or Insider Flow | Excluded | Excluded | Zero contribution |
| Return Trend | 4.25 | 5.0 | Zero contribution |
| ETF Activity | 4.5 | 4.5 | Zero weight |
| Expense Ratio or Risk-Adjusted Return | 5.0 | 5.0 | Zero contribution |
| Net Flows or Liquidity | Zero weight | Zero weight | Zero contribution |

**Example.** With all other v2 components at 5 and fully covered, a net flow score of 8 adds `0.10 × 1 × (8 − 5) = 0.30` points. The table isolates the effect of changing flow reliability.

| Net flow observation | Flow reliability | Flow contribution | V2 composite | Effective coverage |
| --- | ---: | ---: | ---: | ---: |
| 8 | 100% | +0.30 | 5.30 | 100% |
| 8 | 50% | +0.15 | 5.15 | 95% |
| Missing | 0% | 0.00 | 5.00 | 90% |
| Verified zero net flows in both windows, score 5 | 100% | 0.00 | 5.00 | 100% |

The 50% row illustrates the composite formula. The current flow loader gives a verified combined score full reliability and an unavailable score zero reliability.

## Worked comparison for one fund

[Fund-2 in the synthetic export](../tests/example_scores.tsv) has a December 15, 2026 report date, Q3 trading activity and rolling flows through December 15. Its 126 daily returns cover half of the 252-observation reference for a requested one-year period.

| Version | Composite | Coverage | Main reason for the difference |
| --- | ---: | ---: | --- |
| Original v1 | 6.066025 | 72.4% | Uses a +10% first-to-last quarterly return and gives the available trend and risk scores full reliability. |
| Measured v1 | 5.597335 | 59.4% | Uses a −1% quarter return, compares average daily volume and gives trend and risk 50% reliability. |
| Experimental v2 | 5.763585 | 59.4% | Removes the −0.00375 activity contribution and adds +0.09250 from flows and +0.07000 from liquidity. |
| Experimental v3 | 5.456385 | 49.16% | Revenue growth is the only observed metric. Its 20% coefficient reduces the quality contribution from +0.3840 to +0.0768. |
| Experimental v3.1 | 5.363885 | 33.56% | Removes +0.0925 from summary-only flows and 5.6 coverage points from the unverified empty filing list. Synthetic growth has explicit qualification. |

The v2 calculation is `5.597335 − (−0.003750) + 0.092500 + 0.070000 = 5.763585`. V3 then subtracts 0.3072. All five scores trigger **Review**. The example includes synthetic liquidity data. The dashboard accepts external reference and spread files.

**Two independent synthetic histories** underlie that older example. The 100 → 90 → 99 series tests quarterly activity. Risk uses 63 pairs of +0.11% and −0.05% daily returns. Its worst drawdown is −0.05%, the Sharpe subscore reaches 10 and the drawdown subscore is 9.9875, giving 9.995 before reliability. A series containing the fall from 100 to 90 has at least 10% drawdown and risk at most 9.0. A separate [integration test](../tests/test_v3.py) derives the quarter, trend and risk from one series.

Predictive performance remains untested.

## Component calculations

Unless a formula gives other bounds, `clip(x)` limits a score to 0–10. A field ending in `_pct` uses percentage units, so a 2% return enters the formula as 2. A field ending in `_pp` measures a difference in percentage points.

### Holdings Quality

The base mix is **60% factors and 40% growth and valuation**. Each metric uses the entire fund as the denominator for coverage. Through v2, the engine excludes metrics without usable weighted observations and rescales remaining allocations to 100%. V3 keeps the eight coefficients fixed.

| Metric | Base allocation | Calculation for each holding |
| --- | ---: | --- |
| FCF Yield | 21% | Positive factor sign |
| Shareholder Yield | 18% | Positive factor sign |
| Momentum (12-1) | 12% | Positive factor sign |
| 3Y Share Change | 6% | Lower values map higher. Legacy models reverse the signal a second time. |
| Leverage (D/E) | 3% | Lower values map higher. Legacy models reverse the signal a second time. |
| Revenue Growth | 20% | `clip(5 + growth_pct / 8)` |
| Income Growth | 10% | `clip(5 + growth_pct / 8)` |
| PE Improvement | 10% | `clip(5 + improvement_pct / 8)` |

For each finite input, `score_factor` maps the following anchors to −1, 0 and +1, interpolates linearly between adjacent anchors and caps values beyond them. Yield, change and momentum inputs are fractions. Debt/equity is a ratio.

| Factor | −1 | 0 | +1 |
| --- | ---: | ---: | ---: |
| FCF yield | 0.005 | 0.015 | 0.035 |
| Shareholder yield | 0.005 | 0.015 | 0.040 |
| Momentum | −0.10 | 0.05 | 0.20 |
| Share change | 0.05 | 0 | −0.03 |
| Debt/equity | 2.00 | 1.00 | 0.40 |

Original v1, measured v1 and v2 use `clip(5 + 12 × sign × signal)`, with sign −1 on share change and leverage and +1 elsewhere. V3 uses `clip(5 + factor_multiplier × signal)` with multiplier 5. A −3% share change now scores 10, compared with 0 in legacy replay. With multiplier 12, signals ±0.25 give 8 and 2 and magnitudes of at least 5/12 reach a boundary. At multiplier 5 the same interior signals give 6.25 and 3.75.

V3 rejects negative leverage and explicitly supplied invalid equity, book-value or share denominators. Verified zero debt with positive denominators is valid. Conflicting duplicate factor values are unavailable. The stock model remains separate. The live extractor’s share-change and momentum labels describe intended windows. Their source observations can span different intervals, as detailed in the v3 review.

Production v3.2.1 scores each holding's latest reported quarter against the same fiscal quarter a year earlier. The [mathematical guide](ETF_V321_MATH.md) describes eligibility, weights and replay. Historical models use the mean of up to three finite annual growth observations. PE improvement is `100 × (trailing PE − forward PE) / trailing PE`. Both PE values must be finite and positive. PE can contribute even if growth data are missing.

#### Portfolio coverage and concentration

```text
Metric coverage    = sum(fund weights with usable observations)
Observed score     = sum(fund weight × holding score) / metric coverage
Adjusted score     = 5 + metric coverage × (observed score − 5)
Legacy quality     = sum(effective metric allocation × adjusted score)
```

An observed 8 at 40% coverage becomes **6.2**. At 45% coverage it becomes **6.35**, even if the largest ten holdings together represent 60% of the fund. Top-ten concentration and total holdings count add no further adjustment.

The summary’s **metric-weighted coverage** is the sum of each effective metric allocation times its coverage. Its observed score is the sum of `allocation × coverage × observed score` divided by that metric-weighted coverage. This lets different metrics cover different holdings while preserving a single adjustment.

For v3, let `b[j]` be the fixed metric coefficient, `c[j]` whole-fund coverage for that metric and `s[j]` its observed weighted mean. Missing metrics contribute zero evidence. The **constituent weight** is the sum of known valid ETF fractions and the **available metric weight** sums the coefficients with valid weighted observations. The joint measure uses each metric’s own coverage.

```text
Joint quality coverage Q = sum(b[j] × c[j])
Quality deviation D      = sum(b[j] × c[j] × (s[j] − 5))
Observed quality         = 5 + D / Q
Adjusted quality         = 5 + D
Composite contribution   = 0.32 × D
```

At Q = 0, both quality scores are unavailable and the contribution is zero. In Fund-2, Q = 0.20 × 0.40 = 0.08, observed quality is 8 and adjusted quality is 5.24. Passing 5.24 into the composite as an observation would incorrectly apply coverage twice.

Measured v1, v2, v3 and v3.1 use all supplied eligible holdings. Original v1 uses the first ten rows. The live feed generally supplies the top ten. Ticker aliases are resolved and duplicate holdings count once. Calculations use source-precision portfolio fractions.

- Only positive weights with usable observations contribute. Missing, nonfinite, negative or above-100% individual weights are excluded and flagged.
- Known weights totaling more than 100% by over `1e-9` invalidate coverage and adjusted scores. Smaller floating-point overshoots are capped at 100%.
- With observations but no usable weights, the dashboard may show a provisional unweighted mean. It does not invent equal weights for custom stock lists or use the mean in the composite.

### Return Trend

```text
Total return = product(1 + daily return) − 1
Trend score  = clip(5 + 100 × total return / 8)
```

Measured v1 and v2 calculate each fund’s returns independently from adjusted closes, including the trading close at or before the start boundary. They apply no additional expense deduction. Only an explicit custom stock list uses mean returns across symbols.

A named 1Y, 3Y, 5Y, 7Y or 10Y return requires every expected trading session through the last completed close. A shorter contiguous history after the last gap is labeled with its actual dates and count. The model never fills pre-inception dates or gaps.

```text
Short-history reliability = min(1, valid daily returns / (years × observations_per_year))
```

The default reference is 252 observations per year. A complete calendar horizon has reliability 1. A stale endpoint leaves the return unavailable. Trend and risk each apply history reliability once. A complete three-month flow remains usable even if the fund lacks a year of prices.

V3 fixes both trend and risk to the trailing 12 months, from the session at or before the year-ago boundary to the last completed close. The dashboard supplies adjusted closes from the activity loader. A caller can also provide precomputed daily total returns. Only the contiguous current suffix counts after a gap. With 126 returns out of a partial year the observed cumulative change enters the formula with 50% reliability. There is no annual extrapolation of the price change.

The selected period stays in `history`. For a complete horizon of Y whole years the diagnostic CAGR is `(1 + total return)^(1/Y) − 1`. An annual compound rate of 10% gives selected cumulative scores 6.25, 9.1375 and 10 at one, three and five years. Both the full-year v3 score and the CAGR comparison give 6.25 in each case.

Original v1 instead subtracts 0.75 from the clipped trend score below 60 observations, with a floor of 0. The live loader retains a comparison series with the former first-close boundary and additional daily fee deduction when available. Supplied precomputed returns serve both versions unless a separate original series is provided.

### ETF Activity

Measured v1 uses the latest completed quarter. A prior adjusted close of 100, first close of 90 and final close of 99 yield `99 / 100 − 1 = −1%`. Original v1 uses `99 / 90 − 1 = +10%`.

```text
Activity = 5
         + clip(quarterly change in average daily volume_pct / 25, −1.5, 1.5)
         + clip(quarter return_pct / 8, −1.5, 1.5)
         + clip(average daily AUM turnover_pct, 0, 1)
```

Only adjacent complete quarters qualify for the volume comparison. Trading 100 shares per day for 60 and 64 sessions gives **0% change in daily activity** and **+6.67% change in total volume**. Original v1 uses total volume change. Missing volume comparisons or AUM turnover terms are omitted. Incomplete or stale quarters trigger the measured v1 activity fallback. An observed partial return can still appear alongside its dates and flags.

| Turnover measure | Daily calculation |
| --- | --- |
| AUM turnover | Shares traded × closing price / same-day ending AUM |
| Share turnover | Shares traded / same-day shares outstanding |

Quarterly turnover sums daily ratios and can exceed 100%. A ratio of 6.532 displays as 653.2%. Missing daily denominators leave the corresponding measure blank. AUM comes from ETFdb. Share turnover requires a separate daily shares series. The loader assumes closing prices and volume share a split basis. Raw histories require explicit split events.

### Insider Flow

**v3.2.1** measures weighted reported insider activity over 180 days. It uses signed Table I shares, the shared direct or indirect stock coefficient, one split adjustment, and two 90-day buckets. Only issuers with complete reconciled evidence and verified share units enter coverage. See [the formula and eligibility rules](ETF_V321_MATH.md). Historical v3.2 retained the strict P/S approach with primary XML and amended filing reconciliation.

The dashboard splits 180 calendar days into ages 0–89 and 90–179. Each holding uses its own positive shares outstanding. Original v1 through v2 use signed, weighted non-derivative transactions. For direct holdings the multiplier comes from [TRADE_WEIGHTS](../src/config.py), including 2 for P, 1 for S and 0.3 for A. Indirect holdings use the ownership category multiplier in [get_indirect_weight](../data/analytics.py).

```text
Net term    = clip(10,000 × (recent + prior) / shares, −2, 2)
Trend term  = clip(10,000 × (recent − prior) / shares, −1.5, 1.5)
Issuer score = clip(5 + net term + trend term)
```

The model combines issuer scores using the same portfolio coverage calculation as Holdings Quality. A successfully loaded empty trade list is a verified neutral observation. Failed or unsupported SEC requests, stale cache fallbacks, invalid shares, malformed dates and invalid in-window transactions leave the issuer unavailable.

Dated scoring checks Form 4 filing dates, ignores filings published after the cutoff and uses each transaction date when present. Original v1 groups transactions by report date and truncates fractional shares. The export records eligible and covered issuers, verified empty observations, the transaction interval and filing dates.

The legacy notes show up to three holdings ranked by absolute impact. Each holding’s component impact is `fund weight × (issuer score − 5)`. The composite applies its own coefficient afterward. Grants and other non-market transactions can contribute to legacy flow.

**V3** computes R and P as 10,000 times signed, unweighted verified shares in the recent and prior windows divided by issuer shares outstanding. A purchase adds shares and a sale subtracts them. The legacy expression simplifies to 2R before clipping. V3 scores both periods and exports acceleration separately.

```text
Issuer score    = clip(5 + 2 × (0.70 × R + 0.30 × P))
Acceleration bp = R − P
```

Eligible transactions require a P acquisition or S disposition, a valid transaction date no later than filing, and explicit open-market evidence. P/S alone can include private transactions under the [SEC Form 4 instructions](https://www.sec.gov/files/form4.pdf#page=11). Provide `market_verified=True` on the transaction or dated venue evidence. Private transactions, awards and grants (A), withholding or exercises (F/M), and other codes are counted separately and excluded. Marked planned transactions are excluded unless `include_planned=True`. The parser reads the filing’s 10b5-1 indication when available. Older caches can lack that flag.

An unresolved eligible P/S venue, a duplicate accession, an invalid transaction or a stale/failed issuer feed makes that issuer unavailable. A verified empty list or a covered window containing only excluded transactions scores 5. Future filings are ignored. A grant cannot create a positive market signal. V3 aggregates issuer scores using the same observed weighted mean and whole-fund coverage as a single metric.

### Expense Ratio

```text
Expense score = clip(10 − 8 × expense_pct)
```

A decimal expense ratio of `0.0065` and a disclosure of `0.65%` both give `10 − 8 × 0.65 = 4.8`. The annual report field uses decimal units. Other numeric vendor fields require declared units. Ambiguous units are logged and excluded. Management fees, exceptional expenses and optional `fee_scenarios` remain separate from the disclosed total.

### Risk-Adjusted Return

```text
Daily risk-free rate = (1 + risk_free_annual)^(1/252) − 1
Sharpe-like return   = mean(daily return − daily risk-free rate) × √252 / daily sample volatility
Risk score           = 0.60 × clip(5 + 1.8 × Sharpe-like return)
                     + 0.40 × clip(10 + maximum drawdown_pct / 4)
```

The annual risk-free rate defaults to zero. Wealth starts at 1 before the first daily return. Maximum drawdown is the minimum of `wealth / running peak − 1`, expressed as a negative percentage in the formula. A first-day loss of 20% therefore counts toward drawdown. Original v1 starts its running peak after the first return. Zero volatility leaves Sharpe and the risk blend unavailable.

Original v1 uses zero as its rate. Measured v1 and v2 use the configured constant. V3 computes sample volatility of daily excess returns with one degree of freedom removed, on the same adjusted-close path as trend. Each return uses the freshest rate available strictly before its date, at most seven calendar days old by default. Gaps use the constant and set `zero_rate_fallback` or `constant_rate_fallback`. Exports include historical and fallback counts, price basis, dates, peak and trough. Peak and trough use the first occurrences in a tie.

### Net Flows

**Current v3.2.1** uses the [ETFdb published totals](ETF_V321_MATH.md#net-flows) and falls back to complete daily ETFdb flows when a total is absent. Accounting differences appear in the source checks and do not block these totals or daily turnover.

V2 and v3 use ETFdb’s reported USD flows. The adapter converts the chart’s billions of USD to USD. The 1M and 3M windows end on the last published session and include both endpoints. Beginning assets are the closing AUM immediately before each window. The adapter checks session coverage and reconciles the reported flows against available AUM and price-impact data or published totals.

Each window requires positive beginning AUM, verified coverage, compatible units and an availability date on or before the report date. The maximum lag defaults to three exchange sessions. An unverified zero, a gap or stale data leaves the affected rate unavailable. If only one window is valid, its rate remains visible. If valid windows have different endpoints or methods, both rates remain visible while acceleration and the combined score stay blank.

```text
rate1_pct = 100 × net flow (1M) / beginning AUM (1M)
rate3_pct = 100 × net flow (3M) / beginning AUM (3M)
accel_pp  = rate1_pct − prior_pct

level1 = clip(5 + rate1_pct / 2)
level3 = clip(5 + rate3_pct / 4)
change = clip(5 + accel_pp / 2)
Flow score = 0.40 × level1 + 0.35 × level3 + 0.25 × change
```

The preferred prior is the arithmetic mean of the preceding two non-overlapping monthly rates, each calculated with its own beginning AUM. When only nested totals are verified, the approximation is `100 × (net flow 3M − net flow 1M) / (2 × beginning AUM 3M)`. The export identifies the method.

Direction and acceleration answer separate questions. A recent rate of −2% after a prior rate of −8% means **outflows slowed** by 6 percentage points. A sign change is a reversal. Zero recent flow means **no net flow**, and zero acceleration means **flat**.

The default divisors are `flow_scales=(2, 4, 2)` and the blend is `flow_weights=(0.40, 0.35, 0.25)`. The latest month affects all three terms. The comparison variants test the effect of this overlap.

| `flow_variant` | Calculation |
| --- | --- |
| `score` | Uses the monthly prior when verified, otherwise the nested approximation. |
| `nested_score` | Always uses the nested approximation. |
| `levels_score` | Omits acceleration and rescales the two level weights to sum to one. |
| `disjoint_score` | Replaces the overlapping three-month level input with three times the prior monthly mean. Requires verified disjoint months. |

### Liquidity

**v3.2 and v3.2.1** use [daily trading activity](ETF_V321_MATH.md#liquidity). Current v3.2.1 computes turnover directly from trading dollars and closing assets. The older reference approach below is historical.

V2 uses the median relative bid/ask spread over 30 calendar days and median dollar volume over 20 trading sessions. Both windows require complete trading-session coverage. The independent reference universe must be frozen for the same closing session and available by the scoring date. At least five distinct valid reference funds are required by default.

```text
Percentile = (count below the observation + 0.5 × count tied) / reference count
Liquidity  = 6 × (1 − spread percentile) + 4 × dollar volume percentile
```

A spread percentile of 0.4 and volume percentile of 0.7 give **6.4**. Insufficient history or reference data leaves liquidity unavailable. Other funds in the scoring request never determine the percentiles. Without liquidity, v2 coverage can reach at most 95%.

V3 validates each leg independently. For a valid spread use `s = 10 × (1 − spread percentile)`. For valid dollar volume use `v = 10 × volume percentile`. With both, observed liquidity is `0.60s + 0.40v` at reliability 1. Spread alone uses s at 0.60 reliability, volume alone uses v at 0.40. Neither leg can score without a matching independent reference. A volume-only observation of 7 adds `0.05 × 0.40 × (7 − 5) = 0.04` points. Percentiles are never computed from the submission batch.

## Experimental v3.1

Select `ETF_SCORE_VERSION=v3.1`. This selects the historical v3.1 model. The formula ID is `experimental-v3.1`. Each version hashes its formula ID, settings and component coefficients using SHA-256 over sorted JSON. A configuration hash identifies parameters. A separate evidence digest and code revision identify the replay.

The v3 formulas above still apply except for the evidence rules below. The default vector in quality, trend, insider, expense, flow, risk and liquidity order is (0.32, 0.18, 0.14, 0.13, 0.10, 0.08, 0.05). Every mapped subscore is bounded in [0, 10]. The adjusted composite is the headline. The observed composite is available for diagnosis only. No threshold or display rounding enters the arithmetic.

### Evidence and attainable coverage

For eligible constituent fractions wᵢ let T = Σwᵢ. For each of the eight quality metrics j, let cⱼ be the sum of those fractions having valid observations, and mⱼ their weighted mean. The fixed coefficients aⱼ are 21% FCF yield, 18% shareholder yield, 12% momentum, 6% share change, 3% leverage, 20% revenue growth, 10% income growth and 10% PE improvement.

    Available metric weight = Σ aⱼ 1[cⱼ > 0]
    Joint quality coverage Q = Σ aⱼ cⱼ
    Quality observation = Σ aⱼ cⱼ mⱼ / Q            when Q > 0
    Quality contribution = 0.32 Σ aⱼ cⱼ (mⱼ − 5)
    Attainable coverage = min(1, 0.46 T + 0.26 h + 0.28)

The last expression assumes complete evidence on all disclosed names and perfect fee, flow and liquidity data. It uses the common market-history reliability h. T already enters cⱼ and is never applied again. With h = 1, at least 56.52% disclosed weight is necessary to reach 80% coverage. A ceiling below the threshold produces **Insufficient evidence at current depth**. Otherwise a scored fund below the threshold receives **Review**. Zero effective coverage produces **Unavailable**. At effective coverage C, the range [5 − 5C, 5 + 5C] describes mathematical reachability. Below 50% coverage the highest rating is impossible.

### Holdings and annual statements

Prefer stable security ID, then issuer or ticker with share class, then a canonical symbol. Count identical records once, quarantine conflicts, exclude invalid weights, reject totals above one beyond 10⁻⁹ and retain distinct identified classes. Weights are fractions. A legacy percentage field is converted once. An unknown holding contributes no evidence. The engine never scales disclosed names to 100%.

Use 5 + 5 × oriented signal at the existing anchors, with lower share growth and leverage mapping upward. Share change is shares at the last session divided by shares three calendar years earlier, minus one. Momentum uses adjusted closes one month and twelve months before that session, as an end/start ratio minus one. Use only backward observations, within 31 days for share counts and seven days for prices. Suppress conflicting endpoints and unresolved share splits. A fiscal growth observation is 100 × (current − previous) / |previous| for consecutive annual ends 335–395 days apart and a nonzero base. Average up to three valid changes before applying the growth scale. For SEC facts, require an annual filing, annual span and filing before the report date. Take the last eligible filing for each period, rejecting contradictory ties. Prefer same-tag USD revenue pairs in the order contract revenue excluding assessed tax, Revenues, SalesRevenueNet. Exact annual revenue fields are the vendor fallback. Operating revenue is a separate concept.

For cash yields use four adjacent quarters 75–105 days apart or an annual report. Latest quarterly and annual periods may be at most 185 and 550 days old respectively. FCF is reported free cash flow or operating cash flow less absolute capital expenditure. Shareholder cash is absolute common dividends less net common issuance. Missing net issuance requires both gross sales and repurchases. Each alias supplies at most one value. Divide complete sums by positive market capitalization on a common currency and security basis. D/E uses total debt and positive stockholders’ equity from the same balance sheet. Zero debt is valid. These rules exclude unsupported values even if legacy precomputed ratios exist.

### Transactions, flow and liquidity

Insider scoring requires a complete filing index through the report date, positive split-consistent shares, filing acceptance by the cutoff, valid transaction dates, and a distinct accession and row. An explicitly linked replacement supersedes its parent. Ambiguous amendments block the window. The execution ID takes precedence over an economic fingerprint. Conflicting evidence blocks the window. A purchase or sale code alone permits multiple venues. Open-market evidence and known plan status are required by default. Private and planned trades and grants are excluded. A verified empty or excluded-only window is neutral. An unknown window is unavailable. The broad diagnostic covers classified P/S with known units and is never substituted into the headline.

    Recent R and prior P = 10,000 × signed eligible shares / outstanding shares
    Insider observation per issuer = clip(5 + 2 × (0.70 R + 0.30 P))
    Acceleration diagnostic = R − P

The default 180 calendar days consist of ages 0–89 and 90–179. The ETF combines observed issuers by disclosed mass, with covered mass as reliability.

For flows require the previous session’s positive beginning assets, a complete exchange calendar, observed net flows and price impacts, positive closing assets and a compatible release no more than three sessions old. An off-session row may be ignored only when both changes are exactly zero and the balance equals the last session. Check each daily and each cumulative residual ΔAUM − net flow − price impact within USD 0.01. Separately compare summed flow to the published total within half its last displayed unit plus USD 0.01. Both checks must pass for both windows. Prior disjoint months have no independent published check. A verified zero remains an observation.

Use calendar month boundaries from a single endpoint. Rates r₁ and r₃ are 100 × flow divided by beginning assets for the corresponding window. Prior p is the mean of two disjoint older monthly rates with their own beginning assets. The existing flagged nested fallback is 50 × (F₃ − F₁) / A₃. The score remains 0.40 clip(5 + r₁/2) + 0.35 clip(5 + r₃/4) + 0.25 clip(5 + (r₁ − p)/2).

Use the v3 midrank percentile on at least five independently specified peers per leg with matching endpoints and valid availability. Reject measurements beyond observed support. Let s = 10(1 − spread percentile) and v = 10 × volume percentile. Weight the available legs by 0.60 and 0.40, divide their sum by available weight for the observation and use that weight once as reliability. No valid leg means unavailable. The reference is an external input independent of the submitted funds.

### Returns, risk and cutoff

The trailing-year trend uses clip(5 + 12.5 × total return in fractions). Use the same adjusted-close path for risk, or explicitly supplied dated returns when prices are absent. Full-calendar reliability is one regardless of session count. A contiguous short start uses min(1, n/252), tagged as a recent inception or unknown start. No extrapolation is applied. An internal gap, inconsistent known launch, suspension, stale endpoint or terminal event withholds the primary path. Retain observed drawdown where computable. Explicit terminal zero gives −100% drawdown. Wealth starts at one. Invalid initial or intermediate prices prevent scoring.

Use annual rates in fractions known strictly before each return date, at most seven calendar days old. Convert by (1 + annual)^(1/252) − 1. Missing rates use the configured constant, zero by default, with a flag and count. The annualized Sharpe proxy is √252 × mean(excess) / sample SD(excess). Require finite SD above 10⁻¹². Flat prices have a separate warning. Risk is 0.60 clip(5 + 1.8 Sharpe) + 0.40 clip(10 + 25 × drawdown). Missing Sharpe leaves the full blend unavailable and retains drawdown. The selected dashboard horizon affects descriptive returns only.

`compute_etf_score(..., evidence31=...)` accepts daily flow evidence, inception or price status, issuer data or qualified periodic measurements, filing windows and source metadata. Supply offset-aware cutoff and retrieval times. Known observation, publication and retrieval times must be ordered and within the cutoff. A missing or date-only vintage is labeled `vintage_unknown`. Current-snapshot comparisons allow those observations when otherwise eligible. Set `require_vintage=True` to require full timestamps. Assumed end-of-day cutoffs used for undated fixtures cannot establish historical availability. The prospective store requires a feasible, same-day capture after the close.

## Using the scores and exports

Set `ETF_SCORE_VERSION` before starting Dash to change the headline score and the existing score columns in the exports. The default is v3.2.1. Clear **Use v3.2.1** and load again to select v3.1. A legacy v3.2 startup value maps to v3.2.1. Exact historical replay uses Python with `ScoreConfig(version="v3.2")`.

```powershell
$env:ETF_SCORE_VERSION = 'v3.2.1'
$env:ETF_SCORE_PARAMETERS = '{"factor_multiplier":5,"review_threshold":0.8}'
.\venv\Scripts\python.exe app.py
```

The optional JSON object accepts [ScoreConfig](../data/scoring.py) fields except version. V3 and v3.1 defaults include `factor_multiplier=5`, `insider_recent_weight=0.70`, `insider_scale=2`, `include_planned=False`, `sharpe_weight=0.60`, `max_rate_age_days=7`, `spread_weight=0.60`, `spread_days=30` and `volume_sessions=20`. The flow parameters and review threshold apply across the models using them. Keep the defaults for baseline replay.

In v3.2.1, the historical `include_planned` setting applies only to legacy comparison models. The selected model always weights planned rows. Exports identify the current policy, cutoff, evidence key, weighted buckets and exclusion reasons. The v3.2.1 snapshot namespace is separate from all earlier versions. Spread and peer files are unnecessary. Optional venue evidence supplies diagnostics only.

Optional paths read by [the dashboard adapter](../data/snapshots.py) use CSV headers as follows.

| Variable | Input |
| --- | --- |
| `ETF_RISK_FREE_HISTORY` | `Date,Annual Rate,Available` with annual fractions. Without Available the prior observation date is a proxy. Actual publication remains unknown. |
| `ETF_LIQUIDITY_REFERENCE` | `ETF,As Of,Available` and one or both of `Median Spread`, `Median Dollar Volume` for an independent frozen universe. |
| `ETF_SPREAD_HISTORY` | `ETF,Date,Spread` with relative spreads as fractions and optional `Available`. |
| `ETF_TRADE_VENUES` | `Accession,Row,Available,Venue,Source` with a one-based non-derivative transaction row, dated source evidence and venue `open market` or `private`. |
| `ETF_SNAPSHOT_DIR` | Directory for first-seen JSON snapshots. Each fund, report date and display horizon is written once with timestamp, formula versions, configuration, evidence and contributions. Backdated writes are rejected. |
| `ETF_FILING_WINDOWS` | Optional override for the live SEC index check. The JSON map is keyed by issuer ticker. Each record supplies complete, index_from, through, retrieved, shares_basis and event_basis. Require independent evidence before declaring a complete window. |

For v3.1, when no override is set, Dash checks the SEC submissions index already retrieved for each issuer. Its recent section must cover the entire 180-day interval, with no overlapping unprocessed archive page. Every indexed Form 4 and 4/A in the interval must have a corresponding parsed filing. Stale cache data alone cannot establish coverage. The live adapter uses the issuer's recorded equity price and split history to identify a common share basis when no splits are reported. The usual acceptance, amendment, plan and venue checks still apply.

For v3.1, the Insider Flow detail under Score drivers counts reported non-derivative rows in the transaction window. Reported net shares are the sum of P purchases less S sales before adjustments, deduplication and eligibility checks. The chart uses broader ownership and transaction weights. Both displays can show activity even when the issuer score is unavailable.

The v3.1 panel shows source checks, cutoffs and residuals alongside the five score cards. The snapshot directory also receives content-addressed evidence and a first-seen manifest per fund, date and v3.1 configuration.

**Copy latest report** copies a header and one 30-column tab-separated row for v3.1, v3.2 and v3.2.1. **Copy row only** uses the same order without headers. Use the report date to identify the observation. Keep the selected scoring version consistent for quarterly comparisons.

| Columns | Contents |
|---|---|
| 1–4 | ETF, report date, annualized 3M volatility and distance from the 200-day moving average |
| 5–6 | Latest ETFdb ending AUM in USD and top-ten concentration as a percentage of total assets |
| 7–9 | Composite score, holdings quality score and insider flow score |
| 10 | Annual expense ratio as a percentage of assets |
| 11–13 | Risk-adjusted return score, positive net flow weeks (12W) and liquidity score |
| 14–16 | Effective coverage, holdings quality coverage and insider flow coverage |
| 17–19 | Adjusted total returns over 1, 3 and 12 calendar months |
| 20–21 | Weighted Revenue Growth % and Weighted Net Income Growth % (latest reported quarter versus the same quarter a year earlier) |
| 22–24 | Excess returns over SPY for 1 and 3 months, then drawdown from the 52-week high |
| 25–27 | Dollar volume change, turnover change and net flow acceleration |
| 28 | Signed 1M net flow in USD |
| 29–30 | Signed 1M and 3M net flows as percentages of beginning AUM |

The two growth columns use the latest reported fiscal quarter in each top-ten holding's Yahoo quarterly income statement. Compare it with the same quarter a year earlier. Require exactly one prior quarter ending 365 ± 14 days earlier to allow for fiscal calendar shifts. Exclude a quarter ending after the report date. Growth equals 100 × (current − prior) / |prior|. A missing value, zero prior value or missing comparison excludes that holding from the affected metric. There is no annual or trailing-twelve-month fallback.

Multiply each valid growth rate by its ETF weight and divide the sum by the total weight with data for that metric. Zero coverage leaves the field blank. The Excel audit includes the asset coverage and the two quarter ends for every included ticker by metric. Fiscal quarter ends may differ across holdings. The financial comparison chart remains annual. In production v3.2.1 the report and Holdings Quality notes show raw weighted growth. The score applies the capped growth scale to each holding before weighting.

The report and production growth scores use Yahoo's Net Income and Total Revenue. When Total Revenue is absent for both quarters, derive revenue as Gross Profit plus Cost Of Revenue and require an exact match to Operating Revenue in both quarters. The annual comparison chart applies the same cross-check when it has no direct annual revenue growth observations, with annual dates 335–395 days apart.

**Positive Net Flow Weeks (12W)** counts weeks with strictly positive net dollar flows, from 0 to 12. Sum ETFdb daily net flows within each Monday–Friday week and round the total to cents. Count only completed weeks through the latest flow session, including holiday-shortened weeks. A missing trading session leaves the count blank. Return Trend and Net Flows still enter the composite and remain in the Excel audit.

Percentage columns contain numeric percentage points, so 0.7500 means 0.75%. Score columns use the 0–10 scale with four decimal places. Blank cells indicate missing evidence. The final two columns equal 100 × net flow in USD divided by the assets immediately before the respective window. Outflows are negative. The combined Net Flows score still includes both flow levels and acceleration in the default calculation.

The Excel audit retains **Prices Through** and **Flows Through**. Annualized volatility uses the same three calendar months as Return 3M. It equals 100 × the sample standard deviation of daily adjusted-close returns × √252. Distance from the 200-day simple moving average equals 100 × (latest close / mean of the last 200 split-consistent closes − 1), including the latest session. A negative distance means the price is below its average. Each measure requires a complete session history for its window.

Returns use Yahoo adjusted closes through **Prices Through** and the last exchange session on or before each calendar anniversary. Excess return subtracts SPY's return on the same two dates, in percentage points. A missing benchmark endpoint leaves the affected comparison blank. Drawdown equals 100 × (closing price / highest daily high − 1) over the trailing 52 weeks, using split-consistent prices and a complete high series.

Trading changes compare the latest two consecutive completed activity quarters. Dollar volume change is the percent change in average daily dollars traded. Turnover change is the difference in average daily dollar volume as a percentage of each day's assets, in percentage points. Flow acceleration is the existing 1M flow rate minus the preceding monthly baseline, also in percentage points. These report fields do not alter the score or its coefficients.

Start with a fresh header when switching from the former wide format. The Excel download retains the complete fund row at full precision, including raw inputs, source checks, configuration, earlier models and contributions.

| Export field | How to read it |
| --- | --- |
| `Quarter`, `Report Date`, `Flows Through` | Activity quarter, snapshot date and flow endpoint can differ. A December rolling flow remains dated December on a Q3 activity report. |
| `Quarter Return %`, `Expense Ratio %`, existing inflow percentage fields | Spreadsheet fractions. Format 0.0065 as 0.65%. |
| `QoQ Volume Change %` | Change in average daily shares traded, stored as a fraction. |
| `Activity QoQ Total Volume Change %` | Change in total quarterly shares traded, stored as a fraction. |
| `Flow r1_pct`, `Flow r3_pct`, `Flow accel_pp` | Percentage units and percentage points. A value of 2 means 2% or 2 percentage points, respectively. |
| Version-specific `Contribution` columns | Sum one version’s component contributions and add 5 to reproduce its available composite. |
| `v3 composite`, `v3 observed composite`, `v3 coverage` | Adjusted score, evidence-weighted score and effective coverage as separate fields. |
| `v3 history`, `v3 metric`, `v3 insider`, `v3 liquidity` prefixes | Session dates, rate checks, metric-level weights and coverage, issuer-level basis points and counts, and reference diagnostics. |

### Reproducing a snapshot in Python

[compute_etf_score](../data/analytics.py) accepts fund inputs, an end-of-day `as_of` date, a selected `period`, `flows`, optional `adjusted_close`, `risk_free_history`, `trade_venues`, `liquidity_history` and a frozen `reference`. Pass [ScoreConfig](../data/scoring.py) to select the model and parameters. The result includes the full-precision `composite`, `observed_composite`, all `versions`, `effective_coverage`, `review`, `components`, `metrics` and diagnostics. The legacy undated `score` key retains one decimal. V3 and v3.1 retain full precision.

- `score_funds(records, config=..., reference=...)` accepts one or more snapshot dictionaries and rejects duplicate uppercased fund/date pairs. Adding or reordering other funds leaves the score unchanged with the same reference.
- Use exchange-local dates. The default calendar is XNYS. Set `ScoreConfig.exchange` and the loaders’ `exchange` argument consistently. The live price loader excludes unfinished sessions.
- Supply holdings, fees, factors and growth observations known on the scoring date. `source_as_of` records the provider’s observation date. `available` defaults to the report date for a snapshot collected that day. The scorer rejects future availability and source dates after availability. Unknown provider dates remain blank. Original v1 cannot restore earlier vendor revisions.
- [from_flow_columns](../data/etf_flows.py) maps the 1M and 3M USD flow and beginning AUM fields. Supply window boundaries, verification flags, methods and the flow availability date. V3.1 also requires the underlying daily frame in `evidence31['daily']` with published totals and the corresponding endpoint in its attributes.
- [Liquidity history](../data/measurements.py) uses an exchange-date index with relative `Spread` as a fraction and `Dollar Volume` in USD. The reference needs `ETF`, `As Of`, `Available`, `Median Spread` and `Median Dollar Volume` on the same conventions.
- The default configuration uses `review_threshold=0.8`, `observations_per_year=252`, `risk_free_annual=0`, `max_flow_lag=3` and `min_reference=5`.
