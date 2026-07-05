# ETF Score Explanation

This document explains how the dashboard's ETF score is assembled and how missing data is handled. The score is a first-pass screening model, not a recommendation engine.

## Overall Score

The final ETF score is a weighted blend of seven components, each normalized to a 0-10 scale:

| Component | Weight | Source |
| --- | ---: | --- |
| Holdings Quality | 25% | Factor model plus growth/valuation data for holdings |
| Return Trend | 18% | Selected-period return |
| ETF Activity | 15% | ETF volume and quarterly return data |
| Insider Flow | 14% | Insider transaction flow across covered holdings |
| Expense Ratio | 13% | Fund annual expense ratio |
| Risk-Adjusted Return | 8% | Sharpe-like return and max drawdown |
| Diversification | 7% | Top-10 concentration plus number of holdings |

The final score is:

```text
Overall Score =
    Holdings Quality * 0.25
  + Return Trend * 0.18
  + ETF Activity * 0.15
  + Insider Flow * 0.14
  + Expense Ratio * 0.13
  + Risk-Adjusted Return * 0.08
  + Diversification * 0.07
```

The label is then assigned from the final score:

| Score | Label |
| ---: | --- |
| >= 7.5 | Constructive |
| >= 6.0 | Mixed / Positive |
| >= 4.5 | Neutral / Watch |
| < 4.5 | Caution |

## Holdings Quality

Holdings Quality is the main component that averages metrics across holdings.

When growth/valuation data is available:

```text
Holdings Quality = Factor Score * 0.60 + Growth/Valuation Score * 0.40
```

If growth/valuation data is unavailable, Holdings Quality falls back to Factor Score only.

### Factor Score

The factor model produces a raw `Factor Score` for each stock using:

- FCF Yield
- Shareholder Yield
- Momentum (12-1)
- 3Y Share Change
- Leverage (D/E)

For ETF scoring, the dashboard averages the available holding factor scores. If ETF holding weights are available, this is a weighted average. If weights are missing or unusable, it falls back to a simple average of the available scores.

The raw average factor score is converted to a 0-10 score:

```text
Factor Score Component = clamp(5.0 + raw_factor_score * 12.0)
```

Missing factor values inside the factor model are treated as neutral, so missing data does not automatically reward or penalize a holding.

### Growth/Valuation Score

For each holding, the dashboard calculates:

```text
Holding Growth/Valuation =
    Revenue Growth Score * 0.50
  + Net Income Growth Score * 0.25
  + PE Improvement Score * 0.25
```

The holding-level scores are then averaged across holdings. If ETF holding weights are available, this is a weighted average. Otherwise, it falls back to a simple average.

Revenue and net income growth use the average of the latest available year-over-year values, then map growth to a 0-10 score:

```text
Growth Metric Score = clamp(5.0 + growth_percent / 8.0)
```

Missing revenue or net income growth is treated as neutral `5.0`.

## PE Ratio Handling

PE improvement compares trailing PE to forward PE:

```text
PE Improvement % = (Trailing PE - Forward PE) / Trailing PE * 100
PE Improvement Score = clamp(5.0 + PE Improvement % / 8.0)
```

This rewards cases where forward PE is lower than trailing PE and penalizes cases where forward PE is higher.

Missing, zero, or negative PE values are treated as invalid for scoring and return a neutral `5.0` PE score. This means companies with missing PE data or negative earnings are not rewarded or punished by the PE improvement sub-score.

## Other Components

### Diversification

Diversification is not an average of holdings. It combines:

- top-10 holding concentration
- total number of holdings

When both are available:

```text
Diversification = Concentration Score * 0.60 + Breadth Score * 0.40
```

The result is scaled back to 0-10.

### Return Trend

Return Trend uses the ETF's selected-period total return:

```text
Return Trend = clamp(5.0 + total_return_percent / 8.0)
```

If price history is short, the score is reduced slightly.

### Insider Flow

Insider Flow aggregates insider buying/selling across covered holdings. It is not a simple average. The model compares recent and prior insider flow relative to available shares outstanding and adds an acceleration adjustment.

If no insider coverage is available, the component returns `4.5`.

### ETF Activity

ETF Activity uses the latest ETF trading activity row, including:

- quarter-over-quarter volume change
- quarter return
- average daily volume as a percent of current shares outstanding

If the activity table is unavailable, the component returns `4.5`.

### Expense Ratio

Expense Ratio is scored directly from the annual fund expense ratio:

```text
Expense Score = clamp(10.0 - expense_ratio_percent * 8.0)
```

If the expense ratio is unavailable, the component returns neutral `5.0`.

### Risk-Adjusted Return

Risk-adjusted return combines:

- Sharpe-like score, weighted 60%
- max drawdown score, weighted 40%

If return history is insufficient, the component returns neutral `5.0`.

## Missing Data Policy

The scoring model generally avoids punishing a fund just because one data vendor field is missing.

Common missing-data behavior:

- Missing factor values are neutral in the stock factor model.
- Missing revenue or net income growth is neutral.
- Missing, zero, or negative PE values are neutral for PE scoring.
- Missing expense ratio is neutral.
- Missing risk-adjusted return history is neutral.
- Missing insider coverage returns a slightly below-neutral `4.5`.
- Missing ETF activity returns a slightly below-neutral `4.5`.
- Weighted averages use ETF holding weights when available; otherwise they fall back to simple averages of available rows.

