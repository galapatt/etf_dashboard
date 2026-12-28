# ETF v3.2.1 | Mathematics and evidence rules

The production Insider Flow score measures **weighted reported insider activity over 180 days**. A purchase, award, option exercise, tax disposition or sale changes the reported position in a different way. The stock policy assigns a coefficient to that change. The score does not estimate intent, expected return or the probability of an open-market trade.

## Holdings Quality growth

For each eligible Yahoo holding, compare the latest reported quarter with the unique quarter ending 365 ± 14 days earlier. Both must be available by the report cutoff. Use Net Income and Total Revenue independently. If both Total Revenue entries are missing, require Gross Profit plus Cost Of Revenue to equal Operating Revenue in each period. Exclude missing pairs, a zero prior value, conflicting evidence and future observations. No annual fallback applies.

For each metric, let gᵢ = 100 × (currentᵢ − priorᵢ) / |priorᵢ|. The notes and report show Σ wᵢgᵢ / Σ wᵢ over the covered holdings. Score each issuer separately as sᵢ = min(10, max(0, 5 + gᵢ / 8)). Its contribution to the composite is 0.32 × a × wᵢ × (sᵢ − 5), where a is 0.20 for revenue and 0.10 for net income. Coverage uses each metric's actual covered asset weight once. Missing observations add no points or coverage. The annual comparison chart stays independent.

The quarterly policy has its own configuration hash. Replay the preceding annual policy with `ScoreConfig(version="v3.2.1", legacy_growth=True)`. The December 20 replay with `legacy_activity=True` also retains annual growth.

## Insider Flow inputs and identity

Take the same Yahoo Finance top ten, or fewer if disclosed, as Holdings Quality. Rank before checking evidence. Let wᵢ be holding i's fraction of the entire fund. Keep these weights unchanged. A conflict, missing source or ineligible issuer leaves its place empty. Resolve exact duplicates once and quarantine conflicting identities. An ambiguous listing, share class or duplicate issuer identifier cannot establish coverage. Sponsor positions, investor allocations, account information, request order and other ETFs have no role.

Use a timezone-aware cutoff, converted to the New York report date. Require the SEC submissions index through that date and back at least 179 calendar days. Load older pages and necessary parents. Verify issuer identity and reconcile accepted 4 and 4/A primary XML against the required accessions. Check acceptance ≤ retrieval ≤ cutoff. Replace only uniquely identified corrected rows. Keep every unaffected execution, including equal amounts at distinct Table I ordinals. Source identity is accession plus original Table I ordinal. Multiple owners never multiply the shares. A populated chart cache alone cannot prove completeness.

The denominator Nᵢ is the latest positive dated shares observation on or before the last completed session. Its age must be at most 31 calendar days and the amount must match the outstanding share count with no conflicting observations for that date. The equity and split sources must cover that session and be available by cutoff. Require a single supported listing and split history. Recognize ordinary shares or plain common shares, including “Common”, “Comm Stock” and explicit par-value descriptions. Par value does not scale shares. Reject ambiguous mixtures, conflicting par descriptions, class-qualified titles without class-specific evidence, depositary instruments, deferred or restricted units and unrecognized spellings. No conversions between classes, depositary ratios or award units are assumed.

### SEC confirmation when Yahoo share history is stale

Use current Yahoo shares outstanding as the amount. If Yahoo's dated history is missing or older than 31 days, check the latest eligible SEC Form 144 filing day in the same 31-day window. [Form 144, item 3(e)](https://www.sec.gov/files/form144.pdf#page=2) reports units outstanding from the issuer's latest report or statement. The notice date records when the count was reported again. The underlying issuer measurement may be older. Never relabel a Yahoo observation or infer a new issuance date.

Require an unambiguous recent SEC index with no 144/A in the window, the exact CIK, a single security class consistent with the Form 4 rows, and matching signature, acceptance and filing dates. Every notice on the latest filing day must agree with the current Yahoo count. Reject conflicts with the latest retained Yahoo history, missing same-day filings, unavailable sources and post-cutoff evidence. Keep the existing split and Form 4 checks. Use no proposed sale amount or other transaction data from Form 144. The export records notice dates, amounts, accessions and source hashes. The December 20 replay disables this supplemental source.

## One stock weighting operation

The maintained coefficients are in [src/config.py](../src/config.py). The [stock helpers](../data/analytics.py) define the sign, indirect keywords, fallback and precedence. The local audit file `outputs/etf-v321/stock_policy.json` records the exact values used in the audit. The production scorer never reads a second coefficient table.

For an eligible non-derivative transaction j, qⱼ is the positive reported share quantity. A/D is the acquisition/disposition field, separate from the transaction code. The stock helper returns signed quantity sⱼ and a single coefficient cⱼ. Direct ownership uses the configured code coefficient or the stock fallback of 1 for a valid unlisted code. For indirect holdings, normalize case and numeric footnote references, then use the first matching category in plan, household and trust order. The indirect coefficient replaces the direct coefficient. Trading plan and venue disclosures are diagnostic. Planned and tax-related rows receive the weight of the actual reported transaction and ownership type.

Let Fⱼ be the product of split ratios strictly between the transaction date and denominator date. Use its reciprocal when the trade is later than the denominator. Use 1 with no intervening splits. Same-day ambiguity at either endpoint and invalid or incomplete split evidence disqualify the issuer. Keep full precision.

~~~text
sⱼ = +qⱼ for acquisition A, −qⱼ for disposition D
xⱼ = sⱼ × cⱼ × Fⱼ
Rᵢ = 10,000 × sum(xⱼ for ages 0 through 89) / Nᵢ
Pᵢ = 10,000 × sum(xⱼ for ages 90 through 179) / Nᵢ
Sᵢ = clip(5 + 2 × (0.70 Rᵢ + 0.30 Pᵢ), 0, 10)
~~~

Ages are calendar days since the transaction, independent of chart period. Out-of-window rows contribute nothing. Impossible filing chronology invalidates evidence. Exclude holdings-only entries and Table II. Log and skip explicit zero quantities. Missing or malformed codes, directions, ownership flags, negative or invalid quantities and conflicting row identity invalidate the issuer. No partial pair contributes. The two buckets are already weighted. No acceleration term, second stock coefficient or second decay enters the score.

A direct purchase of 100 shares at the frozen weight contributes +200 weighted shares. A family trust purchase of the same size contributes +75. The 401(k) rule takes precedence over trust and contributes zero. An M acquisition of 100,000 shares and an S disposition of the same size net −30,000 on a common basis. These are illustrative calculations.

An issuer with a verified empty window, derivatives only, explicit zero quantities only, zero coefficients only, or exactly offsetting nonzero activity within both buckets can score 5. Those states have distinct audit labels. A clipped 0 is eligible. A failed evidence check has no score.

## Quarterly comparisons

Use a consistent New York reporting cutoff each quarter. Save the contemporaneous export or snapshot and compare the same version and policy hash. Read **Score observation quarter**, **Score Cutoff**, both insider date ranges, covered assets, raw score, adjusted score and contribution together. The existing **Quarter** field labels the completed ETF Activity table, which may lag the observation quarter. The chart's time-period control never expands the insider lookback.

The window rolls for exactly 180 days. It approximates two quarters while keeping both buckets equally long. At December 31, 2026, the prior period is July 5 through October 2 and the recent period is October 3 through December 31. At March 31, 2027, the previous recent period becomes the prior period, and January 1 through March 31 becomes recent. Calendar quarters vary in length, so other quarter-end pulls can shift a few days. Adjacent pulls overlap and should not be interpreted as independent observations. A mid-quarter pull includes that quarter to date. Insisting on two fully closed calendar quarters would omit fresh filings and change the validated specification.

## Portfolio and composite

For eligible issuers E, use absolute asset mass M. Never divide by disclosed top-ten weight.

~~~text
M = sum(wᵢ for i in E)
I = sum(wᵢ Sᵢ for i in E) / M                    when M > 0
Displayed Insider Flow = 5 + M × (I − 5)           when M > 0
Insider contribution = 0.14 × M × (I − 5)
Coverage added = 14 × M percentage points
~~~

When M is zero, I and the displayed score are null, with zero contribution and coverage. The composite receives the raw observation I and reliability M. For one eligible 20% position scoring 8, the adjusted score is 5.6, coverage increases by 2.8 percentage points and the composite gains 0.084.

| Component | Coefficient | v3.2.1 treatment |
|---|---:|---|
| Holdings Quality | 32% | Existing fixed metric weights and joint evidence coverage |
| Return Trend | 18% | Existing one-year trend |
| Insider Flow | 14% | Weighted reported activity as above |
| Expense Ratio | 13% | Existing fee scale |
| Net Flows | 10% | ETFdb totals as percentages of beginning assets |
| Risk-Adjusted Return | 8% | Existing Sharpe and drawdown calculation |
| Liquidity | 5% | Dashboard dollar volume and daily turnover |

For component k with coefficient aₖ, raw score zₖ and reliability rₖ, add aₖ rₖ (zₖ − 5) to the neutral base of 5. Effective coverage is the sum of aₖ rₖ. Missing components add zero to both sums. At zero total coverage the score is unavailable. Coverage below 80% triggers review before rounding. The observed composite divides the reliability-weighted score sum by total coverage. No missing allocation is redistributed in the adjusted composite.

## Net Flows

Use ETFdb's published 1M and 3M USD amounts at the chart endpoint, including their displayed rounding. Divide each by ETFdb's closing assets on the session preceding its window. If a headline is absent, sum that window's complete ETFdb daily flows. Require matching fund and units, a dated retrieval, positive beginning assets and a lag of at most three exchange sessions. A difference between the change in assets and flows plus price impact is diagnostic.

Retain the [flow formula](ETF_SCORE_EXPLANATION.md#net-flows). Use the two disjoint preceding months for acceleration when their flows plus the 1M amount match the 3M total within the combined headline rounding tolerance. Otherwise apply the existing nested approximation. Exports retain the daily sums, published totals, selected source and accounting residuals.

## Liquidity

Use regular USD Close × actual traded Volume on a common Yahoo split basis. V is its median over 20 consecutive completed exchange sessions. T is the mean of each session's dollars divided by that day's ETFdb ending assets over 63 consecutive sessions ending at most three sessions behind. Each of those 63 sessions needs a positive closing balance and valid trading data. No forward filling. Turnover is independent of reported flows and price impact.

~~~text
F(x,k) = 10 √x / (√x + √k)
Both available     z = 0.60 F(V, 10,000,000) + 0.40 F(T, 0.01)    r = 1
Only V available   z = F(V, 10,000,000)                            r = 0.60
V unavailable      z = null                                        r = 0
~~~

Volume-only evidence adds 3 percentage points to total coverage. Full evidence adds 5. This measure describes secondary-market trading activity. The quarterly table, peer spreads and dashboard period do not enter the calculation.

## Reproducibility

The December 27 activity update has a new configuration hash. Use `ScoreConfig(version="v3.2.1", legacy_activity=True)` to reproduce the December 20 audit, including its original hash and strict reconciliation checks.

The v3.2.1 hash includes policy version, sorted effective direct weights, ordered ownership keywords and coefficients, fallback behavior, scoring settings and liquidity policy. The insider evidence digest includes the exact cutoff, holdings, SEC records, basis and diagnostics. Immutable snapshots use the date, exact version, configuration hash, insider evidence digest, ETF and horizon. Evidence manifests additionally hash the full input objects. A score is recomputed on every load. Previous browser scores serve only as a display comparison for the same fund and configuration. v3.2 remains available for historical Python replay and uses its original strict eligibility, hash and storage paths.
