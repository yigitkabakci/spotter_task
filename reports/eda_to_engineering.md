# EDA → Engineering Decisions

One-page handoff from Milestone 2 to Milestones 3–5. Every line traces to evidence in
`notebooks/01_eda.ipynb`; the reasoning behind each sits in `feature_decision_log.md` and
`risk_register.md`.

**EDA is frozen.** It reopens only if a model result contradicts a documented decision, and each
decision below carries the condition that would trigger that.

---

## What the data is

Rate is a **multiplicative** process. Distance sets the scale as a power law
(`rate ≈ 5.21 × distance^0.871`, \$268 base charge at zero miles); everything else is a multiplier
on top. Confirmed three independent ways: flat coefficient of variation across distance buckets,
equipment premium constant across haul length, weight curves parallel across equipment types.

| effect | size |
|---|---|
| equipment | Flatbed +8.3%, Reefer +13.0% |
| weight | +7.6% lightest→heaviest decile, saturating above ~40,000 lb |
| `market_index` | +6.4% across deciles, contemporaneous |
| origin / destination city | ±3%, correlated -0.858 with latitude |
| quarter end | +1.98% overall, +1.17% Dry Van |
| unexplained drift | +0.60% per 30 days |

Explained variance of `log(rate_ratio)`: equipment 52.3% → +weight 62.2% → +`market_index` 70.8%;
city effects account for a further 37.1% of what remains.

---

## Confirmed — build these

| # | Decision | Key evidence |
|---|---|---|
| C1 | Target is `log(posted_rate)`; report dollars after exponentiating | CV flat at 0.21–0.29 across distance buckets while absolute error grows |
| C2 | `distance` raw, no transformation | Spearman 0.976; trees handle the curvature |
| C3 | `weight := abs(weight)`, keep all rows, add `was_weight_negative` | 292 negative rows, `\|weight\|` indistinguishable from the rest, corruption not clustered on any dimension |
| C4 | No geometry-derived features | Coordinates approximate; `distance` floored at 70 mi; circuity up to 9.6 on short lanes |
| C5 | No filtering on weight magnitude | Generator clips to [5,000, 47,500]; 1,191 rows sit exactly on the cap |
| C6 | `equipment` categorical, no distance interaction | Premium constant across haul length; highest MI of any feature (0.363) |
| C7 | `weight` (repaired), no equipment interaction | Uncorrelated with distance (ρ 0.004); per-equipment curves parallel |
| C8 | `market_index` joined by date; December value looked up from `validation.csv` | 97.8% between-day variance; +8.6 R² points; all 31 December dates available, daily-mean SE 0.00177 |
| C9 | `pickup` / `delivery` categorical + coarse lat/lon fallback | City effects stable at r = 0.990 across halves vs. a 0.278 null; 37.1% of residual variance; latitude correlates -0.858 |
| C10 | Quarter-end indicator (month-of-quarter == 3) | +1.17% Dry Van (t = 26.1) after removing the trend; neighbour comparison agrees |

---

## Candidate — decide with a measurement

| # | Question | Decided in |
|---|---|---|
| D1 | Which categorical encoding (native vs. target encoding with fallback) | Milestone 4 |
| D5 | Whether and how to represent elapsed time — see R10 | Milestone 5 |
| D7 | Lane-level features (real but 2.14× noise, median 10 loads per lane) | Milestone 5, only if city features underperform |
| — | Imputation strategy under a doubled missing rate | Milestone 4 |
| — | Outlier policy: robust loss on everything vs. excluding the 2× population | Milestone 5 |

---

## Rejected — do not build

| Decision | Why |
|---|---|
| `quote_signal` | Three regimes switching on month boundaries; **November and December are both null-regime**, verified without a target |
| Great-circle, bearing, circuity, detour features | Coordinates not accurate enough at short range |
| Rate-per-mile as the model target | Distance errors compound; metric stops being interpretable |
| Day-of-week as a price feature | Whole weekly swing -0.19% to +0.24% once `market_index` is removed |
| Directional lane features | Lane correlates 0.839 with its reverse |
| equipment × distance, weight × equipment interactions | Effects are separable multipliers |
| Dropping negative-weight rows; filtering weights > 45,000 lb | Recoverable values; generator artifact |
| A city-holdout validation protocol | Primary split stays one-dimensional; handled by encoding plus one Milestone 5 check |

---

## Live risks carried forward

| # | Risk | Status |
|---|---|---|
| R2 | `market_index` regime shift — PSI 0.4994, the only materially drifting input | Open; mitigated by monotone response and in-support range |
| R10 | Unexplained +0.60%/30-day drift; trees cannot extrapolate a trend, so December predictions **may** be biased low | Open; quantified in Milestone 5 |
| R5 | Outlier policy unsettled | Open; decided by measurement |
| R4 | 12.06% of the prediction set involves unseen cities | Open; partially mitigated by C9, verified by a masking check |
| R6 | ~1.41% symmetric noise sets an irreducible error floor | Accepted; stated in the report |
| R7 | Missing rates double into validation | Open; imputation must be rate-agnostic |
| R8 | Split not yet formalised | Closes in Milestone 3 |

Closed during EDA: R1 (December feature constraint), R3 (`quote_signal`), R9 (quarter-end).

---

## Milestone 3 — locked

Rolling origin, expanding training window, three folds, two-month horizon; cutoff **2025-09-01**.
Model selection decided on fold 3 (Sep–Oct), whose market regime was *verified* to match the
deployment period (mean `market_index` 0.9259 vs. 0.9269, KS 0.053) after the cutoff had already
been chosen on recency grounds. Folds 1–2 are stability evidence only — fold 1's KS of 0.9999 means
its distribution barely overlaps November–December.

Configuration in `config.yaml`, implementation in `src/freight_rate/validation.py`, 20 tests in
`tests/test_validation.py`. Folds are positional indices, never pre-sliced frames, so every
threshold, imputation value and encoding statistic must be derived inside a fold on training rows
alone. Final model retrains on all of `train-test.csv` before predicting.

Risk R8 closed.
