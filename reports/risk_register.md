# Risk Register

Open risks to the quality of the submission, kept visible rather than rediscovered late.
Updated at the end of every milestone.

Each risk carries **Mitigation / Confidence / Evidence / What would change my mind**. In
Milestone 5 the "what would change my mind" lines become checks — if one fires, the risk is
re-rated and the dependent decision reopened.

**EDA findings frozen at the end of Milestone 2.** Risks stay live and are re-rated at the end of
every milestone; a risk closing is recorded here rather than dropped.

Severity is impact on the submission if unmitigated; likelihood is the chance it bites.

---

## R1 — The December scenario cannot be served by a full-feature model

**Severity: High · Likelihood: Low · Status: Largely closed in Group D — one judgement call open**

- **Resolution:** No second model is needed. `quote_signal` is rejected outright (see X1 in the
  feature decision log), so its absence from the December file costs nothing. `market_index` is
  **recoverable by date lookup**: all 31 December dates appear in `validation.csv` with at least
  159 non-null values each, and because the index is a daily quantity (within-day std 0.0246) the
  daily mean carries a standard error of 0.00177 against a between-day spread of 0.0713. lat/lon
  were already recoverable by city lookup, and both December cities appear in training.
- **Remaining judgement call:** whether taking the December daily index from `validation.csv` is
  within bounds. It is provided data used at its natural granularity, not a statistic fitted on
  validation, so it does not breach the drift-only rule — but the report should present it as a
  deliberate decision rather than pass over it.
- **Confidence:** High on the mechanism; Medium that the judgement call goes unchallenged.
- **Evidence:** `score.py::validate_december` enforces the seven-column format, so the input file
  cannot be extended — but nothing prevents the *pipeline* from joining a daily index by date. The
  descriptive decomposition puts the cost of the fallback at 8.6 points of explained variance
  (0.7081 → 0.6224 on `log(rate_ratio)`), which is what a restricted second model would forfeit.
- **What would change my mind:** If the date-lookup is judged to overstep, fall back to a second
  model trained on `equipment + weight + date` only, and state the 8.6-point cost explicitly.

## R2 — `market_index` regime shift breaks extrapolation

**Severity: High · Likelihood: Medium · Status: Open**

- **Mitigation:** Choose the Milestone 3 cutoff so the internal hold-out is scored under a similar
  regime; compare models with and without the feature; never let it be the sole driver.
- **Raised in importance by Group D.** `market_index` is now a Confirmed feature carrying +8.6
  points of explained variance, so the shift matters more than when this risk was written. Two
  mitigating facts: the validation range sits *inside* the training support (validation min 0.7236
  vs. training min 0.6764), so trees interpolate rather than extrapolate; and the response is
  monotone across deciles, which is the best case for a shifted input.
- **Confidence:** High on the shift; Medium on the impact.
- **Evidence:** The entire validation range [0.72, 1.10] sits inside the bottom 57.2% of the
  training distribution, with its mean at the 20th percentile and 28% of rows below the training
  10th percentile. Monthly means show the mechanism is seasonal, not a trend: 0.93 January →
  1.30 May → 0.89 September → 0.92/0.93 November–December. Group F puts a standard number on it:
  **PSI 0.4994, KS 0.483, median shift -12.6%** — the only input in the dataset above the 0.25
  "significant drift" threshold, against PSI 0.0006 for `distance` and 0.0005 for `weight`.
- **What would change my mind:** Comparable hold-out performance with and without the feature
  would downgrade this to Low.

## R3 — `quote_signal` may be leakage, a red herring, or a fragility

**Severity: High · Likelihood: n/a · Status: CLOSED in Group D — feature rejected**

- **Resolution:** None of the three possibilities anticipated. `quote_signal` is a load-level
  quantity (only 19.7% of its variance is between days) that switches between three regimes on
  month boundaries — **mirror** (it *is* the realised rate per mile), **inverted** (every statistic
  sign-flipped), and **null** (no relationship at all). The regime fingerprint requires no target,
  and run on `validation.csv` it places **both November and December in the null regime**. In the
  period actually being scored the feature is verifiably noise, so it is excluded entirely.
- **Confidence:** High
- **Evidence:** Full table in the feature decision log, entry X1. Headline numbers: 92–94% of loads
  reproduce the rate within ±2% in mirror months against 6.7–7.1% in inverted months; the
  Reefer/Dry Van ratio reads 1.12–1.15, 0.87–0.89 and 1.00 across the three regimes against a
  realised rate-per-mile reference of 1.1297; validation returns 0.9986 (Nov) and 1.0004 (Dec) with
  rank correlations of ~0.01 against both weight and distance. Excluding it costs +0.0018 R² in the
  descriptive decomposition — nothing measurable.
- **What would change my mind:** Recorded as the reopening condition in X1 — a Milestone 5
  comparison in which including `quote_signal` beats excluding it **on August specifically**,
  August being the only null-regime training month and therefore the only honest proxy for the
  prediction window.

## R4 — 12% of the prediction set involves cities never seen in training

**Severity: Low (downgraded from High) · Likelihood: High (certain) · Status: CLOSED in Milestone 5 — measured**

- **Measurement (E9).** Eight mid-volume cities were masked in the training fold, keeping their
  coordinates — the same situation the eight genuinely-unseen cities create. They touched 22.05% of
  the validation rows, a harder test than the real 12.06%. Affected rows degraded by **+1.29%**;
  the unmasked control rows moved -1.22%, so a single retrain's variance is the same size as the
  effect. Read as an **upper bound**: losing a city's identity costs at most around 1–2%.
- **Conclusion.** The coarse lat/lon features carry essentially the whole load, as the -0.858
  latitude correlation predicted. The mitigation chosen in Milestone 4 — an encoding decision plus
  one measurement, rather than a second validation protocol — was sufficient.
- **What would reopen this:** nothing available in this dataset. Repeating the masking under
  several seeds would sharpen the bound into a point estimate, but the bound is already small
  enough that the answer would not change.

---

### Original entry, retained for the record

- **Mitigation:** **Decided — handled by encoding, not by a second validation protocol.** The
  primary validation strategy stays a pure time-based split, matching the one-dimensional scenario
  the assessment actually poses (Jan–Oct train → Nov–Dec predict). No city-holdout CV grid is
  introduced. Instead: (a) Milestone 4 chooses an encoding that handles unseen categories natively
  — LightGBM/CatBoost categorical handling, or target encoding with an explicit fallback; (b)
  Milestone 5, *after* the final model is selected, runs a single one-off robustness check —
  mask a handful of cities, measure the error difference, report it. One measurement, not a new
  cross-validation scheme.
- **Rationale for not adding a protocol:** A second validation axis would complicate the split
  story that is itself a graded deliverable, and would risk selecting a model on a criterion the
  assessment never asked about. The risk is real but belongs to feature engineering.
- **Group E supplies a candidate mechanism — partial mitigation, not a resolution.** The city price
  level is strongly regional: the origin effect correlates **-0.858 with latitude**, so an unseen
  city's coordinates (which `validation.csv` does provide) account for roughly three quarters of
  the variance in city-level price. That makes a coarse lat/lon feature (C9) a principled fallback
  rather than a heuristic. It does **not** establish that the model will price unseen cities well —
  the residual quarter of the variance is exactly the city-specific part, and the fallback's real
  effectiveness is measured by the Milestone 5 masking check, not inferred from a correlation.
- **Confidence:** High that the geographic gradient exists; **Medium** that it mitigates the risk
  in practice.
- **Evidence:** Allentown, Charlotte, Chicago, Jackson, Knoxville, Laredo, Norfolk and San Diego
  appear only in `validation.csv`, from 2025-11-01 onward, touching 1,447 rows (12.06%). On every
  other dimension those rows match the rest of validation, so this is a deliberate cold-start
  test, not corruption.
- **What would change my mind:** The original escape route — "if city features add nothing, the risk
  is irrelevant" — is closed: Group E showed the two city effects explain 37.1% of the structural
  residual variance, so city information matters and the unseen-category path is genuinely needed.
  What remains is the Milestone 5 masking check: if masking cities produces error close to the
  unmasked baseline, the risk drops to Low; if it degrades sharply, the latitude fallback is
  insufficient and the encoding has to be revisited.

## R5 — Outlier policy is not settled

**Severity: Medium · Likelihood: n/a · Status: CLOSED in Milestone 5 — reference policy wins**

- **Resolution:** Squared loss on all training rows. Both alternatives lost on the decisive fold:
  excluding the 2x population cost +\$6.19 MAE (14.5x paired SE) and a robust MAE objective cost
  +\$11.52 (24.9x). **This contradicts the EDA Group B recommendation**, which put
  robust-loss-on-everything forward as the likely winner at Medium confidence — the measurement
  overrode it, which is what the reopening condition existed to permit.
- **Residual uncertainty, recorded rather than resolved:** both alternatives *won* on folds 1 and 2
  by 12–15%. The mechanism is an interaction with R10 — both pull predictions toward the
  conditional median, deepening an under-prediction that is largest on fold 3. The decision follows
  the pre-registered rule and picks the simplest option, but the margin is regime-dependent. If the
  deployment period behaves more like fold 2 than fold 3, the ranking could differ. Amendment A1
  in `protocol_amendments.md` documents the investigation.
- **Confidence:** High in the decision under the pre-registered rule; **Medium** that it is the
  best policy in the deployment window.
- **Evidence:** 676 loads (1.41%) sit beyond 2× or below 0.5× of their distance-implied rate, with
  **zero** loads in the 1.5×–2.0× gap. Near-symmetric (340 high, 336 low), even across months
  (1.26–1.65%) and equipment (1.35–1.51%).
- **What would reopen this:** the exclusion or robust-loss variant winning on the decisive fold —
  it did not. A re-run on a different trend treatment would also have qualified, but amendment A2
  selected T0, which is the configuration this experiment already used.

## R6 — Part of the final error is structurally irreducible

**Severity: Medium (to interpretation, not to the model) · Likelihood: High · Status: Accepted**

- **Mitigation:** State it explicitly in the report with the supporting numbers, so the final
  metric is read correctly rather than as a modelling failure.
- **Confidence:** High
- **Evidence:** The 1.41% contamination is symmetric multiplicative noise with no relationship to
  any feature — unlearnable by construction. `validation.csv` has no reason to be free of it, and
  without labels the affected rows cannot be identified.
- **Measured in Milestone 5, and the number is larger than expected.** On fold 3, 144 contaminated
  validation rows (1.51%) account for **96.3% of the total squared error**. RMSE is \$645.34 on all
  rows and \$124.59 with them removed — a factor of five. MAE moves from \$147.46 to \$92.12. This
  is the empirical justification for MAE as the primary metric: RMSE here is mostly a measurement
  of the injected noise, not of the model.
- **What would change my mind:** Finding the contamination is predictable from some feature —
  which would make it signal rather than noise, and reopen the entire outlier analysis.

## R7 — Missing-value rates double between training and validation

**Severity: Low · Likelihood: High (certain) · Status: Mitigated in Milestone 4 — closes after Milestone 5**

- **Mitigation, now implemented:** median imputation fitted on `fold.train_index` alone, plus
  `weight_missing` and `market_index_missing` indicator columns supplied to all four models. The
  median is a rate-independent statistic — doubling the share of missing rows does not move it —
  and the indicators let the model react to absence rather than to an imputed constant.
- **Remaining exposure:** the indicators are only useful if absence carries signal. EDA says it does
  not (MCAR), so the expected benefit is robustness, not accuracy. Closes once Milestone 5 confirms
  no error concentration on imputed rows.
- **Confidence:** Medium
- **Evidence:** `weight` 0.63% → 1.38%, `market_index` 0.78% → 2.08%, confirmed again in the Group F
  drift table. Training missingness looks MCAR: no pattern across equipment or month, co-occurrence
  at chance (1 row vs. 2.3 expected), no shift in mean target or distance. Note the rates double
  while the underlying distributions do not move at all (`weight` PSI 0.0005) — the missingness is
  the only thing changing.
- **What would change my mind:** Evidence that validation missingness is *not* MCAR — that would
  make the pattern informative and change the imputation approach.

## R8 — The validation split is not yet formalised

**Severity: High · Likelihood: n/a · Status: CLOSED in Milestone 3**

- **Resolution:** Rolling origin, expanding training window, three folds, two-month horizon,
  locked in `config.yaml` under `split:` before any model exists. Implemented in
  `src/freight_rate/validation.py` and covered by 20 tests, the load-bearing one being that no
  fold's training rows reach into its own validation window. Folds are returned as positional
  indices rather than pre-sliced frames, so preprocessing cannot silently be fitted on everything.
  Model selection is decided on fold 3; the final model is retrained on all of `train-test.csv`.
- **Confidence:** High
- **Evidence:** The cutoff of 2025-09-01 was chosen on recency and horizon-matching grounds, then
  the regime match was verified rather than assumed: mean `market_index` is 0.9259 in the fold-3
  window against 0.9269 for Nov–Dec (KS 0.053), while fold 1 sits 39.3% higher with KS 0.9999 —
  a distribution that barely overlaps the deployment period. Fold 1 and 2 errors are therefore
  read as stability evidence, not as deployment estimates.
- **Residual exposure:** the fold-3 hold-out is ~9,500 rows. If two models differ by less than the
  standard error of the fold-3 MAE, the honest report is "not separable", not a winner. Milestone 5
  reports the standard error alongside every comparison.

## R9 — A possible quarter-end seasonal effect is unconfirmed

**Severity: Low · Likelihood: n/a · Status: CLOSED in Group E — confirmed and promoted to feature C10**

- **Resolution:** Real, and present in Dry Van as well as Flatbed — which was the point that
  mattered, since the December scenario is Dry Van and the original finding was a *premium over*
  Dry Van, blind to the baseline moving. Once a linear trend and a quarter-end dummy are fitted
  together — the two were confounded, since {3, 6, 9} sit progressively later in a rising series —
  quarter-end is +1.98% overall (t = 57.1) and **+1.17% for Dry Van** (t = 26.1). The neighbour
  comparison agrees (March +1.88%, June +2.30%, September +1.83%), and the effect is specifically
  the third month of a quarter (month-of-quarter effects -0.53%, -0.95%, +1.65%). The regime
  confound is ruled out: January and February are `quote_signal` mirror months but show no lift.
- **Confidence:** High (was Low when opened — three data points do not make a pattern)
- **Ongoing exposure:** the effect is now carried by feature C10, whose own reopening condition is
  the effect failing to appear in a hold-out period.

## R10 — An unexplained upward drift that tree models cannot extrapolate

**Severity: Medium · Likelihood: High · Status: ACCEPTED LIMITATION — measured in Milestone 5, not solved**

**Statement of the risk:** the data contains an upward drift that `market_index` does not account
for. Tree models cannot extrapolate a trend, so December predictions **may** be biased low.

**Outcome of the measurement.** The drift is real and its effect on predictions is now quantified,
but **no treatment was robust enough to adopt**, so the risk is accepted rather than mitigated.

- The bias is real: on fold 3 the selected model under-predicts by \$121.03 (-5.06%). Splitting it,
  in-sample bias is -\$27.07 (retransformation, present even on dates the model has seen) and the
  remaining -\$93.96 is specific to out-of-sample dates.
- **The retransformation half was fixed; the drift half is what remains.** Experiment E8 adopted
  Duan's smearing correction, cutting fold-3 bias from -\$121.03 to -\$93.94 (-5.06% to -3.93%).
  Because the correction is a constant multiplier it cannot touch the time-varying component, so
  the residual **-3.93% is the drift** — which is precisely the part this risk accepts. The figure
  to quote in the report is therefore ~4%, not ~5%.
- Both treatments *worked* on fold 3 — T1 (time feature) cut the bias to -\$53.09 and MAE by 24%,
  T2 (detrend) cut the bias to +\$2.02 — and both **failed badly on fold 2**, flipping the bias sign
  and raising MAE by 29% and 65% respectively.
- A six-origin backtest of the underlying assumption settled it: extrapolating the trend beat
  assuming a constant level in only 3 of 6 origins, with a mean absolute error of 1.45pp against
  1.42pp. Fold 3 was the most favourable of the six (0.32pp). Fold-mean MAE: 131.8 (T0), 131.2
  (T1), 145.4 (T2).
- The drift cannot be verified in the prediction window: it is by construction the part of the
  price that features cannot express, and `validation.csv` has no labels.

**Consequence to state in the report:** December predictions may be biased low by roughly 1–2%.
That is the exposure the choice actually carries — the three arms differ by 0.7% (T1) and 1.6% (T2)
on the December chart. Adopting a correction would have traded a known, bounded bias for an
unbounded, regime-dependent one.

- **Decision:** option (c) — no time information in the primary pipeline. Recorded as amendment A2.
- **Confidence:** High that the drift exists; High that it propagates into prediction bias; High
  that no available treatment is robust enough to justify adopting.
- **Evidence:** The structural residual — `log(rate_ratio)` with equipment, weight and
  `market_index` removed — drifts upward at **+0.60% per 30 days** (Spearman +0.46). It survives
  excluding the quarter-end months (+0.596%/30d, Spearman +0.477) and it is not leftover market
  seasonality: the monthly residual level correlates +0.034 with the monthly market index. Over the
  ten training months it accumulates to roughly +6%. October sits at +2.43% and, continued,
  November–December land about +1.27% above that.
- **Why it matters for the deliverable:** the December chart holds route, equipment and weight
  fixed, so its absolute level is set entirely by date effects. If a model clamps at October's
  level, the chart's level is understated by whatever the drift would have added — an amount to be
  measured on the hold-out, not asserted from the fitted slope.
- **What would reopen this:** a trend treatment that beats the constant-level assumption on a
  majority of backtest origins rather than on one favourable fold. A damped or recency-weighted
  trend is the obvious candidate, but it adds a tuning parameter and was not pursued — the
  exposure (0.7–1.6% of the December level) does not justify the complexity.

---

## Closed

| Risk | Resolution |
|---|---|
| Are the three anomaly populations one upstream defect? | No. Weight corruption and rate anomalies are statistically independent (9 shared rows vs. 4.1 expected, uncorrelated monthly incidence r = -0.023, lane overlap 62 within the permutation null of 55.5 ± 6.3, p = 0.171). Unseen cities are a planned cold-start, not corruption. Recorded as *not established* rather than *ruled out*. |
| Do weights above the legal payload indicate bad data? | No — artifact of the generator's clip at 47,500 lb. |
| Are the extreme rates just long hauls? | No. The top ten run \$6.4–\$11.4 per mile against a \$2.15 median — 3–5× their distance-implied rate. |
