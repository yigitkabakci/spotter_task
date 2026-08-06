# Risk Register

Open risks to the quality of the submission, kept visible rather than rediscovered late.
Updated at the end of every milestone.

Each risk carries **Mitigation / Confidence / Evidence / What would change my mind**. In
Milestone 5 the "what would change my mind" lines become checks — if one fires, the risk is
re-rated and the dependent decision reopened.

Last updated: end of EDA Group D (Milestone 2).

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
  1.30 May → 0.89 September → 0.92/0.93 November–December.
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

**Severity: High · Likelihood: High (certain) · Status: Open**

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
- **Confidence:** High
- **Evidence:** Allentown, Charlotte, Chicago, Jackson, Knoxville, Laredo, Norfolk and San Diego
  appear only in `validation.csv`, from 2025-11-01 onward, touching 1,447 rows (12.06%). On every
  other dimension those rows match the rest of validation, so this is a deliberate cold-start
  test, not corruption.
- **What would change my mind:** If city-level features add nothing over `distance` + `equipment`,
  the risk becomes irrelevant rather than mitigated.

## R5 — Outlier policy is not settled

**Severity: Medium · Likelihood: Medium · Status: Open — decided in Milestone 5**

- **Mitigation:** Train both candidates — robust loss on all data vs. training with the 2×
  population excluded — and compare on the chronological hold-out. Do not pick on principle.
- **Confidence:** Medium that robust-loss-on-everything wins.
- **Evidence:** 676 loads (1.41%) sit beyond 2× or below 0.5× of their distance-implied rate, with
  **zero** loads in the 1.5×–2.0× gap. Near-symmetric (340 high, 336 low), even across months
  (1.26–1.65%) and equipment (1.35–1.51%).
- **What would change my mind:** The exclusion variant winning on hold-out MAE would flip the
  recommendation.

## R6 — Part of the final error is structurally irreducible

**Severity: Medium (to interpretation, not to the model) · Likelihood: High · Status: Accepted**

- **Mitigation:** State it explicitly in the report with the supporting numbers, so the final
  metric is read correctly rather than as a modelling failure.
- **Confidence:** High
- **Evidence:** The 1.41% contamination is symmetric multiplicative noise with no relationship to
  any feature — unlearnable by construction. `validation.csv` has no reason to be free of it, and
  without labels the affected rows cannot be identified.
- **What would change my mind:** Finding the contamination is predictable from some feature —
  which would make it signal rather than noise, and reopen the entire outlier analysis.

## R7 — Missing-value rates double between training and validation

**Severity: Low · Likelihood: High (certain) · Status: Open**

- **Mitigation:** Imputation must not be calibrated to the training missing rate; add missing
  indicators so the model can react to absence rather than to an imputed constant.
- **Confidence:** Medium
- **Evidence:** `weight` 0.63% → 1.38%, `market_index` 0.78% → 2.08%. Training missingness looks
  MCAR: no pattern across equipment or month, co-occurrence at chance (1 row vs. 2.3 expected),
  no shift in mean target or distance.
- **What would change my mind:** Evidence that validation missingness is *not* MCAR — that would
  make the pattern informative and change the imputation approach.

## R8 — The validation split is not yet formalised

**Severity: High · Likelihood: Low · Status: Open — closes in Milestone 3**

- **Mitigation:** Lock the cutoff in `config.yaml` before any model is trained, and derive every
  threshold and encoding statistic on the training slice alone.
- **Confidence:** High in the candidate cutoff of `2025-09-01`.
- **Evidence:** It is the most recent data and gives a two-month hold-out matching the two-month
  prediction horizon. September and October also happen to carry a market regime close to the
  validation window (0.89 and 0.96 vs. 0.92 and 0.93) — a confirmation, deliberately not the
  reason, since selecting a cutoff because it reproduces the validation feature distribution
  would be leakage.
- **What would change my mind:** A hold-out too small to separate models reliably would argue for
  rolling-origin evaluation over a single cutoff.

---

## R9 — A possible quarter-end seasonal effect is unconfirmed

**Severity: Low · Likelihood: Unknown · Status: Open — tested in Group E**

- **Mitigation:** Test the pattern properly in Group E before adding any quarter-end feature.
- **Confidence:** Low — three data points do not make a pattern.
- **Evidence:** The Flatbed premium over Dry Van sits at 7.3%–7.75% in seven months but jumps to
  10.43%, 10.58% and 10.78% in March, June and September — the last month of every quarter. Reefer
  shows a weaker echo (13.74%, 13.95%, 13.84% against ~12.4% otherwise). Monthly premium standard
  deviation: Flatbed 1.52pp, Reefer 0.66pp. There is no December in the training data to confirm
  it, and December is also a quarter end — so if the effect is real it lands squarely on the
  required forecast.
- **What would change my mind:** A formal test in Group E showing the three months are within
  normal monthly variation would close this; confirmation would add a quarter-end feature and
  change the December chart's expected shape.
- **Group E must also test Dry Van separately.** The pattern was found in the *premium over*
  Dry Van, which is blind to a move in Dry Van itself. The December scenario is Dry Van, so a
  quarter-end effect in the baseline matters more to the deliverable than one in the premium.

---

## Closed

| Risk | Resolution |
|---|---|
| Are the three anomaly populations one upstream defect? | No. Weight corruption and rate anomalies are statistically independent (9 shared rows vs. 4.1 expected, uncorrelated monthly incidence r = -0.023, lane overlap 62 within the permutation null of 55.5 ± 6.3, p = 0.171). Unseen cities are a planned cold-start, not corruption. Recorded as *not established* rather than *ruled out*. |
| Do weights above the legal payload indicate bad data? | No — artifact of the generator's clip at 47,500 lb. |
| Are the extreme rates just long hauls? | No. The top ten run \$6.4–\$11.4 per mile against a \$2.15 median — 3–5× their distance-implied rate. |
