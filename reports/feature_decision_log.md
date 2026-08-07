# Feature Decision Log

Running record of what goes into the model and why. Updated at the end of every EDA section;
this is the input to feature engineering in Milestone 4.

Confirmed and Candidate entries carry **Recommendation / Confidence / Evidence / What would
change my mind**. In Milestone 5 each "what would change my mind" becomes an actual check — if
the condition fires, the decision is reopened rather than quietly kept.

**Status: FROZEN at the end of EDA (Milestone 2).** Reopened only if a model result in Milestones
3–5 contradicts a documented decision, in which case the relevant "what would change my mind" line
is the trigger and the change is recorded here rather than made silently.

---

## Methodological note — a single-fold decision rule is only as good as what validated it

Recorded after amendment A2, because it generalises beyond this project.

The "fold 3 is decisive" rule was validated in E0 on **distributional similarity**: a KS test showed
the fold-3 window's `market_index` distribution matches the deployment period almost exactly
(0.9259 vs. 0.9269, KS 0.053) while fold 1 barely overlaps it (KS 0.9999). For a question of the
form *which historical regime most resembles the one we will predict in*, that validation is sound,
and the E0 and E1/E2 decisions rest on it legitimately.

It does **not** transfer to a **directional extrapolation** decision. Whether a trend continues is a
property of the future's *direction*, not of how closely a window's feature distribution resembles
the deployment period — and those two can be uncorrelated. A six-origin backtest showed exactly
that: fold 3 was the single most favourable of six origins for trend extrapolation (0.32pp error
against a 1.45pp average), so the fold-3 result overstated the case by a wide margin.

**Rule for the rest of the project:** before relying on a single fold for a decision, check that
whatever validated that fold speaks to the *kind* of decision being made. Distributional similarity
validates distributional questions. Directional questions need a multi-origin backtest.

## Pipeline architecture (Milestone 4, implemented)

One rule governs the layering, and it is what keeps the four candidate models comparable:

> **`build_features()` produces semantic columns only and performs no encoding.** `pickup`,
> `delivery` and `equipment` come out as plain categorical values. Encoding is chosen *solely*
> inside `make_preprocessor(model_kind)`.

Consequences: every model sees identical information, the model-specific part is one function, and
a reviewer can read the entire set of model-specific choices in a single place.

| step | Linear Regression | Random Forest | LightGBM | CatBoost |
|---|---|---|---|---|
| one-hot (`equipment`, `pickup`, `delivery`) | **required** | **required** | not applied | not applied |
| median imputation (`weight`, `market_index`) | **required** | **required** | **applied** (see D9) | **applied** (see D9) |
| `StandardScaler` | **required** | not applied | not applied | not applied |
| missing indicators | yes | yes | yes | yes |
| raw categorical columns passed through | no | no | yes | yes |

All three learned transformations — imputer medians, one-hot category list, scaler mean/std — live
in one `ColumnTransformer` fitted on `fold.train_index` alone. Deterministic derivations
(`abs(weight)`, `was_weight_negative`, the missing indicators, `quarter_end`) happen in
`build_features` so the schema cannot diverge between train and validation.

`tests/test_fold_safety.py` proves this non-vacuously with a pair of tests: one shows that fitting
scope *does* change the output (so the check has something to catch), the other shows that
corrupting every validation row leaves the training-side output bit-identical.

### December path

`december-chart-inputs.csv` is raised to the `validation.csv` schema *before* the feature pipeline,
so December is not a special case anywhere downstream:

| column | December source |
|---|---|
| `market_index` | `build_market_index_lookup(validation)` — daily mean, keyed by date, returned read-only and passed explicitly into `augment_december()`. `build_features` never touches `validation.csv` |
| `pickup_lat/lon`, `delivery_lat/lon` | `build_city_coordinates(train)` — one pair per city, invariant re-checked at build time |
| `quarter_end` | deterministic from the date; December is a quarter end |
| `was_weight_negative`, missing indicators | constant `False` for the 31 rows |
| anything derived from `quote_signal` | none exists — the feature is rejected (X1) |

Both lookups fail loudly on an unknown date or city rather than emitting a NaN that would later be
imputed away silently.

---

## Confirmed

### C1 — Model the target as `log(posted_rate)`

- **Recommendation:** Fit on the log target; exponentiate before reporting so errors stay in dollars.
- **Confidence:** High
- **Evidence:** Three independent confirmations that the pricing process is multiplicative.
  (1) Coefficient of variation is flat at 0.21–0.29 across every distance bucket above 250 miles
  while absolute residuals fan out with distance. (2) The equipment premium is constant across
  haul length — Reefer 12.73%–13.13%, Flatbed 8.06%–8.78% from the shortest bucket to the longest.
  (3) The weight curves for the three equipment types are parallel (+7.6% / +7.8% / +7.3% lightest
  to heaviest), so the effects compose as multipliers. Supporting: raw skewness 1.90 and excess
  kurtosis 13.3 fall to -0.49 skew in log space; log-log correlation with distance 0.967 vs. 0.909.
- **What would change my mind:** Worse MAE on the chronological hold-out than a raw-target model,
  or systematic under-prediction of high-value loads after back-transformation (retransformation
  bias large enough to need a smearing correction).
- **Outcome (Milestone 5).** The second condition fired and was resolved rather than ignored. The
  log target is retained; retransformation bias was measured at -\$27.07 in-sample and corrected
  with Duan's smearing estimator in experiment E8. The correction cut fold-3 bias by 22.4% and MAE
  by 13.8%, consistently across all three folds, and is now the pipeline default
  (`models.smearing: true`). This is the reopening mechanism working as designed: a written
  condition fired, was measured, and changed the pipeline.

### C2 — `distance` is the primary feature, used as-is

- **Recommendation:** Feed raw `distance`. No transformation for tree models.
- **Confidence:** High
- **Evidence:** Spearman 0.976 with the target; power-law fit `rate ≈ 5.21 × distance^0.871`
  explains the bulk of the variation. Trees model the curvature natively.
- **What would change my mind:** A linear baseline materially outperforming trees, which would
  argue for feeding `log(distance)` instead.

### C3 — Repair `weight` with `abs()`, keep every row, retain the sign as a feature

- **Recommendation:** `weight := abs(weight)`, plus a binary `was_weight_negative`.
- **Confidence:** High
- **Evidence:** 292 negative rows (0.61%). Their `|weight|` distribution is indistinguishable from
  the positive rows (mean 31,724 vs. 31,415, identical quartiles, same 5,000/47,500 bounds) and
  their mean target, distance, market_index and quote_signal are unchanged. Not clustered on
  pickup (p=0.84), delivery (p=0.75), equipment or month after multiple-comparison correction,
  and not a corrupted batch (uniform along `load_id`, KS p=0.056; 2 adjacent pairs vs. ~1.8
  expected).
- **What would change my mind:** `was_weight_negative` showing real predictive power — that would
  mean the corruption carries information and the repair is hiding something.

### C4 — No geometry-derived features

- **Recommendation:** Reject great-circle distance, bearing, circuity and detour features. lat/lon
  may serve only as coarse regional identifiers.
- **Confidence:** High
- **Evidence:** Coordinates are approximate (Philadelphia at lon -72.97 vs. the true -75.16) and
  `distance` is floored at exactly 70 miles. On short lanes the two disagree wildly —
  Shreveport→New Orleans reports 70 mi against a 7.3 mi great-circle, circuity 9.6 — precisely
  where rate-per-mile is most volatile. Median circuity of 1.18 is realistic, so they agree only
  in aggregate.
- **What would change my mind:** Nothing available in this dataset; the coordinates would have to
  be replaced with accurate ones.

### C5 — No filtering on weight magnitude

- **Recommendation:** Do not treat weights above the 45,000 lb legal payload as invalid.
- **Confidence:** High
- **Evidence:** The column is clipped to `[5,000, 47,500]` by the data generator — 1,191 rows sit
  exactly on the upper bound and none fall below the lower one. The 2,345 rows above 45,000 lb are
  an artifact of that cap.
- **What would change my mind:** Nothing; this is a property of the data, not a judgement call.

### C6 — `equipment` as a categorical feature, with no distance interaction

- **Recommendation:** Include `equipment`. Do not add an equipment × distance interaction.
- **Confidence:** High
- **Evidence:** Distance-adjusted premium over Dry Van is +8.3% for Flatbed and +13.0% for Reefer,
  and it barely moves with haul length — Reefer stays within 12.73%–13.13% and Flatbed within
  8.06%–8.78% across every distance bucket. Highest mutual information of any feature against the
  distance-adjusted target (0.363, next best 0.107). Mix is stable train → validation
  (56.7/25.1/18.2% vs. 56.5/25.4/18.1%, chi2 = 0.60, p = 0.739).
- **What would change my mind:** Nothing outstanding. The Mar/Jun/Sep spike that was flagged here
  did turn out to be a real quarter-end effect (Group E), but it is a *time* interaction, not a
  distance one — it became feature C10 and leaves this entry unchanged, as anticipated.

### C7 — `weight` (repaired) as a feature, with no equipment interaction

- **Recommendation:** Include repaired `weight`. No weight × equipment interaction term.
- **Confidence:** High
- **Evidence:** The distance-adjusted rate rises monotonically across weight deciles from 0.952 to
  1.025 — a +7.6% spread, comparable to the Flatbed premium — flattening above ~40,000 lb where the
  top two deciles are indistinguishable (+7.52%, +7.59%). Weight is uncorrelated with distance
  (Spearman 0.004) while correlating 0.326 with the distance-adjusted rate, so it is independent
  information rather than a proxy. The per-equipment weight curves are parallel (+7.6% / +7.8% /
  +7.3%), so weight and equipment compose as separate multipliers.
- **What would change my mind:** A measurable gain from an explicit interaction term on the
  chronological hold-out would reopen the separability claim.

### C8 — `market_index`, joined by date

- **Recommendation:** Include the same-day `market_index`. For the December scenario, look the
  value up by date from `validation.csv` rather than training a second model. No lag features.
- **Confidence:** High
- **Evidence:** It is a genuine market-level quantity — 97.8% of its variance is between days,
  within-day std 0.0249 against a between-day spread of 0.1665. The rate responds
  contemporaneously: lead/lag correlation peaks at lag 0 (0.688); the secondary peaks at ±7 days
  (0.638, 0.687) are day-of-week seasonality, not a lagged response. The response is monotone and
  multiplicative — binned into deciles, the distance-adjusted rate rises from 0.9685 to 1.0307,
  a +6.4% lift. It adds **+8.6 points of R²** to the descriptive decomposition of
  `log(rate_ratio)` (0.6224 → 0.7081), the single largest contribution after equipment and weight.
  All 31 December dates appear in `validation.csv` with at least 159 non-null values each, so the
  daily mean has a standard error of 0.00177 against a between-day spread of 0.0713 — recovery by
  date lookup is precise to three orders of magnitude better than the signal it carries.
  Group F quantifies the drift that comes with it: PSI **0.4994** and KS 0.483, the only input in
  the dataset that drifts materially. The validation range still sits inside the training support
  and the response is monotone, so this is interpolation into a sparsely-populated region rather
  than extrapolation — but it is why risk R2 stays open.
- **What would change my mind:** The regime shift biting harder than expected — if hold-out error
  concentrates on the lowest `market_index` decile, the feature is extrapolating and may need
  clipping or removal. Also: if the date-lookup for December is judged to overstep, the fallback is
  a second restricted model, which the decomposition says costs 8.6 points of explained variance.

### C9 — `pickup` and `delivery` as categorical features, with latitude as the unseen-city fallback

- **Recommendation:** Include both cities as categoricals. Include coarse `pickup_lat` /
  `delivery_lat` (and optionally longitude) so that a city absent from training still receives a
  regional price level. Do **not** build a lane-level categorical.
- **Confidence:** High
- **Evidence:** Measured on the structural residual (equipment, weight and `market_index` removed;
  sd 4.0%), origin effects span -3.63% to +2.81% and destination effects similarly. Estimated
  separately on the first and second halves of the year they agree at **r = 0.9904** and 0.9905,
  against a shuffled-label null whose 97.5th percentile is 0.278 — structural, not fitted noise.
  The two city effects explain **37.1%** of the residual variance. The effect is geographic: origin
  price level correlates **-0.858 with latitude** and -0.485 with longitude, so latitude alone
  accounts for roughly three quarters of the variance across cities. Since the eight unseen cities
  still carry coordinates in `validation.csv`, this is a **candidate** fallback for the 12.06% of
  the prediction set that no city-level encoding can cover — partial mitigation of R4, not a
  resolution of it, since the remaining quarter of the variance is precisely the city-specific part.
  Its real effectiveness is settled by the Milestone 5 masking check. It is also the one use of
  lat/lon that C4 permits (regional identity, not derived geometry).
- **What would change my mind:** If a lane-level or target-encoded scheme beats city categoricals
  on the chronological hold-out, or if masking cities in the Milestone 5 robustness check shows the
  latitude fallback failing to hold up.

### C10 — Quarter-end indicator (month-of-quarter == 3)

- **Recommendation:** Include a binary quarter-end feature. Not month-of-year — the effect is
  specifically the third month of each quarter.
- **Confidence:** High
- **Evidence:** Fitting a linear trend and a quarter-end dummy together separates two effects that
  were previously confounded: quarter-end is **+1.98%** overall (t = 57.1) and **+1.17% for Dry
  Van** (t = 26.1), with Flatbed +3.84% and Reefer +2.44%. The neighbour comparison — each
  quarter-end month against the two either side, which cancels a slow trend by construction —
  agrees: March +1.88%, June +2.30%, September +1.83%. Month-of-quarter effects are -0.53%,
  -0.95%, **+1.65%**, so it is the third month specifically. The effect also survives the
  confound that worried Group C: the quarter-end months {3, 6, 9} are a subset of the
  `quote_signal` mirror months {1, 2, 3, 6, 9}, but January and February show no lift.
  **December is a quarter-end month**, so omitting the feature would be expected to bias the
  December chart low by roughly that amount — an expectation to confirm in Milestone 5, not a
  measured result.
- **What would change my mind:** The effect failing to appear in a hold-out period, which would
  suggest it was a training-window artifact rather than seasonality.

---

## Candidate

### D1 — Categorical encoding for city / lane, with an explicit unseen path

- **Recommendation:** Native categorical handling (LightGBM/CatBoost) or target encoding with a
  defined fallback for unseen categories. **This entry now carries the whole mitigation for R4** —
  the decision is that no city-holdout validation protocol is added; the primary split stays purely
  time-based. Verification is a single one-off robustness check in Milestone 5 after the final
  model is chosen (mask a few cities, measure the error difference), not a new CV grid.
- **Confidence:** High that a fallback is required; **Low** on which encoding wins. Which *features*
  to encode is settled (C9: cities yes, lanes no); only the encoding scheme is open.
- **Evidence:** 8 of 72 cities appear only in `validation.csv`, and they touch **1,447 rows —
  12.06% of the prediction set**. They enter on 2025-11-01 and persist, with every other
  characteristic matching the rest of validation. Group E removed the escape route that was
  originally noted here: city information does *not* add little — the two city effects explain
  37.1% of the structural residual variance — so the unseen-category path is genuinely needed.
- **What would change my mind:** Nothing about whether a fallback is required. On the scheme: if
  native categorical handling and target encoding perform equivalently on the chronological
  hold-out, take the native handling as the simpler option.

### D8 — Target encoding for `pickup` / `delivery` *(Milestone 5 ablation)*

- **Recommendation:** **Not included in the primary pipeline.** May be added as a fold-safe
  out-of-fold target encoding in Milestone 5 if Random Forest / Linear Regression performance lags
  significantly behind CatBoost / LightGBM.
- **Confidence:** Medium that one-hot is sufficient for the comparison's purpose.
- **Evidence:** One-hot on 72+72 cities gives Linear Regression everything it needs on 38k training
  rows. Random Forest is the one that pays: with `max_features="sqrt"` it samples ~12 of ~154
  columns and will rarely select a specific city dummy. That cost is accepted deliberately — the
  baselines exist to bound the problem, not to win it — and taking it keeps the largest leakage
  surface in the project out of the primary pipeline entirely.
- **Fold-safe implementation if it is added:** an inner out-of-fold scheme. Within
  `fold.train_index`, split into K inner folds; encode each inner-validation slice using target
  means computed on the other K-1 inner slices, with smoothing toward the global training mean for
  low-count cities. Fit the final encoder on all of `fold.train_index` and apply it to
  `fold.validation_index`. No target value from a row ever contributes to that row's own encoding.
- **What would change my mind:** Random Forest trailing CatBoost or LightGBM by a margin that
  diagnostics attribute to one-hot sparsity rather than to model capacity.

### D9 — Native NaN handling for LightGBM and CatBoost *(Milestone 5 ablation)*

- **Recommendation:** Not used in the primary comparison. All four models receive the same
  median-imputed data with missing indicators; native NaN handling is measured afterwards as a
  separate ablation.
- **Confidence:** High that this is the right comparison design.
- **Evidence / rationale:** Native *categorical* handling is an unavoidable capability difference —
  Linear Regression and Random Forest cannot consume raw categories at all, so one-hot is forced.
  Native *NaN* handling is avoidable. Letting both vary at once would turn "which model won" into
  "which model plus which preprocessing won", which is precisely the question an explainable model
  selection has to be able to answer.
- **What would change my mind:** The ablation showing a material gain — in which case it is adopted
  for the final model with the difference stated explicitly, rather than smuggled into the headline
  comparison.

### D7 — Lane-level features

- **Recommendation:** Do not build a lane categorical for now. Revisit only if city features
  underperform on the hold-out.
- **Confidence:** Medium
- **Evidence:** After removing both city effects, lane-level leftovers have a standard deviation of
  0.0154 against 0.0072 expected under pure noise — a ratio of 2.14, so genuine lane-specific
  structure exists. But it is worth roughly 1.4% on the rate against 1.7% for a single city effect,
  and there is nowhere near the data to estimate it: of 4,013 lanes the median carries 10 loads,
  only 67 have 30 or more, and 22.5% of loads run on lanes with fewer than 10 observations.
  Direction can be ignored — a lane's effect correlates 0.839 with its reverse and the mean gap
  between directions is 1.25% against a 2.89% spread.
- **What would change my mind:** A high-volume-lane-only feature (say, lanes with ≥30 loads, 4.7%
  of the data) showing a measurable hold-out gain would justify a partial version.

### D5 — Time-index feature (the trend question)

*Seasonality is settled — it became C10. This entry now covers only the open question of how, or
whether, to represent elapsed time.*

- **Recommendation:** Undecided by design. Compare a time-index feature against detrend-and-restore
  on the chronological hold-out in Milestone 5; see risk R10.
- **Confidence:** Low
- **Evidence:** `market_index` is strongly seasonal (0.93 January → 1.30 May → 0.89 September),
  so time carries real structure. Day-of-week seasonality is now visible directly: the lead/lag
  correlation between the daily index and the distance-adjusted rate shows secondary peaks at ±7
  days (0.638, 0.687) against troughs at ±3–4 days, and the recoverable December daily index
  oscillates on a clean weekly cycle. The December scenario varies *only* by date, making temporal
  features the sole driver of that chart.
- **What would change my mind:** A flat December chart would suggest the model has learned no
  usable temporal signal, forcing a rethink.

---

## Rejected

### X1 — `quote_signal`

- **Recommendation:** Exclude entirely. Do not include it, do not include a regime-indicator
  version of it.
- **Confidence:** High
- **Evidence:** It is a load-level quantity (only 19.7% of its variance is between days), and it
  switches behaviour on month boundaries between three regimes:

  | regime | months | Reefer/Dry Van | Flatbed/Dry Van | ρ vs. weight | ρ vs. distance | rows reproducing the rate ±2% |
  |---|---|---|---|---|---|---|
  | Mirror | Jan, Feb, Mar, Jun, Sep | 1.12–1.15 | 1.07–1.11 | +0.19 to +0.21 | -0.76 to -0.79 | 92–94% |
  | Inverted | Apr, May, Jul, Oct | 0.87–0.89 | 0.91–0.93 | -0.20 to -0.24 | +0.77 to +0.79 | 7–7.1% |
  | Null | Aug, **Nov, Dec** | 1.00 | 0.99–1.00 | ~0.01 | ~0.01–0.02 | 9.9% (Aug) |
  | *realised rate/mile* | *reference* | *1.1297* | *1.0848* | *+0.199* | *-0.7357* | — |

  In mirror months `quote_signal` **is** the realised rate per mile, matching the reference on all
  four statistics. In inverted months every sign is flipped. The fingerprint requires no target, so
  it runs on `validation.csv`: **November and December are both null-regime**, returning 0.9986 /
  1.0004 on the equipment ratios and ~0.01 on both correlations. In the period actually being
  scored, the feature is verifiably noise.

  This also explains why mutual information (0.107, sign-blind) and the linear decomposition
  (+0.0004 R², a single coefficient averaging +0.78 and -0.78) disagreed so sharply. Excluding it
  costs nothing measurable: with `market_index` present it adds +0.0018 R².

  One more reason this entry matters beyond the feature itself: `quote_signal`'s **marginal
  distribution is stable** — PSI 0.041, median shift 0.22%, among the most stable columns in the
  dataset (Group F). Standard drift monitoring would have waved it through. Marginal drift metrics
  compare distributions, not relationships; a feature whose histogram is unchanged while its
  relationship to the target inverts and then vanishes passes PSI and KS without a flicker.

- **Why rejection rather than conditional use:** Keeping it is worse than neutral. Nine of ten
  training months carry a strong relationship — four of them inverted — that does not exist in the
  two months being predicted. Rejection also keeps the Milestone 3 split clean: a model relying on
  it would need an August-like (null-regime) hold-out, which fights a recency-based cutoff.
- **What would change my mind:** A Milestone 5 comparison in which a model including
  `quote_signal` beats one without it **on August specifically** — August being the only
  null-regime training month and therefore the only honest proxy for the prediction window. Absent
  that, the decision stands. A finding that the regime is predictable *forward* in time (it is not:
  the switch dates show no periodicity across 2025-04-01, 06-01, 07-01, 09-01, 10-01) would also
  reopen it.

| Feature / choice | Why |
|---|---|
| Great-circle distance, bearing, circuity, detour ratio | Coordinates are approximate and `distance` is floored at 70 mi (C4) |
| Rate-per-mile as the model target | Distance errors would compound and the metric stops being interpretable; RPM stays an analysis lens only |
| Dropping the 292 negative-weight rows | The values are recoverable; discarding 0.6% of rows for a fixable sign flip is a bad trade (C3) |
| Filtering weights above 45,000 lb | Artifact of the generator's clip, not a data error (C5) |
| Forcing the distance relationship through the origin | Descriptive fit implies a \$268 base charge at zero miles |
| equipment × distance interaction | Premium is constant across haul length (Reefer 12.73–13.13%, Flatbed 8.06–8.78%) |
| Day-of-week as a price feature | Whole weekly swing is -0.19% to +0.24% once `market_index` is removed; the ±7-day signal in Group D was the index's own weekly cycle |
| Directional lane features | A lane's effect correlates 0.839 with its reverse; mean gap 1.25% against a 2.89% spread |
| weight × equipment interaction | Per-equipment weight curves are parallel (+7.6% / +7.8% / +7.3%) |

---

## Unknown

| Question | Resolved in |
|---|---|
| Outlier policy: robust loss on all data vs. excluding the 2× population from training | Milestone 5, by measured comparison on the chronological hold-out |
| ~~Whether a second model is needed for the December feature subset~~ | **Resolved in Group D — no.** `quote_signal` is rejected outright, and `market_index` is recoverable for all 31 December dates by lookup from `validation.csv` |
| Which categorical encoding wins for city / lane | Milestone 4 |
| ~~Whether the Mar/Jun/Sep spike is real quarter-end seasonality~~ | **Resolved in Group E — yes.** Survives detrending and the regime confound; +1.17% for Dry Van (see C10) |
| How to handle the +0.60%/30-day drift: time-index feature (trees clamp at the last level seen) vs. detrend-and-restore (explicit extrapolation) vs. ignore. Whether it biases December predictions at all is unmeasured | Milestone 5, by measurement — see risk R10 |
| Imputation strategy for `weight` and `market_index` under a doubled missing rate | Milestone 4 |
