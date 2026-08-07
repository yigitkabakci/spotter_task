# Freight Rate Prediction — Final Report

Spotter ML Engineer assessment. Predicting `posted_rate` for freight loads, with predictions for
`validation.csv` (2025-11-01 → 2025-12-31) and a fixed December what-if scenario.

Repository: `github.com/yigitkabakci/spotter_task`

---

## How to read this report

Every substantive claim below carries one of four labels. The distinction is kept because the
weight a claim can bear depends on how it was arrived at, and collapsing the categories would
overstate the weaker ones.

| label | meaning |
|---|---|
| **[Pre-specified]** | Decided against criteria fixed *before* the result existed. The criteria could not have been chosen to fit the answer. |
| **[Amendment]** | A documented deviation from the pre-registered plan, with its trigger stated. Two exist: A1 and A2. |
| **[Descriptive]** | Describes; does not decide. No thresholds, so no false-positive decisions from examining many subgroups. |
| **[Limitation]** | Stated, not solved. |

**One terminology rule, applied throughout.** `validation.csv` has no target column. There is
therefore no measured validation-set performance anywhere in this report, and none is claimed. All
quoted performance is **Fold-3 hold-out** — the September–October slice of `train-test.csv` held out
during model selection. The true validation metric is computed by Spotter after submission, as
`score.py` states.

---

## 1. Problem and objective

Predict `posted_rate` for freight loads from route, distance, equipment, weight, date and two
market signals. 48,000 labelled rows span 2025-01-01 → 2025-10-31; 12,000 unlabelled rows span
2025-11-01 → 2025-12-31. A separate 31-row scenario fixes everything except the date.

The modelling problem is not difficult in the usual sense — `distance` explains most of the
variance. The interesting problems are all structural: the evaluation must be time-ordered, one of
the two market signals turns out to be unusable in the prediction window, and roughly 1.4% of the
data is injected noise that dominates any squared-error metric.

---

## 2. Data and the temporal split **[Pre-specified]**

`validation.csv` begins the day after `train-test.csv` ends, with zero overlapping days. A random
k-fold would train on the future and would not resemble deployment, so the internal evaluation is
time-ordered: **rolling origin, expanding training window, three folds, a two-month horizon
matching the two-month prediction window.**

| fold | train | validate | rows (train / validate) |
|---|---|---|---|
| 1 | Jan 1 → Apr 30 | May 1 → Jun 30 | 19,110 / 9,696 |
| 2 | Jan 1 → Jun 30 | Jul 1 → Aug 31 | 28,806 / 9,671 |
| 3 | Jan 1 → Aug 31 | **Sep 1 → Oct 31** | 38,477 / **9,523** |

**Model selection is decided on fold 3.** Folds 1 and 2 are stability evidence, not deployment
estimates — and that was verified rather than assumed:

| window | mean `market_index` | gap vs. deployment | KS vs. deployment |
|---|---|---|---|
| fold 1 (May–Jun) | 1.2910 | +39.3% | 0.9999 |
| fold 2 (Jul–Aug) | 1.0929 | +17.9% | 0.5369 |
| **fold 3 (Sep–Oct)** | **0.9259** | **-0.11%** | **0.053** |
| deployment (Nov–Dec) | 0.9269 | — | — |

Fold 1's KS statistic of 0.9999 means its market distribution barely overlaps the prediction
window; its error says something about stability and nothing about deployment.

**The leakage point worth stating.** The cutoff of 2025-09-01 was chosen on recency and
horizon-matching grounds — it is the most recent data and gives a two-month hold-out. The regime
match above was measured *afterwards*, as a confirmation. Selecting a cutoff *because* it
reproduces the prediction period's feature distribution would itself be validation leakage.

After selection, the final model is retrained on **all 48,000 rows** of `train-test.csv`. That is
not a relaxation of the fold discipline: fold discipline exists to protect held-out rows during
selection, and at final training there are none.

*Evidence: `README.md` "Validation strategy"; `config.yaml` `split:`; `reports/report_notes.md` N1;
`src/freight_rate/validation.py` with 20 tests in `tests/test_validation.py`.*

---

## 3. Feature and target decisions **[Pre-specified]**

### 3.1 The target is modelled in log space

Not because the target is skewed, but because the pricing process is multiplicative. Three
independent confirmations, all measured before any model existed:

1. The coefficient of variation is flat at 0.21–0.29 across every distance bucket above 250 miles,
   while absolute residuals fan out with distance.
2. The equipment premium is constant across haul length — Reefer 12.73%–13.13%, Flatbed 8.06%–8.78%
   from the shortest bucket to the longest.
3. The weight curves for the three equipment types run parallel: +7.6%, +7.8%, +7.3% from the
   lightest decile to the heaviest.

Three separate effects that all compose as multipliers. Supporting figures: skewness 1.90 → -0.49 in
log space; log-log correlation with distance 0.967 against 0.909 raw.

Because fitting on `log(y)` with a squared loss estimates the conditional mean of the log, simply
exponentiating lands near the conditional *median* in dollars — low for a right-skewed target. A
**Duan smearing correction** was adopted for this (experiment E8, section 4.3).

### 3.2 Features included

| feature | note |
|---|---|
| `distance` | Raw. Power law: `rate ≈ 5.21 × distance^0.871`. Dominant predictor |
| `equipment` | Flatbed +8.3%, Reefer +13.0% over Dry Van, constant across haul length |
| `weight` | Repaired with `abs()`; +7.6% across deciles, uncorrelated with distance (ρ 0.004) |
| `was_weight_negative` | The raw sign, preserved rather than discarded |
| `market_index` | Same-day value; joined by date for the December scenario |
| `pickup`, `delivery` | Categorical, handled natively by CatBoost |
| `pickup_lat/lon`, `delivery_lat/lon` | Coarse regional identity only — see 3.4 |
| `quarter_end` | Month-of-quarter == 3. +1.17% for Dry Van after removing the trend |
| missing indicators | For `weight` and `market_index` |

### 3.3 `quote_signal` was rejected, and this is the central finding

The column looked like a rate-per-mile quote — mean 2.06 against a realised median of 2.15 — and
`quote_signal × distance` reproduces the posted rate with a median absolute error of \$56. But the
ratio was three times noisier than using distance alone. Both readings were correct, because they
averaged over populations that do not belong together.

Broken down by month, the share of loads where `quote_signal × distance` reproduces the rate within
±2%:

| Jan | Feb | Mar | Apr | May | Jun | Jul | Aug | Sep | Oct |
|---|---|---|---|---|---|---|---|---|---|
| 92.4% | 92.6% | 93.3% | 7.1% | 6.7% | 94.3% | 6.7% | 9.9% | 93.4% | 6.8% |

The switches land exactly on month boundaries. A fingerprint test — checking whether the column
carries the structures the *rate* carries — showed three regimes, not two:

| regime | months | Reefer/Dry Van | Flatbed/Dry Van | ρ vs. weight | ρ vs. distance |
|---|---|---|---|---|---|
| **Mirror** | Jan, Feb, Mar, Jun, Sep | 1.12–1.15 | 1.07–1.11 | +0.19 to +0.21 | -0.76 to -0.79 |
| **Inverted** | Apr, May, Jul, Oct | 0.87–0.89 | 0.91–0.93 | -0.20 to -0.24 | **+0.77 to +0.79** |
| **Null** | Aug, **Nov, Dec** | 1.00 | 0.99–1.00 | ~0.01 | ~0.01–0.02 |
| *realised rate/mile* | *(reference)* | *1.1297* | *1.0848* | *+0.199* | *-0.7357* |

In mirror months the column *is* the realised rate per mile. In inverted months every sign is
flipped. **The fingerprint needs no target, so it runs on `validation.csv` — and November and
December are both in the null regime.** In the period actually being scored, the feature is
verifiably noise, established without touching a label.

Rejection is therefore not "it did not help". Nine of the ten training months contain a strong
relationship, four of them pointing the wrong way, that does not exist in the two months being
predicted.

**A methodological note worth carrying.** `quote_signal`'s *marginal distribution* is one of the
most stable columns in the dataset — PSI 0.041, median shift 0.22%. A standard drift dashboard
would have waved it through. Drift metrics compare distributions, not relationships; what caught
this was measuring the feature's relationship to the *other features*.

The ±2% cut-off above is a reading aid, not the basis of the classification. The day-level
exact-share is strictly bimodal with **zero days** between 0.20 and 0.80, and the fingerprint
statistics fall into three non-overlapping clusters roughly 0.75 apart.

### 3.4 Two data-quality repairs and two false alarms

**Repaired.** 292 training rows (0.61%) carry a negative `weight`. Their `|weight|` distribution is
indistinguishable from the positive rows on every statistic; the corruption is not clustered on
pickup (p=0.84), delivery (p=0.75), equipment or month after multiple-comparison correction, and it
is not a corrupted batch (uniform along `load_id`, KS p=0.056; 2 adjacent pairs against ~1.8
expected). `abs()` recovers the value; the rows are kept and the sign preserved as a feature.

**False alarm one.** 2,345 rows exceed the 45,000 lb legal payload — but the column is clipped to
[5,000, 47,500] by the data generator, with 1,191 rows sitting exactly on the cap. An artifact, not
an error, and filtering on it would have discarded real loads.

**False alarm two.** Circuity (reported distance ÷ great-circle) reaches 9.6. The extremes are all
short lanes where `distance` is floored at exactly 70 miles while the approximate coordinates place
the cities a few miles apart — Shreveport→New Orleans reports 70 mi against a 7.3 mi great-circle.
Median circuity is 1.18, exactly what real road networks produce. The consequence is a constraint:
**no geometry-derived features.** Coordinates are usable as coarse regional identity only.

*Evidence: `notebooks/01_eda.ipynb` (145 cells, executed); `reports/feature_decision_log.md`
entries C1–C10, D1/D5/D7/D8/D9, X1; `reports/report_notes.md` N2–N6, N11, N14, N21.*

---

## 4. Model selection and the frozen pipeline

### 4.1 The comparison **[Pre-specified]**

Four candidates on identical median-imputed data, three folds, no hyperparameter tuning and no
early stopping. Tuning was excluded deliberately so that algorithm capacity was not confounded with
tuning effort; stopping on a fold's validation set would have made that fold part of training.

| model | fold 1 | fold 2 | **fold 3** |
|---|---|---|---|
| Linear Regression | 421.08 | 405.93 | **434.23** |
| Random Forest | 237.03 | 159.64 | **171.33** |
| LightGBM | 156.27 | 138.24 | **165.91** |
| **CatBoost** | 127.47 | 120.52 | **147.46** |

*(MAE in dollars. These are the E0 comparison figures, measured **before** the smearing correction
was adopted. The frozen pipeline's figure is \$127.06 — see 4.3 and section 5.)*

A difference counted only if it exceeded twice the paired standard error of the difference. CatBoost
led LightGBM by 21.5× SE and Random Forest by 20.9× SE. Under the dual standard adopted later in the
milestone — statistically real **and** at least 5% relative — the Random Forest vs. LightGBM pair
(3.2% relative) is *not* separable; the rest are.

RMSE separated the leaders by only 1.1–1.9% against 11–16% for MAE. Section 6 explains why.

### 4.2 Eleven experiments, two amendments

Every experiment changed exactly one component, with acceptance criteria fixed before it ran.

| # | experiment | verdict |
|---|---|---|
| E0 | model family | **CatBoost selected** |
| E1 | exclude the 2× outlier population from training | rejected — fold-3 MAE +\$6.19 (14.5× SE) |
| E2 | robust (MAE) objective | rejected — fold-3 MAE +\$11.52 (24.9× SE) |
| E3 | time index as a feature | rejected under amendment A2 |
| E4 | detrend, model residual, reattach | rejected under amendment A2 |
| E5 | native NaN, LightGBM | No Change — +0.67% relative, below the 5% gate |
| E6 | native NaN, CatBoost | No Change — +4.18% relative, below the 5% gate |
| E7a | target encoding, Random Forest | adopted for the Random Forest baseline only |
| E7b | target encoding, Linear Regression | No Change — made it 9.22% worse |
| E8 | smearing correction | **adopted into the pipeline** |
| E9 | unseen-city robustness | measurement, no decision |

E1/E2 are worth one sentence: the EDA had recommended robust-loss-on-everything at Medium
confidence, and the measurement overrode the recommendation. That is what the written "what would
change my mind" conditions existed to permit.

E6 is worth another: CatBoost's native NaN handling missed the practical gate at 4.18% against 5%
and was rejected without relaxing the threshold. A near-miss is exactly when a rule proves whether
it means anything.

**Amendment A1 [Amendment].** E1/E2 showed a fold-dependent reversal — both arms beat the reference
by 12–15% on folds 1 and 2 and lost on fold 3 — because both pull predictions toward the conditional
median, deepening an under-prediction that is largest on fold 3. The experiment had therefore
measured outlier policy on top of an uncorrected trend, so its arms differed by more than one
component. E3/E4 were moved ahead. The re-run A1 required proved unnecessary: A2 selected the
no-trend configuration, which is what E1/E2 already ran under — confirmed empirically, as the two
separate executions returned identical fold-3 values.

**Amendment A2 [Amendment].** Both trend arms *passed* the pre-registered fold-3 criterion, cutting
MAE by 33–54× the paired standard error. They were rejected anyway, on a six-origin backtest of the
underlying assumption:

| origin | horizon | actual | trend error | flat error | winner |
|---|---|---|---|---|---|
| 2025-04 | Apr–May | -1.14% | 2.70pp | 0.48pp | flat |
| 2025-05 | May–Jun | +1.03% | 0.78pp | 2.08pp | trend |
| 2025-06 | Jun–Jul | +1.55% | 0.88pp | 2.69pp | trend |
| 2025-07 | Jul–Aug | +0.31% | 2.82pp | 0.72pp | flat |
| 2025-08 | Aug–Sep | +1.65% | 1.19pp | 0.10pp | flat |
| **2025-09** | **Sep–Oct** | **+2.75%** | **0.32pp** | 2.46pp | trend |

Extrapolating the trend won 3 of 6, with a mean absolute error of 1.45pp against 1.42pp for assuming
a constant level. **Fold 3 is the single most favourable of the six origins for this assumption** —
the large fold-3 gain was the luckiest draw, not evidence that extrapolation works. Fold-mean MAE:
131.8 (no trend), 131.2 (time feature), 145.4 (detrend).

The methodological consequence is recorded: the fold-3-is-decisive rule was validated for
*distributional similarity* (the KS test in section 2), and that validation does not transfer to a
*directional extrapolation* decision. A single-fold rule is only as good as what validated it, for
the kind of decision being made.

### 4.3 The frozen pipeline

**CatBoost · `log(posted_rate)` target with Duan smearing · median imputation · native categorical
handling · no trend treatment · no outlier removal · squared loss.**

Hyperparameters: 500 iterations, learning rate 0.05, depth 6, seed 42. Equal-budget settings, not
tuned.

The smearing correction (E8) multiplies the exponentiated prediction by the mean of exp(training
residual). On fold 3 it reduced the absolute bias by 22.38% and MAE by 13.83%, **consistently across
all three folds** — which is what separated it from the trend arms.

| fold | bias, plain `exp` | bias, smeared | MAE, plain | MAE, smeared |
|---|---|---|---|---|
| 1 | -\$45.32 | -\$13.91 | \$127.47 | \$126.39 |
| 2 | -\$91.28 | -\$62.99 | \$120.52 | \$104.60 |
| 3 | -\$121.03 | **-\$93.94** | \$147.46 | **\$127.06** |

*Evidence: `reports/experiment_registry.md`; `reports/protocol_amendments.md`;
`reports/model_comparison.md`; `reports/outlier_ablation.md`; `reports/trend_ablation.md`;
`reports/nan_handling_ablation.md`; `reports/target_encoding_ablation.md`;
`reports/smearing_ablation.md`.*

---

## 5. Performance **[Pre-specified]**

**Fold-3 hold-out, 9,523 rows, frozen pipeline:**

| metric | value |
|---|---|
| **MAE** | **\$127.06** |
| RMSE | \$639.33 |
| median APE | 2.78% |
| mean signed error (bias) | -\$93.94 |

MAE is the primary metric: interpretable in dollars and robust to the injected noise. RMSE is
reported because the scorer's own metric is not disclosed — and section 6 shows why RMSE is close to
uninformative on this data.

Two numbers must not be confused. **\$147.46** is the E0 comparison figure for CatBoost *before* the
smearing correction was adopted, and appears in this report only in that role. **\$127.06** is the
frozen pipeline's Fold-3 hold-out MAE and is the performance figure.

*Evidence: `reports/error_analysis.md` headline; `reports/smearing_ablation.md`.*

---

## 6. Error analysis **[Descriptive]**

### 6.1 Almost all of the error is the injected population

| population | rows | share | MAE | RMSE | share of squared error |
|---|---|---|---|---|---|
| injected noise | 144 | 1.51% | \$3,750.07 | \$5,135.05 | **97.55%** |
| clean | 9,379 | 98.49% | **\$71.43** | **\$100.83** | 2.45% |

And the largest errors are *entirely* that population — of the 10, 25 and 50 worst predictions,
**100% are injected-noise rows** in every case. Not one genuine mispricing appears among them.

On everything except that 1.51%, the model achieves \$71.43 MAE and \$100.83 RMSE against headline
figures of \$127.06 and \$639.33. This is why RMSE barely distinguishes the leading models: it is
mostly a measurement of noise no model could learn.

### 6.2 The remaining bias is a uniform level shift, not a weakness anywhere

Bias as a percentage of the mean rate, by segment:

| dimension | range across segments |
|---|---|
| distance (6 buckets) | -2.79% to -4.52% |
| equipment (3) | -3.48% to -4.04% |
| weight (4 quartiles) | -3.87% to -4.03% |
| market_index (4 quartiles) | -3.45% to -4.52% |

Calibration says the same from the other direction: the ratio of actual to predicted is 1.03–1.05
across **all ten** prediction deciles, with no distortion at the top of the range. After the smearing
correction, what remains is a flat ~4% under-prediction applying to everything equally — the
signature of the residual drift discussed in section 11, not of a model that is bad at some
particular kind of load. Within the fold: September -3.35%, October -4.48%.

### 6.3 The log-target decision holds up on the fitted model

| distance bucket | sd of log residual | sd of dollar error |
|---|---|---|
| 0–250 | 0.14 | \$105 |
| 250–500 | 0.18 | \$269 |
| 500–1,000 | 0.16 | \$366 |
| 1,000–1,500 | 0.16 | \$690 |
| 1,500–2,500 | 0.16 | \$980 |
| 2,500–3,500 | 0.11 | \$818 |

Relative error is flat while absolute error grows nine-fold — the assumption behind the log target,
confirmed after the fact on the model itself rather than only on the raw data.

*Evidence: `reports/error_analysis.md` sections A1–A4, B1, B2; figures `error_by_segment.png`,
`calibration_and_spread.png`.*

---

## 7. Explainability: did the model learn what the EDA measured? **[Descriptive]**

The strongest check available, because the EDA measured these effects from the data *before any
model existed*. SHAP contributions from the final model, converted from log space to percentage
effects:

| effect | EDA measured | model learned | difference |
|---|---|---|---|
| Flatbed premium over Dry Van | 8.30% | 8.25% | -0.05pp |
| Reefer premium over Dry Van | 13.00% | 12.41% | -0.59pp |
| weight, lightest to heaviest decile | 7.60% | 7.79% | +0.19pp |
| market_index, lowest to highest decile | 6.40% | 6.50% | +0.10pp |
| quarter-end lift | 1.98% | 2.28% | +0.30pp |
| origin city spread | 6.40% | 6.47% | +0.07pp |

All six within 0.6 percentage points. The model recovered the documented price structure rather than
fitting something incidental.

**The city result required a correction, and the correction is itself the finding.** Measured against
the `pickup` categorical alone, the model appeared to have learned almost nothing about cities
(0.83% against 6.40%). It had — through **latitude**: `pickup_lat` carries roughly eight times the
mean |SHAP| of `pickup` itself (0.0106 vs 0.0013). Once origin-side contributions are summed the
match is near-exact.

That is the mechanism behind the cold-start result in section 8, observed directly rather than
inferred: **the model prices a city by where it is, not by which city it is.** An unseen city still
receives a sensible regional price.

*Evidence: `reports/explainability.md` sections C1–C3; figures `feature_importance.png`,
`dependence_curves.png`.*

---

## 8. Unseen-city robustness **[Descriptive]**

Eight of the 72 cities — Allentown, Charlotte, Chicago, Jackson, Knoxville, Laredo, Norfolk, San
Diego — appear only in `validation.csv`, entering on 2025-11-01 and persisting. They touch **1,447
rows, 12.06% of the prediction set**. On missing rates, negative-weight rate, median distance, mean
`market_index` and mean `quote_signal` those rows match the rest of validation exactly, so this is a
deliberate cold-start test rather than corruption.

Measured by masking eight mid-volume cities in the training fold — keeping their coordinates,
removing only the identity, which is precisely the situation the real unseen cities create. The
masked cities touched 22.05% of the fold-3 rows, a harder test than the real 12.06%:

| group | rows | baseline MAE | masked MAE | change |
|---|---|---|---|---|
| cities masked | 2,100 | \$167.33 | \$169.48 | **+1.29%** |
| cities intact (control) | 7,423 | \$141.83 | \$140.10 | -1.22% |

**Read as an upper bound, not a point estimate.** The control rows — whose cities were never masked
— moved -1.22%, the same order of magnitude as the +1.29% on the treated rows. A single retrain's
variance is as large as the effect. The conclusion the risk needs survives that caveat: losing a
city's identity entirely costs **at most around 1–2%** on the affected rows. The coarse latitude
features carry essentially the whole load, exactly as section 7 shows.

*Note on configuration: this experiment ran on the pre-smearing pipeline, so its absolute MAE values
correspond to the \$147.46 configuration rather than to \$127.06. The relative comparison — treated
against control — is unaffected, and that comparison is the result.*

*Evidence: `reports/city_robustness.md`; `reports/experiment_registry.md` E9.*

---

## 9. The December scenario **[Descriptive]**

The scenario fixes route (Lexington → Fort Wayne), distance (360 mi), equipment (Dry Van) and weight
(32,000 lb). Only the date moves, so the curve is pure date effect.

**The input file supplies six columns and lacks `market_index` and all coordinates.** Both are
recoverable rather than invented: the coordinates by city lookup from training data (every city maps
to exactly one pair; both December cities appear in training), and `market_index` by **date lookup
from `validation.csv`**, which covers the same December. The index is a market-level quantity — 97.8%
of its variance is between days — so the daily mean has a standard error of 0.00177 against a
between-day spread of 0.0713.

This is a judgement call and is presented as one: it is provided data used at its natural
granularity, not a statistic fitted on the validation set. Without it, a second model restricted to
the December-available features would be required, at a cost of 8.6 points of explained variance.

**What shapes the curve.** Of the fourteen features, exactly **one input varies across the 31 days:
`market_index`**. `quarter_end` is `True` for every December day and contributes a constant level
(+1.4%); everything else is fixed. A caveat carried from the analysis: several constant features show
non-zero SHAP spread across the days, but that is SHAP attributing interactions — a feature whose own
value never changes cannot shape the curve.

Predictions span \$820.88 to \$831.90, a 1.34% swing, peaking on 25 December and troughing on
29 December.

![December chart](figures/december_chart.png)

*Evidence: `reports/explainability.md` D1; `december_predictions.csv`;
`reports/figures/december_chart.png`, produced by `score.py`.*

---

## 10. Reproducibility and test coverage

### 10.1 Deterministic outputs, verified rather than assumed

A fixed seed does not by itself prove determinism, so the whole pipeline was run three times from a
clean state — deleting the model artifact and both outputs each time — and the outputs compared
byte-for-byte.

| evidence | result |
|---|---|
| Clean end-to-end runs | 3 |
| `validation_predictions.csv` SHA256 | `64C8B971…ACDF92` — identical across all three |
| `december_predictions.csv` SHA256 | `815FE49F…DBC5FB` — identical across all three |
| Smearing factor | 1.013132 — identical across all three |
| `score.py` exit code | **0**, both files accepted |
| December chart | regenerated and cross-checked against the CSV: peak 25 Dec \$831.90, trough 29 Dec \$820.88, secondary peak 18 Dec \$830.40 |

*Scope note: determinism was observed on one machine with CatBoost's default thread count. It is
evidence, not a guarantee across hardware.*

### 10.2 Tests

103 tests at the end of Milestone 7; **118 at the end of Milestone 8**, all passing. Branch coverage
on the submission path:

| module | line | branch |
|---|---|---|
| `evaluate.py` | 100% | 100% |
| `features.py` | 95.8% | 92.5% |
| `predict.py` | 97.1% | 85.7% |
| `validation.py` | 98.0% | 100% |

The load-bearing tests are not the ones that raise the percentage. They are: no fold's training rows
may reach into its own validation window; corrupting every validation row must leave the training
side bit-identical (paired with a test proving that check is not vacuous); and a row's own target
must never influence its own target-encoding value.

Coverage was deliberately *not* pursued into `experiments.py` and `models.py`, which serve the frozen
Milestone 5 experiments rather than the submission path. That gap is recorded rather than closed.

### 10.3 Running it

```
python scripts/train.py
python scripts/predict_validation.py
python scripts/predict_december.py
python score.py --predictions validation_predictions.csv --december-predictions december_predictions.csv
```

*Evidence: `README.md`; `reports/test_coverage.md`; `tests/` (118 tests).*

---

## 11. Limitations **[Limitation]**

These came out of a protocol audit conducted before Milestone 5 was closed. None invalidates a
conclusion; together they define how much weight the conclusions can bear.

1. **Amendment A2 rests on a post-hoc analysis.** The six-origin backtest that overturned the
   pre-registered trend decision was chosen *after* the E3/E4 result looked suspicious. It is not
   circular — it measures level-prediction accuracy independently of the MAE it overrides — but it
   was not pre-registered. Mitigating: the trigger was a contradiction visible inside the
   pre-registered output itself, and the direction is conservative, rejecting a treatment that
   *improved* the headline metric. Exposure: 0.7–1.6% of the December level.
2. **The backtest's residual definition contains a look-ahead.** The structural residual it
   extrapolates was defined with coefficients fitted over the whole training period, so each origin
   extrapolates a series partly defined by months after it. Judged small — the coefficients come
   from 46,659 rows and were stable over time — but that is an assessment, not a measurement.
3. **E0–E4 have weaker archival pre-registration than E5–E9.** The experiment registry file was
   created before E5. The earlier designs and criteria were stated in advance in the working record
   but written into a durable artifact only after their results existed. No conclusion depends on
   this: those arms were rejected for being worse, not by a marginal threshold.
4. **Every decision rests on a single decisive fold** of roughly 9,500 rows. Folds 1 and 2 are
   stability evidence, not second opinions. A different two-month window could rank close
   alternatives differently — E1/E2's fold-dependent reversal showed exactly that.
5. **No hyperparameter tuning.** The comparison used equal-budget defaults with a shared estimator
   count and no early stopping, deliberately, so that algorithm capacity was not confounded with
   tuning effort. The selection is therefore conditional: a tuned LightGBM or Random Forest might
   rank differently.
6. **Ablation scope is model-specific.** Every experiment after E0 ran on CatBoost alone (E7 aside,
   which ran on Random Forest and Linear Regression by design). None of those conclusions
   generalises to the other candidates without being measured there.
7. **The cold-start figure is an upper bound.** Masked-city rows degraded 1.29% while untouched
   control rows moved -1.22%; a single retrain's variance is the same size as the effect. The honest
   claim is "at most about 1–2%", not "1.29%".

**A further limitation on the deliverable itself.** The data contains an upward drift of about 0.60%
per 30 days that `market_index` does not account for. Tree models cannot extrapolate a trend, so
December predictions **may** be biased low — the residual ~4% under-prediction in section 6.2 is
consistent with it. Both available treatments were tested and neither was robust enough to adopt
(section 4.2, amendment A2). This is accepted as a limitation rather than solved: adopting a
correction would have traded a known, bounded bias for an unbounded, regime-dependent one.

*Evidence: `reports/report_notes.md` "Limitations — must appear in the final report";
`reports/risk_register.md` R10; `reports/protocol_amendments.md`.*

---

## 12. Conclusion

The model is a CatBoost regressor on a log target with a smearing correction, achieving **\$127.06
MAE on the Fold-3 hold-out** — and \$71.43 on the 98.5% of rows that are not injected noise.

Three things are worth more than the metric.

**The evaluation is honest about what it can claim.** The split is time-ordered, the decisive fold
was verified to resemble the prediction window rather than assumed to, and no validation-set
performance is claimed anywhere because `validation.csv` carries no labels.

**One feature was rejected on evidence that standard tooling would have missed.** `quote_signal`
passes every drift check with the most stable marginal in the dataset, and is provably noise in
exactly the two months being predicted. Finding that required measuring the feature's relationship
to other features, not its histogram.

**The model learned the structure the data was documented to have.** Six effects measured during
exploratory analysis — before any model existed — are reproduced by the fitted model within 0.6
percentage points, and the mechanism behind the cold-start robustness is directly observable: cities
are priced by geography, not identity.

What is left undone is stated rather than hidden: an unexplained drift that no available treatment
handled robustly, decisions resting on a single decisive fold, and an untuned comparison. Each is
recorded with the evidence that would reopen it.
