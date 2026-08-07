# Experiment Registry

Every Milestone 5 experiment, with its hypothesis and decision criteria **recorded before it
runs**. Thresholds are never adjusted after seeing a result; when an experiment fails its criteria
the outcome is written down as **No Change** rather than reworked into a new experiment.

Deviations from this registry are recorded in `reports/protocol_amendments.md`, with the trigger
stated. Two exist so far (A1, A2), both prompted by a measured confound rather than by a
disappointing number.

## Standing rules

- **One variable per experiment.** Every arm differs from its control by exactly one component.
- **Fold 3 decides.** Folds 1 and 2 are stability evidence. Validated for *distributional*
  questions by the KS test in E0; see the methodological note in `feature_decision_log.md` for why
  that validation does not transfer to directional ones.
- **Dual acceptance standard.** A difference must be both statistically real (> 2x the paired
  standard error of the difference) and practically material (>= 5% relative MAE). Statistical
  significance alone is never sufficient.
- **All metrics in dollars.** The model fits `log(posted_rate)`; predictions are exponentiated
  before any metric sees them.
- **Every arm scores the whole validation slice** of its fold, so comparisons are paired row by row.

---

## Completed

### E0 — primary model comparison · **CatBoost selected**

| | |
|---|---|
| Single variable | model family |
| Hypothesis | gradient boosting beats the linear and bagging baselines |
| Acceptance | fold-3 MAE difference > 2x paired SE |
| Result | CatBoost \$147.46 < LightGBM \$165.91 < Random Forest \$171.33 < Linear \$434.23. All six pairs separable; the narrowest (forest vs. lightgbm, \$5.43, 4.75x SE) is statistically real but practically marginal at 3.2% |
| Note | RMSE separates the leaders by only 1.1–1.9% against 11–16% for MAE — 96.3% of squared error comes from 1.51% of rows |

### E1 — outlier policy, training-set exclusion · **rejected**

| | |
|---|---|
| Single variable | training rows (rows beyond 2x / 0.5x of the distance-implied rate excluded from training only) |
| Hypothesis | removing unlearnable noise improves the fit |
| Result | fold-3 MAE +\$6.19 (14.5x SE) — **worse**. Won on folds 1 and 2 by 12–15%; see A1 |

### E2 — outlier policy, robust loss · **rejected**

| | |
|---|---|
| Single variable | objective (squared -> absolute) |
| Hypothesis | a robust loss achieves the same without discarding data |
| Result | fold-3 MAE +\$11.52 (24.9x SE) — **worse**. Contradicts the EDA Group B recommendation; the measurement overrode it |

### E3 — trend as a feature · **rejected under amendment A2**

| | |
|---|---|
| Single variable | a time index the model can split on |
| Result | passed the pre-registered fold-3 rule (MAE -\$36.21, 54.1x SE; bias -121.03 -> -53.09) but failed the six-origin backtest that A2 introduced. Fold-mean MAE 131.2 vs. 131.8 for the control |

### E4 — detrend, model residual, reattach · **rejected under amendment A2**

| | |
|---|---|
| Single variable | target transform |
| Result | eliminated the fold-3 bias (+\$2.02) but cost 65% MAE on fold 2. Fold-mean MAE 145.4 — the worst of the three arms |

---

### E5 / E6 — native NaN handling · **No Change** (both)

Criteria applied exactly as registered below; no threshold was adjusted after seeing the numbers.

| model | imputed MAE | native MAE | change | relative | paired SE | ratio | gate (a) >2x SE | gate (b) >=5% | verdict |
|---|---|---|---|---|---|---|---|---|---|
| LightGBM | \$165.91 | \$164.80 | -\$1.11 | +0.67% | \$0.51 | 2.2x | pass | **fail** | **No Change** |
| CatBoost | \$147.46 | \$141.29 | -\$6.17 | +4.18% | \$0.34 | 18.1x | pass | **fail** | **No Change** |

CatBoost missed the practical gate at 4.18% against 5%. It stays rejected: the dual standard
exists precisely so that a statistically overwhelming but practically marginal result does not
change the pipeline, and relaxing a threshold after seeing a near-miss would empty the rule of
meaning.

**The secondary diagnostic contradicts the hypothesis, and that matters more than the near-miss.**
On fold 3, of the 138 affected rows (1.45%):

| model | affected rows, imputed | affected rows, native | unaffected, imputed | unaffected, native |
|---|---|---|---|---|
| LightGBM | \$119.14 | \$129.70 (+8.9% **worse**) | \$166.60 | \$165.32 |
| CatBoost | \$103.63 | \$125.80 (+21.4% **worse**) | \$148.10 | \$141.52 |

Native NaN handling made the rows that actually had missing values **worse**, for both models. The
global improvement came from rows with no missing value at all — so it is not missing-value
handling, it is a side effect of altering the numeric representation and with it the tree
structure. The effect is also inconsistent across folds: CatBoost gained 4.0% on fold 1, lost 0.3%
on fold 2, gained 4.2% on fold 3.

Even had the 5% gate been cleared, the mechanism check would have made adoption indefensible.

**Correction to the pre-registered expectation.** The registry predicted No Change and gave
arithmetic for it: the effect could only come from ~3% of rows, so a 5% total improvement would
need ~\$247 per affected row. The prediction was right and the reasoning was wrong — the effect did
not come from the affected rows at all. Recorded because a right answer from a false premise is
worth flagging.

### E7a — target encoding, Random Forest · **ADOPT**

All three pre-registered gates passed. The encoder was verified against leakage first
(`tests/test_encoding_leakage.py`, 10 tests, all passing).

| | one-hot | target encoding | change | relative | paired SE | ratio |
|---|---|---|---|---|---|---|
| fold-3 MAE | \$171.33 | **\$147.53** | -\$23.81 | **+13.89%** | \$0.78 | **30.6x** |

Attribution (gate c) — improvement by city exposure in the training fold:

| bucket | one-hot MAE | target MAE | improvement |
|---|---|---|---|
| **rarest 25%** | \$179.82 | \$145.47 | **+19.10%** |
| q2 | \$187.04 | \$164.89 | +11.84% |
| q3 | \$148.08 | \$126.00 | +14.91% |
| **most common 25%** | \$170.31 | \$153.69 | **+9.76%** |

The gain concentrates on rare cities exactly as the hypothesis predicted (+19.10% against +9.76%),
so the mechanism story holds: Random Forest's shortfall was one-hot sparsity, not model capacity.

### E7b — target encoding, Linear Regression · **No Change**

| | one-hot | target encoding | change | relative | paired SE | ratio |
|---|---|---|---|---|---|---|
| fold-3 MAE | \$434.23 | \$474.27 | **+\$40.05** | **-9.22%** | \$2.12 | 18.9x |

Target encoding made Linear Regression **worse**, and worse on every exposure quartile (-11.92% on
the rarest, -3.88% on the most common). All three gates fail.

This is the registered hypothesis confirmed rather than contradicted: the failure mechanism is
feature subsampling, which Random Forest does and Linear Regression does not. Collapsing 144
dummies into two numbers removes information a linear model was using perfectly well.

**Adoption decision, from measurement rather than extension:** target encoding is adopted for
**Random Forest only**. Not for Linear Regression — measured and rejected. Not for LightGBM or
CatBoost — they consume categoricals natively, the question does not arise for them, and extending
a result by default is what this registry exists to prevent.

### Correction to a pre-registered claim

The E7a entry below states: *"This cannot change model selection. CatBoost leads Random Forest by
16%; even a 10% improvement leaves the ranking intact."* **That claim was wrong.** The improvement
was 13.89%, and on the decisive fold the two are now indistinguishable:

| fold-3 | MAE | RMSE | median APE |
|---|---|---|---|
| Random Forest + target encoding | \$147.53 | \$646.15 | **3.39%** |
| CatBoost | \$147.46 | \$645.34 | 3.76% |
| paired difference | +\$0.07 (0.1x SE — **not separable**) | +\$0.81 (0.8x SE — **not separable**) | -0.38pp (9.0x SE — **separable, Random Forest better**) |

Model selection therefore had to be revisited. It was resolved on **stability across folds**, which
is what folds 1 and 2 were reserved for and the legitimate tie-break when the decisive fold does
not separate:

| fold-mean MAE | fold 1 | fold 2 | fold 3 | mean |
|---|---|---|---|---|
| Random Forest + target encoding | \$176.27 | \$122.49 | \$147.53 | **\$148.76** |
| CatBoost | \$127.47 | \$120.52 | \$147.46 | **\$131.82** |

CatBoost is far stronger on fold 1, the fold with the least training data (19,110 rows) — target
encoding needs volume to estimate city means, and degrades without it. CatBoost also carries no
target-encoding leakage surface. **CatBoost stands as the selected model**, now on stability and
simplicity rather than on a fold-3 margin that no longer exists.

---

## Pre-registered, not yet run

### E5 — native NaN handling, LightGBM

| | |
|---|---|
| **Single variable** | median imputation on / off. Missing-indicator columns are **kept in both arms** |
| **Participants** | LightGBM only. Linear Regression and Random Forest cannot consume NaN — a capability constraint, so they stay on the imputed pipeline permanently |
| **Control** | current pipeline: median imputer fitted on `fold.train_index`, plus indicators |
| **Treatment** | numeric columns passed through with NaN intact, plus the same indicators |
| **Hypothesis** | LightGBM's native missing-value handling beats a median imputed on the training fold |
| **Acceptance** | fold-3 paired MAE improvement > 2x paired SE **and** >= 5% relative |
| **Rejection** | either criterion unmet -> **No Change**, recorded with the measured numbers |
| **Reporting** | fold-wise MAE, RMSE, median APE with bootstrap SE; fold-3 paired difference, paired SE, SE ratio and relative effect (%) |
| **Secondary (non-decisive)** | MAE restricted to rows with a missing `weight` or `market_index` — roughly 280 rows in the fold-3 validation slice. This is where any effect must live |
| **Expected outcome** | **No Change.** Stated in advance: ~3% of fold-3 validation rows are affected, so a 5% total MAE improvement would require ~\$247 of improvement per affected row against a \$147 average error. The threshold is arithmetically out of reach. The experiment is a confirmatory measurement, not a search |
| **Risks** | Interpreting a small measured difference as meaningful. Guarded by the relative-effect gate, which was fixed before the run |

### E6 — native NaN handling, CatBoost

Identical to E5 in every respect, applied to CatBoost. Same control, treatment, hypothesis,
acceptance rule, rejection rule, reporting, secondary diagnostic, expected outcome and risks.

### E7a — target encoding for Random Forest

| | |
|---|---|
| **Single variable** | encoding of `pickup` and `delivery` (one-hot -> out-of-fold target encoding). `equipment` stays one-hot — three levels, no sparsity problem |
| **Control** | current one-hot pipeline for Random Forest |
| **Treatment** | fold-safe OOF target encoding, procedure below |
| **Hypothesis** | Random Forest's shortfall against the tree leaders is an artifact of one-hot sparsity, not of model capacity. With `max_features="sqrt"` it samples ~12 of ~154 columns and rarely selects any specific city dummy |
| **Trigger** | already fired. Fold-3 gap to the best tree model: 20.9x paired SE (gate: > 2x) and 16.2% relative (gate: > 5%). Attribution pre-check passed — the RF/CatBoost gap widens monotonically as city exposure falls: 6.2%, 14.9%, 16.6%, **28.8%** across exposure quartiles |
| **Acceptance** | **all three**: (1) fold-3 paired MAE improvement > 2x paired SE; (2) >= 5% relative MAE improvement; (3) attribution — the MAE improvement in the rarest city-exposure quartile exceeds the improvement in the most common quartile |
| **Rejection** | any criterion unmet -> **No Change** |
| **Stake, stated in advance** | This cannot change model selection. CatBoost leads Random Forest by 16%; even a 10% improvement leaves the ranking intact. The value is explanatory — whether the baseline's gap is an encoding artifact or a capacity limit |
| **Risks** | The largest leakage surface in the project. Guarded by a test that corrupts one city's targets and asserts that the encoding of that city's own training rows is unchanged. The power-law fit inside the inner folds is a second fitted statistic and is covered by the same test. The smoothing constant is fixed at 20 and never tuned |

### E7b — target encoding for Linear Regression

| | |
|---|---|
| **Single variable** | as E7a, applied to Linear Regression against its own one-hot control |
| **Hypothesis** | **No effect expected.** The failure mechanism proposed for Random Forest is feature subsampling, which Linear Regression does not do — it estimates all coefficients simultaneously, and 144 dummies on 38k rows is not a sparsity problem |
| **Why run it** | To answer "which models should adopt target encoding" from measurement rather than by extension. Adoption is decided per model on its own result; a success in E7a does **not** propagate to Linear Regression by default |
| **Acceptance / rejection** | identical to E7a |
| **Risks** | as E7a |

#### Out-of-fold target encoding procedure (E7a and E7b)

Everything happens inside `fold.train_index`:

1. Split `fold.train_index` into **K = 5 inner folds**, seeded, random.
2. Encode each inner-validation slice using target statistics computed on the other four. No row's
   own target ever contributes to its own encoding.
3. The encoded quantity is `log(rate_ratio)` — the target with the distance effect removed — with
   the power law fitted on the inner-training slice. Not the raw target: a city's raw mean rate
   largely encodes its typical haul length rather than its price level, and the EDA measured city
   effects on the distance-adjusted residual, where they are stable at r = 0.990 across half-years.
4. Smoothing: `(sum_c + m * global_mean) / (count_c + m)` with **m = 20, fixed and never tuned**.
5. Unseen city -> the global training mean. This is the cold-start path.
6. For the outer validation slice, the encoder is refitted on **all** of `fold.train_index` and
   applied to `fold.validation_index`.

Inner folds are random rather than chronological on purpose. What the inner OOF prevents is a row
seeing its own target; temporal discipline is enforced at the outer layer, where the encoder used
for prediction is fitted on a training window entirely prior to the validation window.

---

## Conditional, not yet triggered

| # | Experiment | Trigger |
|---|---|---|
| E8 | Smearing correction for retransformation bias | E0 showed a mean signed error separable from zero — in-sample bias of -\$27.07 attributes to retransformation. Runs after E5–E7 |
| E9 | City-masking robustness check (risk R4) | Not a model-selection experiment; a measurement taken once, after the final model is fixed |
