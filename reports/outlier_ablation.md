# Experiments E1 / E2 — outlier policy (risk R5)

> ## Final — confound investigated, conclusion unchanged
>
> These are the **pre-registered** results. They were flagged as potentially confounded and are
> now confirmed as final. The history is kept rather than tidied away.
>
> **What was flagged.** Arms B and C beat the reference by 12–15% on folds 1 and 2 and lose on
> fold 3. The mechanism is visible in the bias column: both pull predictions toward the conditional
> median, deepening an under-prediction that is largest on fold 3. This experiment therefore
> measured outlier policy on top of an uncorrected trend (risk R10), so amendment A1 required
> E3/E4 to run first and E1/E2 to be re-run once on the selected trend treatment.
>
> **Why no re-run happened.** Amendment A2 selected T0 — no trend treatment — which is exactly the
> configuration these results already use. Confirmed empirically, not assumed: E1/E2's reference arm
> and E3/E4's T0 arm were separate executions and returned identical fold-3 values (MAE \$147.46,
> bias -\$121.03). A re-run would reproduce this table exactly.
>
> **Final decision:** arm A — squared loss, all training rows.
>
> **Residual uncertainty:** arms B and C won on folds 1 and 2. The decision follows the
> pre-registered rule and picks the simplest option, but the margin is regime-dependent. See R5.

Model: **catboost** (the E0 winner). Conclusions are model-specific and reported as such.

Three arms, each differing from the reference by exactly one component:

| arm | loss | training rows |
|---|---|---|
| A (reference) | squared | all |
| B (E1) | squared | rows beyond 2x / 0.5x excluded **from training only** |
| C (E2) | absolute (MAE) | all |

Every arm scores the entire validation slice of its fold, so comparisons are paired
row by row. The power law defining `rate_ratio` is fitted on training rows alone.

## Fold-wise results

| experiment | model | fold | train_rows | validation_rows | mae | mae_se | rmse | rmse_se | median_ape | median_ape_se | mean_signed_error | mean_signed_error_se |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A_reference | catboost | 1 | 19110 | 9696 | 127.47 | 6.43 | 635.65 | 54.58 | 2.58 | 0.03 | -45.32 | 6.38 |
| A_reference | catboost | 2 | 28806 | 9671 | 120.52 | 6.14 | 629.34 | 56.82 | 2.69 | 0.03 | -91.28 | 6.26 |
| A_reference | catboost | 3 | 38477 | 9523 | 147.46 | 6.66 | 645.34 | 55.62 | 3.76 | 0.03 | -121.03 | 6.65 |
| B_exclude_outliers | catboost | 1 | 18835 | 9696 | 108.89 | 6.48 | 634.37 | 55.17 | 1.93 | 0.02 | -72.48 | 6.33 |
| B_exclude_outliers | catboost | 2 | 28407 | 9671 | 115.23 | 6.12 | 627.58 | 57.04 | 2.59 | 0.02 | -89.09 | 6.25 |
| B_exclude_outliers | catboost | 3 | 37945 | 9523 | 153.65 | 6.65 | 646.71 | 55.59 | 4.11 | 0.03 | -130.35 | 6.65 |
| C_robust_loss | catboost | 1 | 19110 | 9696 | 108.19 | 6.48 | 633.63 | 55.23 | 1.95 | 0.03 | -68.09 | 6.32 |
| C_robust_loss | catboost | 2 | 28806 | 9671 | 115.26 | 6.13 | 627.60 | 57.01 | 2.57 | 0.02 | -88.26 | 6.25 |
| C_robust_loss | catboost | 3 | 38477 | 9523 | 158.97 | 6.65 | 648.20 | 55.43 | 4.30 | 0.03 | -135.78 | 6.65 |

## Decision (fold 3, against the reference)

| arm | metric | arm | reference | difference | paired SE | ratio | verdict |
|---|---|---|---|---|---|---|---|
| B_exclude_outliers | mae | 153.65 | 147.46 | +6.19 | 0.43 | 14.5x | separable |
| B_exclude_outliers | rmse | 646.71 | 645.34 | +1.37 | 0.50 | 2.7x | separable |
| C_robust_loss | mae | 158.97 | 147.46 | +11.52 | 0.46 | 24.9x | separable |
| C_robust_loss | rmse | 648.20 | 645.34 | +2.86 | 0.63 | 4.6x | separable |
