# Experiment E8 — smearing correction for retransformation bias

One variable: the back-transform. Control returns `exp(prediction)`; treatment returns
`exp(prediction) x mean(exp(training residual))`. Nothing else changes.

Estimated smearing factor on fold 3: **1.011927** (+1.193%).

The residuals are in-sample, which is the standard formulation of Duan's estimator but
under-states the correction for a boosted model: training residuals are optimistically
small, so the factor lands closer to 1 than the out-of-sample truth. An out-of-fold
residual estimate would be a different experiment and was not run.

## Fold-wise results

| experiment | model | fold | train_rows | validation_rows | mae | mae_se | rmse | rmse_se | median_ape | median_ape_se | mean_signed_error | mean_signed_error_se |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| S0_plain_exp | catboost | 1 | 19110 | 9696 | 127.47 | 6.43 | 635.65 | 54.58 | 2.58 | 0.03 | -45.32 | 6.38 |
| S0_plain_exp | catboost | 2 | 28806 | 9671 | 120.52 | 6.14 | 629.34 | 56.82 | 2.69 | 0.03 | -91.28 | 6.26 |
| S0_plain_exp | catboost | 3 | 38477 | 9523 | 147.46 | 6.66 | 645.34 | 55.62 | 3.76 | 0.03 | -121.03 | 6.65 |
| S1_smearing | catboost | 1 | 19110 | 9696 | 126.39 | 6.40 | 633.68 | 54.32 | 2.47 | 0.03 | -13.91 | 6.38 |
| S1_smearing | catboost | 2 | 28806 | 9671 | 104.60 | 6.14 | 624.76 | 56.84 | 1.93 | 0.02 | -62.99 | 6.24 |
| S1_smearing | catboost | 3 | 38477 | 9523 | 127.06 | 6.65 | 639.33 | 55.75 | 2.78 | 0.03 | -93.94 | 6.63 |

## Decision (fold 3)

| quantity | control | treatment | change | paired SE | ratio |
|---|---|---|---|---|---|
| \|mean signed error\| | 121.03 | 93.94 | +22.38% reduction | 0.16 | 164.4x |
| MAE | 147.46 | 127.06 | -13.83% | 0.23 | 89.4x |
| RMSE | 645.34 | 639.33 | -6.01 | 0.23 | 26.2x |

- primary — |bias| reduction > 2.0x SE and >= 5% relative: **pass**
- guard — MAE not materially degraded: **pass**

**Verdict: ADOPT**
