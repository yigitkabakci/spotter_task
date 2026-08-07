# Experiments E5 / E6 — native NaN handling

One variable: median imputation on or off. Missing-indicator columns are kept in both
arms. Linear Regression and Random Forest do not participate — neither can consume NaN,
so they stay on the imputed pipeline permanently.

Acceptance criteria were fixed before the run in `reports/experiment_registry.md`:
a fold-3 paired MAE improvement greater than 2.0x the paired standard
error **and** at least 5% relative. The registry also records the
expected outcome — No Change — together with the arithmetic behind it.

## Fold-wise results

| experiment | model | fold | train_rows | validation_rows | mae | mae_se | rmse | rmse_se | median_ape | median_ape_se | mean_signed_error | mean_signed_error_se |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| lightgbm_imputed | lightgbm | 1 | 19110 | 9696 | 156.27 | 6.49 | 652.39 | 54.25 | 3.33 | 0.04 | -74.33 | 6.48 |
| lightgbm_imputed | lightgbm | 2 | 28806 | 9671 | 138.24 | 6.19 | 636.51 | 56.31 | 3.09 | 0.03 | -87.93 | 6.30 |
| lightgbm_imputed | lightgbm | 3 | 38477 | 9523 | 165.91 | 6.67 | 652.34 | 54.87 | 4.23 | 0.04 | -127.28 | 6.71 |
| lightgbm_native_nan | lightgbm | 1 | 19110 | 9696 | 154.60 | 6.48 | 649.63 | 54.15 | 3.31 | 0.04 | -67.33 | 6.49 |
| lightgbm_native_nan | lightgbm | 2 | 28806 | 9671 | 138.54 | 6.15 | 636.05 | 56.13 | 3.08 | 0.03 | -87.52 | 6.30 |
| lightgbm_native_nan | lightgbm | 3 | 38477 | 9523 | 164.80 | 6.67 | 650.92 | 55.02 | 4.15 | 0.05 | -126.42 | 6.69 |
| catboost_imputed | catboost | 1 | 19110 | 9696 | 127.47 | 6.43 | 635.65 | 54.58 | 2.58 | 0.03 | -45.32 | 6.38 |
| catboost_imputed | catboost | 2 | 28806 | 9671 | 120.52 | 6.14 | 629.34 | 56.82 | 2.69 | 0.03 | -91.28 | 6.26 |
| catboost_imputed | catboost | 3 | 38477 | 9523 | 147.46 | 6.66 | 645.34 | 55.62 | 3.76 | 0.03 | -121.03 | 6.65 |
| catboost_native_nan | catboost | 1 | 19110 | 9696 | 122.34 | 6.44 | 635.94 | 54.86 | 2.37 | 0.03 | -53.26 | 6.37 |
| catboost_native_nan | catboost | 2 | 28806 | 9671 | 120.94 | 6.14 | 629.10 | 56.76 | 2.69 | 0.03 | -92.28 | 6.26 |
| catboost_native_nan | catboost | 3 | 38477 | 9523 | 141.29 | 6.66 | 643.60 | 55.77 | 3.47 | 0.03 | -113.56 | 6.65 |

## Decision (fold 3)

| model | imputed MAE | native MAE | change | relative | paired SE | ratio | gate (a) | gate (b) | verdict |
|---|---|---|---|---|---|---|---|---|---|
| lightgbm | 165.91 | 164.80 | -1.11 | +0.67% | 0.51 | 2.2x | pass | fail | **NO CHANGE** |
| catboost | 147.46 | 141.29 | -6.17 | +4.18% | 0.34 | 18.1x | pass | fail | **NO CHANGE** |

## Secondary diagnostic — rows that had a missing value

Non-decisive. The global rule above governs; this shows where any effect could live.

| model | affected_rows | share_% | imputed_mae | native_mae | unaffected_imputed_mae | unaffected_native_mae | affected_change_% |
|---|---|---|---|---|---|---|---|
| lightgbm | 138 | 1.45 | 119.14 | 129.70 | 166.60 | 165.32 | 8.87 |
| catboost | 138 | 1.45 | 103.63 | 125.80 | 148.10 | 141.52 | 21.40 |
