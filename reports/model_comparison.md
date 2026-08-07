# Experiment E0 — primary model comparison

Four candidate models across three rolling-origin folds, on identical median-imputed
data. No hyperparameter tuning and no early stopping: tuning was excluded from the
primary comparison to avoid conflating algorithm capacity with tuning effort, and
stopping on a fold's validation set would have made that fold part of training.

All metrics are in dollars — the model is fitted on `log(posted_rate)` and predictions
are exponentiated before any metric sees them.

## Fold-wise results

| experiment | model | fold | train_rows | validation_rows | mae | mae_se | rmse | rmse_se | median_ape | median_ape_se | mean_signed_error | mean_signed_error_se |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| E0_primary | linear | 1 | 19110 | 9696 | 421.08 | 7.52 | 870.08 | 39.31 | 12.94 | 0.12 | -37.76 | 8.86 |
| E0_primary | linear | 2 | 28806 | 9671 | 405.93 | 7.42 | 842.19 | 41.61 | 13.29 | 0.12 | -67.39 | 8.45 |
| E0_primary | linear | 3 | 38477 | 9523 | 434.23 | 8.08 | 870.75 | 41.00 | 14.17 | 0.11 | -74.42 | 8.98 |
| E0_primary | forest | 1 | 19110 | 9696 | 237.03 | 6.62 | 691.94 | 52.09 | 6.25 | 0.05 | -189.00 | 6.57 |
| E0_primary | forest | 2 | 28806 | 9671 | 159.64 | 6.20 | 645.36 | 56.06 | 3.65 | 0.05 | -99.95 | 6.42 |
| E0_primary | forest | 3 | 38477 | 9523 | 171.33 | 6.81 | 658.14 | 54.80 | 3.95 | 0.04 | -117.86 | 6.85 |
| E0_primary | lightgbm | 1 | 19110 | 9696 | 156.27 | 6.49 | 652.39 | 54.25 | 3.33 | 0.04 | -74.33 | 6.48 |
| E0_primary | lightgbm | 2 | 28806 | 9671 | 138.24 | 6.19 | 636.51 | 56.31 | 3.09 | 0.03 | -87.93 | 6.30 |
| E0_primary | lightgbm | 3 | 38477 | 9523 | 165.91 | 6.67 | 652.34 | 54.87 | 4.23 | 0.04 | -127.28 | 6.71 |
| E0_primary | catboost | 1 | 19110 | 9696 | 127.47 | 6.43 | 635.65 | 54.58 | 2.58 | 0.03 | -45.32 | 6.38 |
| E0_primary | catboost | 2 | 28806 | 9671 | 120.52 | 6.14 | 629.34 | 56.82 | 2.69 | 0.03 | -91.28 | 6.26 |
| E0_primary | catboost | 3 | 38477 | 9523 | 147.46 | 6.66 | 645.34 | 55.62 | 3.76 | 0.03 | -121.03 | 6.65 |

## Decision (fold 3)

Best by MAE: **catboost**. A difference counts only if it exceeds 2.0x the paired standard error of the difference.

| challenger | MAE | vs. best | paired SE | ratio | verdict |
|---|---|---|---|---|---|
| lightgbm | 165.91 | +18.45 | 0.86 | 21.5x | separable |
| forest | 171.33 | +23.88 | 1.14 | 20.9x | separable |
| linear | 434.23 | +286.77 | 4.61 | 62.2x | separable |

Folds 1 and 2 are stability evidence, not deployment estimates: fold 1's market regime
has a KS statistic of 0.9999 against the November-December prediction window.
