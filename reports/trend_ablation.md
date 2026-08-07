# Experiments E3 / E4 — trend handling (risk R10)

Model: **catboost** (the E0 winner). Conclusions are model-specific.

| arm | trend handling |
|---|---|
| T0 (reference) | none — no time information |
| T1 (E3) | time index supplied as a feature |
| T2 (E4) | training-window trend removed, residual modelled, trend added back |

The decisive metric is the **mean signed error**, not MAE: R10 predicts a level bias, and
MAE can hide one. MAE is reported as the guard that a bias fix costs nothing elsewhere.

## Fold-wise results

| experiment | model | fold | train_rows | validation_rows | mae | mae_se | rmse | rmse_se | median_ape | median_ape_se | mean_signed_error | mean_signed_error_se |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| T0_no_trend | catboost | 1 | 19110 | 9696 | 127.47 | 6.43 | 635.65 | 54.58 | 2.58 | 0.03 | -45.32 | 6.38 |
| T0_no_trend | catboost | 2 | 28806 | 9671 | 120.52 | 6.14 | 629.34 | 56.82 | 2.69 | 0.03 | -91.28 | 6.26 |
| T0_no_trend | catboost | 3 | 38477 | 9523 | 147.46 | 6.66 | 645.34 | 55.62 | 3.76 | 0.03 | -121.03 | 6.65 |
| T1_time_feature | catboost | 1 | 19110 | 9696 | 126.30 | 6.47 | 639.11 | 55.01 | 2.58 | 0.03 | -82.74 | 6.35 |
| T1_time_feature | catboost | 2 | 28806 | 9671 | 155.96 | 6.12 | 631.76 | 54.06 | 3.87 | 0.03 | 58.78 | 6.36 |
| T1_time_feature | catboost | 3 | 38477 | 9523 | 111.24 | 6.64 | 633.54 | 55.67 | 2.11 | 0.02 | -53.09 | 6.62 |
| T2_detrend | catboost | 1 | 19110 | 9696 | 124.04 | 6.36 | 631.42 | 54.15 | 2.49 | 0.03 | 11.37 | 6.38 |
| T2_detrend | catboost | 2 | 28806 | 9671 | 199.39 | 5.99 | 636.96 | 53.00 | 6.61 | 0.05 | 114.86 | 6.34 |
| T2_detrend | catboost | 3 | 38477 | 9523 | 112.65 | 6.59 | 629.99 | 55.22 | 2.11 | 0.03 | 2.02 | 6.59 |

## Decision (fold 3, against T0)

| arm | metric | arm | T0 | difference | paired SE | ratio | verdict |
|---|---|---|---|---|---|---|---|
| T1_time_feature | mean_signed_error | -53.09 | -121.03 | +67.93 | 0.60 | 112.8x | separable |
| T1_time_feature | mae | 111.24 | 147.46 | -36.21 | 0.67 | 54.1x | separable |
| T2_detrend | mean_signed_error | 2.02 | -121.03 | +123.05 | 0.80 | 153.0x | separable |
| T2_detrend | mae | 112.65 | 147.46 | -34.80 | 1.03 | 33.6x | separable |
