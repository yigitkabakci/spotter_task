# Milestone 6 — error analysis

**Label: exploratory / descriptive.** Nothing here decides anything. There are no
thresholds and therefore no verdicts; subgroup sizes are printed beside every number so a
small-sample artifact is not mistaken for a finding.

Fold 3, 9,523 rows. Pipeline frozen at the end of Milestone 5: CatBoost, log target
with smearing (on), median imputation, native categorical
handling, no trend treatment, no outlier removal, squared loss.

Headline: MAE **\$127.06**, RMSE \$639.33, median APE 2.78%, bias \$-93.94.

## A1 — error by segment

| segment | rows | mae | mae_se | bias | bias_% |
|---|---|---|---|---|---|
| distance: (0, 250] | 550 | 27.24 | 4.37 | -13.47 | -2.79 |
| distance: (250, 500] | 1540 | 58.42 | 6.61 | -43.35 | -4.52 |
| distance: (500, 1000] | 2972 | 87.66 | 6.66 | -62.90 | -3.77 |
| distance: (1000, 1500] | 1760 | 138.63 | 15.94 | -98.73 | -3.80 |
| distance: (1500, 2500] | 2141 | 221.36 | 21.14 | -168.32 | -4.25 |
| distance: (2500, 3500] | 560 | 226.05 | 33.02 | -177.36 | -3.28 |
| equipment: Dry Van | 5360 | 121.69 | 8.88 | -92.15 | -4.04 |
| equipment: Flatbed | 1770 | 124.56 | 11.66 | -84.91 | -3.48 |
| equipment: Reefer | 2393 | 140.94 | 13.04 | -104.63 | -4.01 |
| weight: (4999.999, 26075.0] | 2365 | 136.91 | 13.67 | -90.61 | -3.92 |
| weight: (26075.0, 31622.5] | 2364 | 124.35 | 13.62 | -95.68 | -4.03 |
| weight: (31622.5, 37345.25] | 2364 | 124.27 | 12.91 | -94.63 | -3.91 |
| weight: (37345.25, 47500.0] | 2365 | 123.56 | 11.35 | -95.35 | -3.87 |
| market_index: (0.675, 0.863] | 2363 | 123.11 | 10.48 | -94.22 | -3.95 |
| market_index: (0.863, 0.928] | 2363 | 120.14 | 12.21 | -80.42 | -3.45 |
| market_index: (0.928, 0.993] | 2361 | 123.63 | 13.03 | -96.34 | -3.98 |
| market_index: (0.993, 1.141] | 2363 | 142.31 | 15.68 | -109.74 | -4.52 |

![Error by segment](figures/error_by_segment.png)

## A2 — bias by month inside the fold

| segment | rows | mae | mae_se | bias | bias_% |
|---|---|---|---|---|---|
| 2025-09 | 4670 | 116.49 | 9.12 | -80.70 | -3.35 |
| 2025-10 | 4853 | 137.23 | 8.91 | -106.67 | -4.48 |

## A3 — the injected-noise population

Carried over from the E1/E2 diagnostic rather than re-derived.

| population | rows | share_% | mae | rmse | share_of_squared_error_% |
|---|---|---|---|---|---|
| injected noise | 144 | 1.51 | 3,750.07 | 5,135.05 | 97.55 |
| clean | 9379 | 98.49 | 71.43 | 100.83 | 2.45 |

## A4 — what the largest errors actually are

| worst_n | injected_noise | genuine | injected_share_% | mean_abs_error |
|---|---|---|---|---|
| 10 | 10 | 0 | 100.00 | 12,756.93 |
| 25 | 25 | 0 | 100.00 | 10,260.07 |
| 50 | 50 | 0 | 100.00 | 7,658.70 |

## B1 — calibration by prediction decile

| predicted_decile | rows | mean_predicted | mean_actual | ratio_actual_over_predicted |
|---|---|---|---|---|
| (165.142, 800.271] | 953 | 576.09 | 599.16 | 1.04 |
| (800.271, 1092.188] | 952 | 945.87 | 986.40 | 1.04 |
| (1092.188, 1360.747] | 952 | 1,222.84 | 1,280.83 | 1.05 |
| (1360.747, 1673.776] | 952 | 1,514.51 | 1,570.21 | 1.04 |
| (1673.776, 1993.301] | 953 | 1,832.62 | 1,917.09 | 1.05 |
| (1993.301, 2359.984] | 952 | 2,171.45 | 2,239.55 | 1.03 |
| (2359.984, 2908.011] | 952 | 2,605.67 | 2,744.11 | 1.05 |
| (2908.011, 3603.814] | 952 | 3,242.68 | 3,367.64 | 1.04 |
| (3603.814, 4256.786] | 952 | 3,930.85 | 4,081.63 | 1.04 |
| (4256.786, 6580.3] | 953 | 4,942.07 | 5,137.37 | 1.04 |

![Calibration and spread](figures/calibration_and_spread.png)

## B2 — is relative error flat across distance?

The assumption behind the log target (decision C1), checked on the fitted model rather
than on the raw data.

| distance | rows | log_residual_sd | dollar_error_sd |
|---|---|---|---|
| (0, 250] | 550 | 0.14 | 104.58 |
| (250, 500] | 1540 | 0.18 | 268.50 |
| (500, 1000] | 2972 | 0.16 | 365.75 |
| (1000, 1500] | 1760 | 0.16 | 690.36 |
| (1500, 2500] | 2141 | 0.16 | 979.56 |
| (2500, 3500] | 560 | 0.11 | 817.78 |
