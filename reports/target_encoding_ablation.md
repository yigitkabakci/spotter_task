# Experiments E7a / E7b — out-of-fold target encoding

One variable: the encoding of `pickup` and `delivery` (one-hot vs. out-of-fold target
encoding). `equipment` stays one-hot in both arms and nothing else changes.

The encoder was verified against leakage before this ran — `tests/test_encoding_leakage.py`,
10 tests, the load-bearing one showing that corrupting a row's target by 50x leaves that
row's own encoding unchanged while other rows' encodings move.

Acceptance was fixed in advance and required **all three** gates: improvement greater than
2.0x the paired standard error, at least 5% relative, and an
attribution check that the gain concentrates on low-frequency cities.

## Fold-wise results

| experiment | model | fold | train_rows | validation_rows | mae | mae_se | rmse | rmse_se | median_ape | median_ape_se | mean_signed_error | mean_signed_error_se |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| forest_one_hot | forest | 1 | 19110 | 9696 | 237.03 | 6.62 | 691.94 | 52.09 | 6.25 | 0.05 | -189.00 | 6.57 |
| forest_one_hot | forest | 2 | 28806 | 9671 | 159.64 | 6.20 | 645.36 | 56.06 | 3.65 | 0.05 | -99.95 | 6.42 |
| forest_one_hot | forest | 3 | 38477 | 9523 | 171.33 | 6.81 | 658.14 | 54.80 | 3.95 | 0.04 | -117.86 | 6.85 |
| forest_target | forest | 1 | 19110 | 9696 | 176.27 | 6.51 | 656.93 | 54.13 | 4.46 | 0.04 | -141.36 | 6.39 |
| forest_target | forest | 2 | 28806 | 9671 | 122.49 | 6.15 | 630.87 | 56.86 | 2.46 | 0.03 | -79.18 | 6.31 |
| forest_target | forest | 3 | 38477 | 9523 | 147.53 | 6.69 | 646.15 | 55.34 | 3.39 | 0.04 | -110.58 | 6.74 |
| linear_one_hot | linear | 1 | 19110 | 9696 | 421.08 | 7.52 | 870.08 | 39.31 | 12.94 | 0.12 | -37.76 | 8.86 |
| linear_one_hot | linear | 2 | 28806 | 9671 | 405.93 | 7.42 | 842.19 | 41.61 | 13.29 | 0.12 | -67.39 | 8.45 |
| linear_one_hot | linear | 3 | 38477 | 9523 | 434.23 | 8.08 | 870.75 | 41.00 | 14.17 | 0.11 | -74.42 | 8.98 |
| linear_target | linear | 1 | 19110 | 9696 | 461.91 | 8.32 | 949.17 | 36.84 | 14.89 | 0.11 | -31.16 | 9.54 |
| linear_target | linear | 2 | 28806 | 9671 | 444.24 | 7.99 | 913.28 | 38.71 | 15.43 | 0.10 | -57.50 | 9.17 |
| linear_target | linear | 3 | 38477 | 9523 | 474.27 | 8.72 | 949.41 | 38.94 | 16.49 | 0.09 | -62.36 | 9.68 |

## Decision (fold 3)

| model | one-hot MAE | target MAE | change | relative | paired SE | ratio | (a) | (b) | (c) | verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| forest | 171.33 | 147.53 | -23.81 | +13.89% | 0.78 | 30.6x | pass | pass | pass | **ADOPT** |
| linear | 434.23 | 474.27 | +40.05 | -9.22% | 2.12 | 18.9x | fail | fail | fail | **NO CHANGE** |

### Attribution — forest, by city exposure in the training fold

| bucket | rows | one_hot_mae | target_mae | improvement_% |
|---|---|---|---|---|
| rarest 25% | 2383 | 179.82 | 145.47 | 19.10 |
| q2 | 2384 | 187.04 | 164.89 | 11.84 |
| q3 | 2376 | 148.08 | 126.00 | 14.91 |
| most common 25% | 2380 | 170.31 | 153.69 | 9.76 |

### Attribution — linear, by city exposure in the training fold

| bucket | rows | one_hot_mae | target_mae | improvement_% |
|---|---|---|---|---|
| rarest 25% | 2383 | 444.11 | 497.04 | -11.92 |
| q2 | 2384 | 444.43 | 482.38 | -8.54 |
| q3 | 2376 | 415.01 | 467.50 | -12.65 |
| most common 25% | 2380 | 433.30 | 450.12 | -3.88 |
