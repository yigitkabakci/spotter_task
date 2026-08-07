# Milestone 6 — explainability

**Label: exploratory / descriptive.** No experiment, no decision, no tuning. The question
is whether the model learned the structure the EDA documented, and what shapes the
December curve.

Final model, trained on all 48,000 rows of `train-test.csv`. SHAP values come from
CatBoost's built-in implementation — no additional dependency — and are in log space, the
model's target, so a contribution of *s* means a multiplicative effect of exp(*s*).

## C1 / C2 — feature importance

| feature | importance_% | mean_abs_shap |
|---|---|---|
| distance | 94.38 | 0.5174 |
| equipment | 2.59 | 0.0496 |
| weight | 0.8010 | 0.0227 |
| market_index | 0.6678 | 0.0194 |
| pickup_lat | 0.3388 | 0.0106 |
| delivery_lat | 0.2746 | 0.0104 |
| quarter_end | 0.1871 | 0.0095 |
| delivery_lon | 0.3012 | 0.0083 |
| pickup_lon | 0.1900 | 0.0064 |
| delivery | 0.1138 | 0.0019 |
| pickup | 0.1132 | 0.0013 |
| market_index_missing | 0.0090 | 0.0001 |
| was_weight_negative | 0.0295 | 0.0001 |
| weight_missing | 0.0033 | 0.0001 |

![Feature importance](figures/feature_importance.png)

## C3 — what the model learned vs. what the EDA measured

The strongest check available: the EDA measured these effects directly from the data,
before any model existed. If the model reproduces them, it learned the documented
structure rather than something incidental.

| effect | eda_measured_% | model_learned_% | difference_pp |
|---|---|---|---|
| Flatbed premium over Dry Van | 8.30 | 8.25 | -0.0549 |
| Reefer premium over Dry Van | 13.00 | 12.41 | -0.5856 |
| weight, lightest to heaviest decile | 7.60 | 7.79 | 0.1852 |
| market_index, lowest to highest decile | 6.40 | 6.50 | 0.0969 |
| quarter-end lift (all equipment) | 1.98 | 2.28 | 0.3022 |
| origin city spread (min to max) | 6.40 | 6.47 | 0.0658 |

## C4 — dependence curves

![Dependence curves](figures/dependence_curves.png)

## D1 — what shapes the December curve

The scenario fixes route, equipment and weight, so only date-driven features can move.
`input_varies` is the diagnostic that matters: a feature whose own value is constant
across the 31 days cannot shape the curve, however much its SHAP moves — SHAP attributes
interactions, so a constant feature's contribution still shifts as the varying one does.

| feature | input_varies | mean_contribution | sd_across_days |
|---|---|---|---|
| market_index | True | -0.0172 | 0.0034 |
| quarter_end | False | 0.0139 | 0.0017 |
| delivery_lat | False | -0.0194 | 0.0005 |
| distance | False | -0.7857 | 0.0003 |
| equipment | False | -0.0465 | 0.0001 |
| pickup_lat | False | -0.0014 | 0.0001 |
| delivery | False | -0.0026 | 0.0001 |
| pickup | False | -0.0020 | 0.0001 |
| delivery_lon | False | -0.0099 | 0.0001 |
| weight | False | 0.0092 | 0.0001 |
| pickup_lon | False | -0.0057 | 0.0000 |
| weight_missing | False | 0.0000 | 0.0000 |
| was_weight_negative | False | -0.0000 | 0.0000 |
| market_index_missing | False | -0.0000 | 0.0000 |

![December preview](figures/december_preview.png)
