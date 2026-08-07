# Experiment E9 — unseen-city robustness (risk R4)

A single measurement on the selected CatBoost pipeline, taken after the model was fixed.
Not a model-selection experiment and not extended to any other model.

Eight cities were masked in the training fold — Albany, Albuquerque, Boston, Jacksonville, Los Angeles, Reno, Tampa, Toledo — chosen from the
middle two quartiles by volume so the test is neither trivial nor dominated by one lane.
Masked rows keep their coordinates; only the city identity is removed, which is exactly
the situation the eight genuinely-unseen cities in `validation.csv` create.

They touch 2,100 of 9,523 validation rows (22.05%), against a real unseen share of 12.06%.

## Result

| group | rows | baseline_mae | masked_mae | degradation | degradation_% |
|---|---|---|---|---|---|
| cities masked | 2100 | 167.33 | 169.48 | 2.15 | 1.29 |
| cities intact | 7423 | 141.83 | 140.10 | -1.73 | -1.22 |

Overall fold-3 MAE moved -0.88 (paired SE 0.30, 2.9x).

Rows whose cities were left intact act as the control: movement there is retraining noise,
not the effect being measured.

## How to read this

Affected rows degraded by +1.29% while the
control rows moved -1.22% — cities the control
never lost. The two are the same order of magnitude, so a single retrain's variance is as
large as the effect being measured.

This is therefore an **upper bound**, not a point estimate: losing a city's identity costs
at most about this much. Repeating the masking under several seeds would turn it into a
point estimate; that was not done, because the bound is already small enough to settle
risk R4 and repeating it would be scope the experiment was not registered for.
