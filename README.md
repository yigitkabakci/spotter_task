# Freight Rate Prediction — Spotter ML Engineer Assessment

Predicts `posted_rate` for freight loads. Trained on `data/raw/train-test.csv`
(2025-01-01 → 2025-10-31), producing predictions for `data/raw/validation.csv`
(2025-11-01 → 2025-12-31) and for the fixed December scenario in
`data/raw/december-chart-inputs.csv`.

## Project layout

```
data/raw/           provided input files (committed — small, non-sensitive)
data/processed/     generated intermediate data (not committed)
notebooks/          exploratory analysis — not the source of truth for the pipeline
src/freight_rate/   installable package: data, features, validation, models, evaluate, predict
scripts/            thin CLI entrypoints that call into src/freight_rate
reports/            report + figures for submission
models/             trained model artifacts (not committed)
tests/              unit tests
config.yaml         paths, seed, split settings — single source of truth
```

## Setup

Developed and tested on **Python 3.10**. Any version from 3.10 onwards should work
(`pyproject.toml` requires `>=3.10`), but 3.10 is what the committed notebook outputs
were produced with.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .                 # makes `import freight_rate` work from anywhere
```

## Run

> Fill in as scripts/ is built out (Milestone 7).

```bash
# Train
python scripts/train.py

# Predict on validation.csv -> validation_predictions.csv
python scripts/predict_validation.py

# Predict on the fixed December scenario
python scripts/predict_december.py

# Validate outputs + generate the required chart (provided by Spotter)
python score.py --predictions validation_predictions.csv \
                 --december-predictions data/raw/december-chart-inputs.csv
```

## Validation strategy

`validation.csv` covers 2025-11-01 → 2025-12-31, strictly after `train-test.csv`
(2025-01-01 → 2025-10-31), with no overlapping days. A random k-fold would train on the future and
would not resemble deployment at all, so the internal split is time-based.

**Rolling origin, expanding training window, three folds, two-month horizon** — the horizon matches
the two-month prediction window:

| fold | train | validate |
|---|---|---|
| 1 | 2025-01-01 → 2025-04-30 (19,110 rows) | 2025-05-01 → 2025-06-30 (9,696 rows) |
| 2 | 2025-01-01 → 2025-06-30 (28,806 rows) | 2025-07-01 → 2025-08-31 (9,671 rows) |
| 3 | 2025-01-01 → 2025-08-31 (38,477 rows) | 2025-09-01 → 2025-10-31 (9,523 rows) |

**Model selection is decided on fold 3.** Folds 1 and 2 are evidence of stability, not of
deployment performance — a claim that was verified rather than assumed. Mean `market_index` in the
fold-3 window is 0.9259 against 0.9269 for the November–December prediction period (KS 0.053),
while fold 1 sits 39% higher with a KS statistic of 0.9999 — its market distribution barely
overlaps the deployment period at all.

Fold 3's cutoff of 2025-09-01 is chosen on recency and horizon-matching grounds: it is the most
recent data available and gives a two-month hold-out. The market-regime match is a *confirmation*,
deliberately not the reason — selecting a cutoff because it reproduces the prediction period's
feature distribution would itself be validation leakage.

Configuration lives in [`config.yaml`](config.yaml) under `split:`; the implementation is
[`src/freight_rate/validation.py`](src/freight_rate/validation.py). Folds are returned as positional
indices rather than pre-sliced frames, so every imputer, encoder and threshold has to be fitted
inside a fold on training rows alone. Run `pytest tests/test_validation.py` to check the ordering
guarantees.

After model selection, the final model is retrained on the **whole** of `train-test.csv`
(2025-01-01 → 2025-10-31) before predicting the unlabelled period.

## Feature pipeline

Two layers, deliberately separated so that four different models can be compared on equal terms:

- **[`build_features()`](src/freight_rate/features.py)** is deterministic and model-agnostic. It
  fits nothing and encodes nothing — `equipment`, `pickup` and `delivery` come out as plain
  categorical values.
- **`make_preprocessor(model_kind)`** is the only place a model-specific choice is made, and the
  only place a statistic is learned.

| step | Linear Regression | Random Forest | LightGBM | CatBoost |
|---|---|---|---|---|
| one-hot encoding | required | required | not applied | not applied |
| median imputation | required | required | applied | applied |
| `StandardScaler` | required | not applied | not applied | not applied |
| raw categorical columns | — | — | passed through | passed through |

One-hot is forced by model capability: Linear Regression and Random Forest cannot consume raw
categories. Imputation is applied uniformly on purpose — LightGBM and CatBoost could handle missing
values natively, but letting categorical handling *and* missing-value handling vary at the same
time would confound "which model is better" with "which preprocessing is better". Native NaN
handling is measured separately as an ablation.

All learned transformations sit in one `ColumnTransformer` fitted on `fold.train_index` alone.
`tests/test_fold_safety.py` proves it: corrupting every validation row leaves the training-side
output bit-identical, and a companion test shows that fitting scope genuinely changes the output,
so the first check is not vacuous.

The December scenario is raised to the `validation.csv` schema before the pipeline runs —
`market_index` by date lookup, coordinates by city lookup — so there is one feature path for all
three datasets.

## Notes on data quality

> Documented as findings emerge (Milestone 2).
