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

# If a version range resolves to something newer and the numbers move,
# requirements.lock.txt pins the exact versions that were verified.
```

## Run

Four commands, in order. Each is idempotent and the outputs are byte-for-byte reproducible.

```bash
# 1. Train the final model on all of train-test.csv -> models/final_model.joblib
python scripts/train.py

# 2. Predict validation.csv -> validation_predictions.csv
python scripts/predict_validation.py

# 3. Predict the fixed December scenario -> december_predictions.csv
python scripts/predict_december.py

# 4. Validate both outputs and render the required chart (scorer provided by Spotter)
python score.py --predictions validation_predictions.csv --december-predictions december_predictions.csv
```

Step 4 takes **`december_predictions.csv`**, the file step 3 writes — not
`data/raw/december-chart-inputs.csv`, which is the input template and ships with an empty
`predicted_rate` column.

`models/` is gitignored, so the trained artifact is not in the repository: step 1 is required
before steps 2 and 3, which refuse to run without it. If `config.yaml` changes after training, the
prediction scripts fail with an explicit message rather than using a stale model.

The chart lands in `scorer_results/candidate_december.png` (also gitignored); a copy for the report
is kept at [`reports/figures/december_chart.png`](reports/figures/december_chart.png).

## Reports and experiments

The reasoning behind every decision is written down in [`reports/`](reports/README.md): the
submission report, the eleven Milestone 5 experiments with acceptance criteria fixed before each
one ran, the feature decision log, and the risk register.

[`reports/README.md`](reports/README.md) indexes all of them and lists reading paths, so a reviewer
can find the one they want without opening all of them. Start with
[`reports/final_report.md`](reports/final_report.md).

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

Four issues were found during EDA. All four are handled in the pipeline rather than left as
caveats in the report.

| finding | what was done about it |
|---|---|
| `weight` is negative on 292 rows (0.61%) | Repaired with `abs()` and the rows kept. The corruption is not clustered on pickup, delivery, equipment or month, and `\|weight\|` is indistinguishable from the positive rows on every statistic — so 0.6% of the data was recovered rather than discarded. The sign survives as its own feature |
| Missing rates roughly double into the prediction period: `weight` 0.63% → 1.38%, `market_index` 0.78% → 2.08% | Median imputation fitted inside each fold on training rows alone, plus explicit missing-indicator columns. The median is rate-independent — doubling the share of missing rows does not move it — and the underlying distributions do not shift (`weight` PSI 0.0005) |
| 676 loads (1.41%) carry injected symmetric multiplicative noise. Zero loads fall between 1.5× and 2.0× of their distance-implied rate: a separate population, not a tail | Nothing, deliberately. Symmetric corruption carries no signal, so it sets an irreducible error floor. This is why MAE is the primary metric, and why the reported number should be read against that floor |
| Coordinates are approximate — Philadelphia sits at longitude -72.97 against a true -75.16 — and `distance` is floored at 70 miles | No geometry-derived features. `distance` is the one trustworthy geography column |

Two apparent problems were ruled out instead of fixed: the 2,345 rows above the 45,000 lb legal
payload are an artifact of the generator clipping `weight` to `[5,000, 47,500]` (1,191 rows sit
exactly on the cap), and circuity reaching 9.6 is the 70-mile distance floor acting on short lanes,
not bad data. Median circuity is 1.18, which is what real road networks produce.

Separately, eight cities appear only in `validation.csv` and touch 12.06% of the submission. They
match the rest of validation on every measurable dimension, so this is a deliberate cold-start test
rather than corruption — an encoding that breaks on unseen categories would break on one row in
eight.

Findings N1–N27 are recorded as they emerged in
[`reports/report_notes.md`](reports/report_notes.md), and the one-page handoff from analysis to
engineering is [`reports/eda_to_engineering.md`](reports/eda_to_engineering.md).
