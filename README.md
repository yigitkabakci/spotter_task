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

> Documented here and in the report once finalized (Milestone 3).

## Notes on data quality

> Documented as findings emerge (Milestone 2).
