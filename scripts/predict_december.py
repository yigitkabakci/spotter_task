"""Predict the fixed December scenario and write december_predictions.csv.

This is the one path that needs `augment_december()`. The input file ships with six inputs and no
`market_index`, no coordinates; the augmentation fills them from lookups — the daily index by date
from `validation.csv`, the coordinates by city from `train-test.csv` — so that a single
`build_features()` serves all three datasets and December is not a special case downstream.

**The augmented columns must not reach the output file.** `score.py::validate_december` requires
exactly the original seven columns in the original order, so the five columns the augmentation adds
stay in memory only. That is the easiest way to fail the scorer and the reason for the explicit
column list below.

    python scripts/predict_december.py
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from freight_rate.config import load_config
from freight_rate.data import load_raw
from freight_rate.features import (
    augment_december,
    build_city_coordinates,
    build_market_index_lookup,
)
from freight_rate.predict import load_artifact, predict_dollars

# Exactly what score.py::validate_december demands, in exactly this order.
OUTPUT_COLUMNS = ["pickup", "delivery", "distance", "equipment", "weight", "date", "predicted_rate"]
FIXED = {"pickup": "Lexington", "delivery": "Fort Wayne", "equipment": "Dry Van"}
FIXED_DISTANCE, FIXED_WEIGHT, EXPECTED_ROWS = 360.0, 32_000.0, 31


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()

    config = load_config()
    artifact = load_artifact(config)
    print(f"Using {artifact}")

    december = load_raw("december_chart_inputs", config)
    december["date"] = pd.to_datetime(december["date"], format="%Y-%m-%d")
    train = load_raw("train_test", config)
    validation = load_raw("validation", config)
    validation["date"] = pd.to_datetime(validation["date"], format="%Y-%m-%d")

    augmented = augment_december(
        december,
        build_market_index_lookup(validation),
        build_city_coordinates(train),
    )
    added = [c for c in augmented.columns if c not in december.columns]
    print(f"augment_december() supplied: {', '.join(added)}")

    predictions = predict_dollars(artifact, augmented)

    # Back to the original schema. The augmented columns are deliberately dropped.
    output = december.copy()
    output["predicted_rate"] = np.round(predictions, 2)
    output["date"] = output["date"].dt.strftime("%Y-%m-%d")
    output = output[OUTPUT_COLUMNS]
    _validate(output)

    path = Path(config["paths"]["december_predictions"])
    output.to_csv(path, index=False)

    print(f"\n{len(output)} predictions written to {path}")
    print(f"  range  ${output['predicted_rate'].min():,.2f} – "
          f"${output['predicted_rate'].max():,.2f}")
    print(f"  swing  {100 * (output['predicted_rate'].max() / output['predicted_rate'].min() - 1):.2f}%")


def _validate(output: pd.DataFrame) -> None:
    """Mirror score.py's `validate_december`, so a failure surfaces here rather than there."""
    if list(output.columns) != OUTPUT_COLUMNS:
        raise ValueError(
            f"columns must be exactly {OUTPUT_COLUMNS} in this order, got {list(output.columns)}. "
            "The augmented columns must not be written out."
        )
    if len(output) != EXPECTED_ROWS:
        raise ValueError(f"expected {EXPECTED_ROWS} rows, got {len(output)}")

    dates = pd.to_datetime(output["date"], errors="coerce")
    if dates.isna().any():
        raise ValueError("date contains unparseable values")
    if dates.duplicated().any():
        raise ValueError("date contains duplicates")
    if set(dates) != set(pd.date_range("2025-12-01", "2025-12-31", freq="D")):
        raise ValueError("expected exactly one row per day from 2025-12-01 to 2025-12-31")

    for column, value in FIXED.items():
        if not output[column].eq(value).all():
            raise ValueError(f"{column} must be {value!r} on every row")
    if not np.isclose(output["distance"], FIXED_DISTANCE).all():
        raise ValueError(f"distance must be {FIXED_DISTANCE:g} on every row")
    if not np.isclose(output["weight"], FIXED_WEIGHT).all():
        raise ValueError(f"weight must be {FIXED_WEIGHT:g} on every row")

    rate = output["predicted_rate"]
    if rate.isna().any() or not np.isfinite(rate).all() or (rate <= 0).any():
        raise ValueError("predicted_rate must be finite and strictly positive")


if __name__ == "__main__":
    main()
