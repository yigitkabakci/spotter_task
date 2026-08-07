"""Predict validation.csv and write validation_predictions.csv.

`validation.csv` already carries coordinates and `market_index`, so no augmentation is needed —
that is only the December scenario's problem.

The output is built by joining onto `validation-predictions-template.csv` rather than by trusting
row order. The two were observed to match during EDA, but a submission should not rest on an
observation: the join makes the ordering provably correct and fails loudly on any missing id.

    python scripts/predict_validation.py
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from freight_rate.config import load_config
from freight_rate.data import load_raw
from freight_rate.predict import load_artifact, predict_dollars

EXPECTED_ROWS = 12_000
OUTPUT_COLUMNS = ["load_id", "predicted_rate"]


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()

    config = load_config()
    artifact = load_artifact(config)
    print(f"Using {artifact}")

    validation = load_raw("validation", config)
    validation["date"] = pd.to_datetime(validation["date"], format="%Y-%m-%d")
    template = load_raw("validation_predictions_template", config)

    predictions = predict_dollars(artifact, validation)
    predicted = pd.DataFrame({
        "load_id": validation["load_id"].to_numpy(),
        "predicted_rate": np.round(predictions, 2),
    })

    # Join onto the template so the output order is the template's, not ours.
    output = template[["load_id"]].merge(predicted, on="load_id", how="left", validate="one_to_one")
    _validate(output)

    path = Path(config["paths"]["validation_predictions"])
    output.to_csv(path, index=False)

    print(f"\n{len(output):,} predictions written to {path}")
    print(f"  range   ${output['predicted_rate'].min():,.2f} – "
          f"${output['predicted_rate'].max():,.2f}")
    print(f"  mean    ${output['predicted_rate'].mean():,.2f}")
    print(f"  median  ${output['predicted_rate'].median():,.2f}")


def _validate(output: pd.DataFrame) -> None:
    """Mirror score.py's `validate_predictions`, so a failure surfaces here rather than there."""
    if list(output.columns) != OUTPUT_COLUMNS:
        raise ValueError(f"columns must be exactly {OUTPUT_COLUMNS}, got {list(output.columns)}")
    if len(output) != EXPECTED_ROWS:
        raise ValueError(f"expected {EXPECTED_ROWS:,} rows, got {len(output):,}")
    if output["load_id"].isna().any() or output["load_id"].duplicated().any():
        raise ValueError("load_id contains missing or duplicate values")

    expected_ids = {f"TE-{index:06d}" for index in range(1, EXPECTED_ROWS + 1)}
    submitted = set(output["load_id"].astype(str))
    missing, extra = expected_ids - submitted, submitted - expected_ids
    if missing or extra:
        raise ValueError(f"id mismatch: {len(missing)} missing, {len(extra)} unexpected")

    rate = output["predicted_rate"]
    if rate.isna().any() or not np.isfinite(rate).all():
        raise ValueError("predicted_rate contains missing or non-finite values")
    if (rate <= 0).any():
        raise ValueError("predicted_rate must be strictly positive")


if __name__ == "__main__":
    main()
