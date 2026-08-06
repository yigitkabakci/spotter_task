"""Raw data loading.

This module is deliberately read-only. It knows where the provided CSV files
live and nothing else: no cleaning, no imputation, no dtype repair, no date
parsing. Those are Milestone 4 decisions that must follow from EDA evidence
rather than precede it — a "temporary" fix here would silently become an
assumption the analysis never got to challenge.

Its only job is to make sure notebooks and scripts read the same bytes from
the same paths, resolved through config.yaml.
"""
from __future__ import annotations

from typing import Any

import pandas as pd

from freight_rate.config import load_config

# Keys under `paths:` in config.yaml that point at a provided raw CSV.
RAW_DATASETS = (
    "train_test",
    "validation",
    "validation_predictions_template",
    "december_chart_inputs",
)


def load_raw(dataset: str, config: dict[str, Any] | None = None) -> pd.DataFrame:
    """Read one of the provided raw CSV files exactly as it is on disk.

    Parameters
    ----------
    dataset:
        One of ``RAW_DATASETS``.
    config:
        Parsed config.yaml. Loaded on demand when omitted; pass it explicitly
        in loops so the file is not re-read for every call.
    """
    if dataset not in RAW_DATASETS:
        raise ValueError(
            f"unknown dataset {dataset!r}; expected one of {', '.join(RAW_DATASETS)}"
        )

    config = config if config is not None else load_config()
    return pd.read_csv(config["paths"][dataset])
