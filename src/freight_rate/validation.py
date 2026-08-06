"""Train/validation split strategy.

The deployment scenario is one-dimensional: train on 2025-01-01 -> 2025-10-31, predict
2025-11-01 -> 2025-12-31. The internal split mirrors it — rolling origin, expanding training
window, three folds, each validating on the two months that follow its training window.

Folds are returned as positional indices, never as sliced frames. Callers slice inside the
fold, which is what keeps preprocessing honest: every imputer, encoder and threshold must be
fitted on `fold.train_index` alone. Handing back pre-sliced data would make it easy to fit on
everything and never notice.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import pandas as pd

ROLLING_ORIGIN = "rolling_origin"


@dataclass(frozen=True)
class TimeFold:
    """One train/validate pair. Indices are positional, for use with `.iloc`."""

    number: int
    train_index: np.ndarray
    validation_index: np.ndarray
    validation_start: pd.Timestamp
    validation_end: pd.Timestamp  # exclusive

    @property
    def train_size(self) -> int:
        return len(self.train_index)

    @property
    def validation_size(self) -> int:
        return len(self.validation_index)

    def __str__(self) -> str:
        return (
            f"fold {self.number}: train {self.train_size:,} rows "
            f"< {self.validation_start.date()}, validate {self.validation_size:,} rows "
            f"{self.validation_start.date()} -> {self.validation_end.date()} (exclusive)"
        )


def make_time_folds(dates: pd.Series, split: dict[str, Any]) -> list[TimeFold]:
    """Build rolling-origin folds from the `split` block of config.yaml.

    Parameters
    ----------
    dates:
        Datetime series aligned positionally with the rows being split.
    split:
        `config["split"]` — `method`, `cutoff_date`, `n_folds`, `horizon_months`.
        `cutoff_date` is the start of the *last* fold's validation window; earlier
        folds step back one horizon at a time.

    Returns
    -------
    Folds in chronological order, oldest first. The last fold is the one model
    selection is decided on; see the note in config.yaml.
    """
    method = split.get("method")
    if method != ROLLING_ORIGIN:
        raise ValueError(f"unsupported split method {method!r}; expected {ROLLING_ORIGIN!r}")

    if not pd.api.types.is_datetime64_any_dtype(dates):
        raise TypeError(
            "dates must already be datetime64 — parse them at the call site so the "
            "format is visible rather than guessed here"
        )
    if dates.isna().any():
        raise ValueError("dates contains missing values; every row must have a date")

    n_folds = int(split["n_folds"])
    horizon_months = int(split["horizon_months"])
    if n_folds < 1 or horizon_months < 1:
        raise ValueError("n_folds and horizon_months must both be at least 1")

    cutoff = pd.Timestamp(split["cutoff_date"])
    horizon = pd.DateOffset(months=horizon_months)
    values = dates.to_numpy()

    folds = []
    for number in range(1, n_folds + 1):
        # Fold n_folds validates at the cutoff; each earlier fold steps back one horizon.
        steps_back = n_folds - number
        start = cutoff - steps_back * horizon
        end = start + horizon

        train_index = np.flatnonzero(values < start)
        validation_index = np.flatnonzero((values >= start) & (values < end))

        if train_index.size == 0 or validation_index.size == 0:
            raise ValueError(
                f"fold {number} ({start.date()} -> {end.date()}) has "
                f"{train_index.size} training and {validation_index.size} validation rows; "
                "the data does not cover the configured folds"
            )

        folds.append(
            TimeFold(
                number=number,
                train_index=train_index,
                validation_index=validation_index,
                validation_start=start,
                validation_end=end,
            )
        )

    return folds


def describe_folds(folds: Sequence[TimeFold], dates: pd.Series) -> pd.DataFrame:
    """Tabulate the folds — for logging, the README and the report."""
    return pd.DataFrame(
        [
            {
                "fold": fold.number,
                "train_rows": fold.train_size,
                "train_start": dates.iloc[fold.train_index].min().date(),
                "train_end": dates.iloc[fold.train_index].max().date(),
                "validation_rows": fold.validation_size,
                "validation_start": fold.validation_start.date(),
                "validation_end": (fold.validation_end - pd.Timedelta(days=1)).date(),
            }
            for fold in folds
        ]
    ).set_index("fold")
