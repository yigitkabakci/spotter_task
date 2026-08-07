"""Out-of-fold target encoding — the one transformation in this project that touches the target.

Kept in its own module for that reason. Everything in `features.py` is target-free and can be
built on any dataset at any time; this cannot, and mixing the two would blur the distinction that
makes the rest of the pipeline easy to audit.

Used only by experiments E7a and E7b. It is **not** part of the primary pipeline.

The procedure, as registered in `reports/experiment_registry.md`:

1. Split the training rows into K inner folds, seeded.
2. Encode each inner-validation slice from target statistics computed on the other K-1 slices, so
   no row's own target ever contributes to its own encoding.
3. Encode `log(rate_ratio)` — the target with the distance effect removed — with the power law
   refitted inside each inner-training slice. Not the raw target: a city's mean rate largely
   reflects its typical haul length rather than its price level.
4. Smooth toward the training mean: `(sum + m * global) / (count + m)`, with m fixed at 20.
5. An unseen city receives the training mean. That is the cold-start path.
6. For rows outside the training slice, refit on all training rows and apply.

The API mirrors that asymmetry deliberately. :meth:`fit_transform` cross-fits and is the *only*
correct way to encode training rows; :meth:`transform` applies the full-training encoding and is
for validation rows. Calling `fit` then `transform` on training rows would hand the model an
encoding that has seen every row's own target — the exact failure this class exists to prevent —
so that path is not offered.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

DEFAULT_SMOOTHING = 20.0
DEFAULT_INNER_FOLDS = 5


def distance_adjusted_target(
    target: np.ndarray, distance: np.ndarray, coefficients: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """`log(rate_ratio)`: the log target with the fitted power law in distance removed.

    Returns the adjusted values and the coefficients, so a caller can fit on one slice and apply
    the same law to another.
    """
    if coefficients is None:
        coefficients = np.polyfit(np.log(distance), np.log(target), 1)
    return np.log(target) - np.polyval(coefficients, np.log(distance)), coefficients


@dataclass
class OutOfFoldTargetEncoder:
    """Encodes high-cardinality categoricals by their smoothed mean distance-adjusted rate."""

    columns: tuple[str, ...] = ("pickup", "delivery")
    smoothing: float = DEFAULT_SMOOTHING
    inner_folds: int = DEFAULT_INNER_FOLDS
    seed: int = 42

    global_mean_: float = field(init=False, default=np.nan)
    mappings_: dict[str, pd.Series] = field(init=False, default_factory=dict)

    @property
    def output_columns(self) -> list[str]:
        return [f"{column}_target" for column in self.columns]

    def _encode_from(self, frame: pd.DataFrame, adjusted: np.ndarray) -> dict[str, pd.Series]:
        """Smoothed per-category means, computed from the rows given and nothing else."""
        global_mean = float(np.mean(adjusted))
        mappings = {}
        for column in self.columns:
            grouped = pd.Series(adjusted, index=frame[column].to_numpy()).groupby(level=0)
            totals, counts = grouped.sum(), grouped.size()
            mappings[column] = (totals + self.smoothing * global_mean) / (counts + self.smoothing)
        return mappings

    def fit_transform(
        self, frame: pd.DataFrame, target: np.ndarray, distance: np.ndarray
    ) -> pd.DataFrame:
        """Cross-fitted encoding of the training rows, and fit for later `transform` calls."""
        if len(frame) != len(target) or len(frame) != len(distance):
            raise ValueError("frame, target and distance must be the same length")

        rng = np.random.default_rng(self.seed)
        assignments = rng.permutation(np.arange(len(frame)) % self.inner_folds)
        encoded = pd.DataFrame(
            np.nan, index=frame.index, columns=self.output_columns, dtype=float
        )

        for inner in range(self.inner_folds):
            is_inner_validation = assignments == inner
            inner_train = ~is_inner_validation
            # The power law is refitted inside the inner-training slice, so no part of the
            # adjustment for a held-out row is derived from that row.
            adjusted, _ = distance_adjusted_target(target[inner_train], distance[inner_train])
            mappings = self._encode_from(frame.loc[inner_train], adjusted)
            fallback = float(np.mean(adjusted))

            for column in self.columns:
                encoded.loc[is_inner_validation, f"{column}_target"] = (
                    frame.loc[is_inner_validation, column]
                    .map(mappings[column])
                    .fillna(fallback)
                    .to_numpy()
                )

        adjusted, _ = distance_adjusted_target(target, distance)
        self.global_mean_ = float(np.mean(adjusted))
        self.mappings_ = self._encode_from(frame, adjusted)
        return encoded

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Apply the full-training encoding. For validation rows, never for training rows."""
        if not self.mappings_:
            raise RuntimeError("call fit_transform on the training rows first")

        return pd.DataFrame(
            {
                f"{column}_target": frame[column]
                .map(self.mappings_[column])
                .fillna(self.global_mean_)
                .to_numpy()
                for column in self.columns
            },
            index=frame.index,
        )
