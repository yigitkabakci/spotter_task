"""Metrics and uncertainty, in dollars only.

Every function here refuses anything but original-space values. The model is fitted on
`log(posted_rate)`, but the inverse transform happens in the prediction wrapper, so nothing
downstream of it ever sees log space — including these metrics. The positivity check is the
guard: log-space values would be negative for cheap loads and fail immediately.

Two kinds of uncertainty are produced, for two different purposes:

* :func:`bootstrap_se` — the standard error of one model's metric, for reporting.
* :func:`paired_difference` — the standard error of the *difference* between two models scored
  on the same rows, for decisions. Errors are strongly correlated across models on identical
  rows, so the paired standard error is much smaller than either marginal one, and it is the
  right quantity for "is A actually better than B".
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Callable

import numpy as np

Metric = Callable[[np.ndarray, np.ndarray], float]

DEFAULT_RESAMPLES = 1_000


def _check(actual: np.ndarray, predicted: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    if actual.shape != predicted.shape:
        raise ValueError(f"shape mismatch: {actual.shape} vs {predicted.shape}")
    if actual.size == 0:
        raise ValueError("no rows to score")
    if not np.isfinite(actual).all() or not np.isfinite(predicted).all():
        raise ValueError("actual and predicted must both be finite")
    if (actual <= 0).any() or (predicted <= 0).any():
        raise ValueError(
            "metrics operate on dollars, and rates are strictly positive — "
            "a non-positive value usually means log-space values leaked in"
        )
    return actual, predicted


def mae(actual: np.ndarray, predicted: np.ndarray) -> float:
    """Mean absolute error, dollars. Primary metric: robust to the ~1.41% injected noise."""
    actual, predicted = _check(actual, predicted)
    return float(np.mean(np.abs(actual - predicted)))


def rmse(actual: np.ndarray, predicted: np.ndarray) -> float:
    """Root mean squared error, dollars. Reported because the scorer's metric is undisclosed."""
    actual, predicted = _check(actual, predicted)
    return float(np.sqrt(np.mean((actual - predicted) ** 2)))


def median_ape(actual: np.ndarray, predicted: np.ndarray) -> float:
    """Median absolute percentage error. Safe here — the cheapest load is $57.22."""
    actual, predicted = _check(actual, predicted)
    return float(np.median(np.abs(actual - predicted) / actual) * 100)


def mean_signed_error(actual: np.ndarray, predicted: np.ndarray) -> float:
    """Mean of (predicted - actual), dollars. The level-bias diagnostic that risk R10 needs."""
    actual, predicted = _check(actual, predicted)
    return float(np.mean(predicted - actual))


METRICS: dict[str, Metric] = {
    "mae": mae,
    "rmse": rmse,
    "median_ape": median_ape,
    "mean_signed_error": mean_signed_error,
}


@lru_cache(maxsize=8)
def _resample_matrix(n_rows: int, n_resamples: int, seed: int) -> np.ndarray:
    """Bootstrap row indices, cached so paired comparisons reuse identical resamples."""
    rng = np.random.default_rng(seed)
    return rng.integers(0, n_rows, size=(n_resamples, n_rows), dtype=np.int32)


def bootstrap_se(
    actual: np.ndarray,
    predicted: np.ndarray,
    metric: str = "mae",
    seed: int = 42,
    n_resamples: int = DEFAULT_RESAMPLES,
) -> float:
    """Standard error of a metric, by resampling validation rows."""
    actual, predicted = _check(actual, predicted)
    function = METRICS[metric]
    draws = _resample_matrix(len(actual), n_resamples, seed)
    values = [function(actual[rows], predicted[rows]) for rows in draws]
    return float(np.std(values, ddof=1))


@dataclass(frozen=True)
class PairedComparison:
    """`difference` is metric(a) - metric(b): negative means `a` is better for error metrics."""

    metric: str
    value_a: float
    value_b: float
    difference: float
    standard_error: float

    @property
    def ratio(self) -> float:
        """|difference| in units of its own standard error.

        Zero difference is never separable, whatever the standard error — including the
        degenerate 0/0 case of two models that made identical predictions.
        """
        if self.difference == 0:
            return 0.0
        return abs(self.difference) / self.standard_error if self.standard_error else np.inf

    @property
    def separable(self) -> bool:
        """True when the gap exceeds twice the paired standard error."""
        return self.ratio > 2.0

    def __str__(self) -> str:
        verdict = "separable" if self.separable else "NOT separable"
        return (
            f"{self.metric}: {self.value_a:,.2f} vs {self.value_b:,.2f} "
            f"(diff {self.difference:+,.2f} ± {self.standard_error:,.2f}, "
            f"{self.ratio:.1f}x SE — {verdict})"
        )


def paired_difference(
    actual: np.ndarray,
    predicted_a: np.ndarray,
    predicted_b: np.ndarray,
    metric: str = "mae",
    seed: int = 42,
    n_resamples: int = DEFAULT_RESAMPLES,
) -> PairedComparison:
    """Compare two sets of predictions scored on the *same* rows.

    Both models are re-scored on each bootstrap resample, so the resampling noise cancels and
    what is left is the uncertainty of the difference itself.
    """
    actual, predicted_a = _check(actual, predicted_a)
    _, predicted_b = _check(actual, predicted_b)

    function = METRICS[metric]
    draws = _resample_matrix(len(actual), n_resamples, seed)
    differences = [
        function(actual[rows], predicted_a[rows]) - function(actual[rows], predicted_b[rows])
        for rows in draws
    ]

    return PairedComparison(
        metric=metric,
        value_a=function(actual, predicted_a),
        value_b=function(actual, predicted_b),
        difference=function(actual, predicted_a) - function(actual, predicted_b),
        standard_error=float(np.std(differences, ddof=1)),
    )
