"""Tests for the metric layer.

The guard worth having here is the positivity check: it is what stops log-space values reaching
a dollar metric, which would produce a plausible-looking number that means nothing.
"""
from __future__ import annotations

import numpy as np
import pytest

from freight_rate.evaluate import (
    bootstrap_se,
    mae,
    mean_signed_error,
    median_ape,
    paired_difference,
    rmse,
)

ACTUAL = np.array([100.0, 200.0, 300.0, 400.0])
PREDICTED = np.array([110.0, 190.0, 330.0, 360.0])


def test_metrics_match_hand_computed_values():
    # errors: +10, -10, +30, -40
    assert mae(ACTUAL, PREDICTED) == pytest.approx(22.5)
    assert rmse(ACTUAL, PREDICTED) == pytest.approx(np.sqrt((100 + 100 + 900 + 1600) / 4))
    assert mean_signed_error(ACTUAL, PREDICTED) == pytest.approx(-2.5)
    # percentage errors: 10%, 5%, 10%, 10% -> median 10%
    assert median_ape(ACTUAL, PREDICTED) == pytest.approx(10.0)


def test_perfect_predictions_score_zero():
    assert mae(ACTUAL, ACTUAL) == 0.0
    assert rmse(ACTUAL, ACTUAL) == 0.0
    assert median_ape(ACTUAL, ACTUAL) == 0.0


@pytest.mark.parametrize("metric", [mae, rmse, median_ape, mean_signed_error])
def test_log_space_values_are_rejected(metric):
    """A negative value is the signature of log-space input leaking through."""
    with pytest.raises(ValueError, match="log-space"):
        metric(ACTUAL, np.log(PREDICTED) - 10)


def test_shape_mismatch_is_rejected():
    with pytest.raises(ValueError, match="shape mismatch"):
        mae(ACTUAL, PREDICTED[:2])


def test_empty_input_is_rejected():
    with pytest.raises(ValueError, match="no rows"):
        mae(np.array([]), np.array([]))


def test_non_finite_input_is_rejected():
    with pytest.raises(ValueError, match="finite"):
        mae(ACTUAL, np.array([110.0, np.nan, 330.0, 360.0]))


def test_bootstrap_standard_error_is_deterministic():
    first = bootstrap_se(ACTUAL, PREDICTED, "mae", seed=42, n_resamples=200)
    second = bootstrap_se(ACTUAL, PREDICTED, "mae", seed=42, n_resamples=200)
    assert first == second
    assert first > 0


def test_bootstrap_standard_error_shrinks_as_rows_grow():
    rng = np.random.default_rng(0)
    small_actual = rng.uniform(500, 5000, 200)
    small_predicted = small_actual * rng.uniform(0.9, 1.1, 200)
    large_actual = rng.uniform(500, 5000, 5000)
    large_predicted = large_actual * rng.uniform(0.9, 1.1, 5000)

    small = bootstrap_se(small_actual, small_predicted, "mae", n_resamples=200)
    large = bootstrap_se(large_actual, large_predicted, "mae", n_resamples=200)
    assert large < small


def test_paired_difference_reports_the_better_model_as_negative():
    better = ACTUAL + 1.0
    worse = ACTUAL + 100.0
    comparison = paired_difference(ACTUAL, better, worse, "mae", n_resamples=200)

    assert comparison.difference < 0
    assert comparison.value_a < comparison.value_b
    assert comparison.separable


def test_identical_predictions_are_not_separable():
    comparison = paired_difference(ACTUAL, PREDICTED, PREDICTED, "mae", n_resamples=200)
    assert comparison.difference == 0
    assert not comparison.separable


def test_paired_standard_error_is_smaller_than_the_marginal_ones():
    """The reason decisions use the paired SE: shared row noise cancels."""
    rng = np.random.default_rng(7)
    actual = rng.uniform(500, 5000, 3000)
    shared_noise = rng.normal(0, 400, 3000)
    predicted_a = np.abs(actual + shared_noise + rng.normal(0, 20, 3000))
    predicted_b = np.abs(actual + shared_noise + rng.normal(0, 20, 3000) + 15)

    comparison = paired_difference(actual, predicted_a, predicted_b, "mae", n_resamples=300)
    marginal = bootstrap_se(actual, predicted_a, "mae", n_resamples=300)
    assert comparison.standard_error < marginal


def test_paired_comparison_string_states_the_verdict():
    comparison = paired_difference(ACTUAL, ACTUAL + 1.0, ACTUAL + 100.0, "mae", n_resamples=200)
    assert "separable" in str(comparison)
    assert "mae" in str(comparison)
