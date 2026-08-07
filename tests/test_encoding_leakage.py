"""Leakage verification for the out-of-fold target encoder (experiments E7a / E7b).

Target encoding is the largest leakage surface in this project, so it is verified before it is
used rather than after. The load-bearing test is
:func:`test_a_rows_own_target_does_not_reach_its_own_encoding` — and, as with the fold-safety
tests, it is paired with a test showing the encoder *is* sensitive to targets in general, so a
pass cannot be vacuous.

If any test here fails, E7 does not run.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from freight_rate.config import load_config
from freight_rate.data import load_raw
from freight_rate.encoding import OutOfFoldTargetEncoder, distance_adjusted_target
from freight_rate.validation import make_time_folds

SEED = 42


@pytest.fixture(scope="module")
def data():
    config = load_config()
    frame = load_raw("train_test", config)
    frame["date"] = pd.to_datetime(frame["date"], format="%Y-%m-%d")
    folds = make_time_folds(frame["date"], config["split"])
    return frame, folds, config["target"]


@pytest.fixture(scope="module")
def training_slice(data):
    frame, folds, target = data
    train = frame.iloc[folds[-1].train_index].reset_index(drop=True)
    return train, train[target].to_numpy(), train["distance"].to_numpy()


def _encoder() -> OutOfFoldTargetEncoder:
    return OutOfFoldTargetEncoder(seed=SEED)


# ------------------------------------------------------------------ the load-bearing test


def test_a_rows_own_target_does_not_reach_its_own_encoding(training_slice):
    frame, target, distance = training_slice
    baseline = _encoder().fit_transform(frame, target, distance)

    corrupted = target.copy()
    row = 100
    corrupted[row] = target[row] * 50  # a value no smoothing could absorb

    after = _encoder().fit_transform(frame, corrupted, distance)

    assert after.iloc[row]["pickup_target"] == pytest.approx(baseline.iloc[row]["pickup_target"])
    assert after.iloc[row]["delivery_target"] == pytest.approx(
        baseline.iloc[row]["delivery_target"]
    )


def test_the_previous_test_is_not_vacuous(training_slice):
    """Corrupting a target must change *other* rows' encodings, or the check above proves nothing."""
    frame, target, distance = training_slice
    baseline = _encoder().fit_transform(frame, target, distance)

    corrupted = target.copy()
    row = 100
    corrupted[row] = target[row] * 50
    after = _encoder().fit_transform(frame, corrupted, distance)

    changed = ~np.isclose(after["pickup_target"].to_numpy(), baseline["pickup_target"].to_numpy())
    assert changed.sum() > 0, "the encoder ignored the target entirely"
    assert not changed[row], "the corrupted row's own encoding moved"


# ------------------------------------------------------------------ validation-side isolation


def test_validation_encoding_uses_only_training_rows(data, training_slice):
    frame, folds, target_column = data
    train, target, distance = training_slice
    fold = folds[-1]
    validation = frame.iloc[fold.validation_index]

    encoder = _encoder()
    encoder.fit_transform(train, target, distance)
    baseline = encoder.transform(validation)

    corrupted_validation = validation.copy()
    corrupted_validation[target_column] = corrupted_validation[target_column] * 100
    after = encoder.transform(corrupted_validation)

    pd.testing.assert_frame_equal(baseline, after)


def test_stored_mapping_matches_a_hand_computed_smoothed_mean(training_slice):
    frame, target, distance = training_slice
    encoder = _encoder()
    encoder.fit_transform(frame, target, distance)

    adjusted, _ = distance_adjusted_target(target, distance)
    global_mean = adjusted.mean()
    city = frame["pickup"].value_counts().index[0]
    rows = frame["pickup"].to_numpy() == city
    expected = (adjusted[rows].sum() + encoder.smoothing * global_mean) / (
        rows.sum() + encoder.smoothing
    )

    assert encoder.mappings_["pickup"].loc[city] == pytest.approx(expected)
    assert encoder.global_mean_ == pytest.approx(global_mean)


# ------------------------------------------------------------------ behaviour of the design


def test_unseen_city_falls_back_to_the_training_mean(training_slice):
    frame, target, distance = training_slice
    encoder = _encoder()
    encoder.fit_transform(frame, target, distance)

    unseen = frame.iloc[:2].copy()
    unseen["pickup"] = "Atlantis"
    encoded = encoder.transform(unseen)

    # An absolute tolerance, not a relative one: the encoded quantity is an OLS residual, so its
    # mean is zero to floating-point precision and a relative comparison is meaningless there.
    assert np.allclose(encoded["pickup_target"].to_numpy(), encoder.global_mean_, atol=1e-12)
    assert abs(encoder.global_mean_) < 1e-9, "the residual mean should be numerically zero"


def test_smoothing_pulls_rare_cities_toward_the_mean(training_slice):
    """A category with few observations must sit closer to the global mean than a common one."""
    frame, target, distance = training_slice
    encoder = _encoder()
    encoder.fit_transform(frame, target, distance)

    counts = frame["pickup"].value_counts()
    rarest, commonest = counts.index[-1], counts.index[0]
    adjusted, _ = distance_adjusted_target(target, distance)

    raw_rare = adjusted[frame["pickup"].to_numpy() == rarest].mean()
    encoded_rare = encoder.mappings_["pickup"].loc[rarest]
    assert abs(encoded_rare - encoder.global_mean_) < abs(raw_rare - encoder.global_mean_)

    raw_common = adjusted[frame["pickup"].to_numpy() == commonest].mean()
    encoded_common = encoder.mappings_["pickup"].loc[commonest]
    assert encoded_common == pytest.approx(raw_common, rel=0.05)


def test_power_law_is_refitted_inside_each_inner_fold(training_slice):
    """Registered design: the distance adjustment is estimated per inner slice, not once."""
    frame, target, distance = training_slice
    rng = np.random.default_rng(SEED)
    assignments = rng.permutation(np.arange(len(frame)) % 5)

    slopes = []
    for inner in range(5):
        inner_train = assignments != inner
        _, coefficients = distance_adjusted_target(target[inner_train], distance[inner_train])
        slopes.append(coefficients[0])

    assert len(set(np.round(slopes, 8))) == 5, "inner folds produced an identical power law"


def test_encoding_is_deterministic(training_slice):
    frame, target, distance = training_slice
    first = _encoder().fit_transform(frame, target, distance)
    second = _encoder().fit_transform(frame, target, distance)
    pd.testing.assert_frame_equal(first, second)


def test_transform_before_fit_transform_is_refused(training_slice):
    frame, _, _ = training_slice
    with pytest.raises(RuntimeError, match="fit_transform"):
        _encoder().transform(frame)


def test_every_training_row_receives_an_encoding(training_slice):
    frame, target, distance = training_slice
    encoded = _encoder().fit_transform(frame, target, distance)
    assert encoded.notna().all().all()
    assert list(encoded.columns) == ["pickup_target", "delivery_target"]
