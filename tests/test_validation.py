"""Tests for the rolling-origin split.

The property that matters most is the one that cannot be checked by eye later: no fold may
contain a training row dated on or after its validation window. Everything else is bookkeeping.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from freight_rate.config import load_config
from freight_rate.data import load_raw
from freight_rate.validation import ROLLING_ORIGIN, describe_folds, make_time_folds

SPLIT = {
    "method": ROLLING_ORIGIN,
    "cutoff_date": "2025-09-01",
    "n_folds": 3,
    "horizon_months": 2,
}


@pytest.fixture(scope="module")
def dates() -> pd.Series:
    """One row per day across the training period, which is enough to exercise the logic."""
    return pd.Series(pd.date_range("2025-01-01", "2025-10-31", freq="D"))


@pytest.fixture(scope="module")
def real_dates() -> pd.Series:
    """The actual training dates, so the configured folds are proven against real data."""
    config = load_config()
    return pd.to_datetime(load_raw("train_test", config)["date"], format="%Y-%m-%d")


def test_fold_count(dates):
    assert len(make_time_folds(dates, SPLIT)) == SPLIT["n_folds"]


def test_no_training_row_reaches_into_its_validation_window(dates):
    for fold in make_time_folds(dates, SPLIT):
        assert dates.iloc[fold.train_index].max() < fold.validation_start


def test_validation_rows_fall_inside_their_window(dates):
    for fold in make_time_folds(dates, SPLIT):
        window = dates.iloc[fold.validation_index]
        assert window.min() >= fold.validation_start
        assert window.max() < fold.validation_end


def test_train_and_validation_never_overlap(dates):
    for fold in make_time_folds(dates, SPLIT):
        assert not np.intersect1d(fold.train_index, fold.validation_index).size


def test_training_window_expands(dates):
    sizes = [fold.train_size for fold in make_time_folds(dates, SPLIT)]
    assert sizes == sorted(sizes)
    assert len(set(sizes)) == len(sizes)


def test_validation_windows_are_contiguous_and_ordered(dates):
    folds = make_time_folds(dates, SPLIT)
    for earlier, later in zip(folds, folds[1:]):
        assert earlier.validation_end == later.validation_start


def test_last_fold_starts_at_the_configured_cutoff(dates):
    folds = make_time_folds(dates, SPLIT)
    assert folds[-1].validation_start == pd.Timestamp(SPLIT["cutoff_date"])


def test_every_window_spans_the_configured_horizon(dates):
    for fold in make_time_folds(dates, SPLIT):
        expected_end = fold.validation_start + pd.DateOffset(months=SPLIT["horizon_months"])
        assert fold.validation_end == expected_end


def test_folds_are_deterministic(dates):
    first, second = make_time_folds(dates, SPLIT), make_time_folds(dates, SPLIT)
    for a, b in zip(first, second):
        assert np.array_equal(a.train_index, b.train_index)
        assert np.array_equal(a.validation_index, b.validation_index)


def test_rejects_unknown_method(dates):
    with pytest.raises(ValueError, match="unsupported split method"):
        make_time_folds(dates, {**SPLIT, "method": "k_fold"})


def test_rejects_unparsed_dates(dates):
    with pytest.raises(TypeError, match="datetime64"):
        make_time_folds(dates.astype(str), SPLIT)


def test_rejects_missing_dates(dates):
    with_gap = dates.copy()
    with_gap.iloc[5] = pd.NaT
    with pytest.raises(ValueError, match="missing values"):
        make_time_folds(with_gap, SPLIT)


def test_rejects_configuration_the_data_cannot_cover(dates):
    with pytest.raises(ValueError, match="does not cover"):
        make_time_folds(dates, {**SPLIT, "n_folds": 12})


@pytest.mark.parametrize("n_folds", [1, 2, 3, 4])
def test_ordering_holds_for_other_fold_counts(dates, n_folds):
    for fold in make_time_folds(dates, {**SPLIT, "n_folds": n_folds}):
        assert dates.iloc[fold.train_index].max() < fold.validation_start


def test_configured_folds_work_on_the_real_training_data(real_dates):
    config = load_config()
    folds = make_time_folds(real_dates, config["split"])

    assert len(folds) == config["split"]["n_folds"]
    for fold in folds:
        assert fold.train_size > 0 and fold.validation_size > 0
        assert real_dates.iloc[fold.train_index].max() < fold.validation_start

    # Every training row is used exactly once as a validation row across the folds,
    # except the earliest months which only ever serve as training data.
    validated = np.concatenate([fold.validation_index for fold in folds])
    assert validated.size == np.unique(validated).size


def test_no_fold_reaches_into_the_real_validation_period(real_dates):
    """The last fold must stop before validation.csv begins, or the split is meaningless."""
    config = load_config()
    folds = make_time_folds(real_dates, config["split"])
    unlabelled_start = pd.Timestamp("2025-11-01")
    assert folds[-1].validation_end <= unlabelled_start


def test_describe_folds_reports_one_row_per_fold(real_dates):
    config = load_config()
    folds = make_time_folds(real_dates, config["split"])
    table = describe_folds(folds, real_dates)

    assert len(table) == len(folds)
    assert (table["train_rows"] > 0).all()
    assert (table["validation_rows"] > 0).all()
