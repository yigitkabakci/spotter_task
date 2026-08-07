"""Decision points and error paths that the rest of the suite never reaches.

Written after a coverage pass in Milestone 8. Each test here corresponds to a specific branch or
guard that was measured as untested — not to a general wish for higher coverage. Display code
(`__str__`) and CLI argument parsing are deliberately left uncovered and are listed as known gaps
in the coverage report rather than padded with tests that assert nothing about behaviour.

The most substantial gap this closes is `train_final_model` and `save_artifact`: the functions that
produce the submission model were never executed by the suite, because the shared fixture reuses an
artifact from disk when one exists. Coverage that depends on machine state is not coverage.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from freight_rate import predict as predict_module
from freight_rate.config import load_config
from freight_rate.data import load_raw
from freight_rate.features import (
    TIME_INDEX,
    augment_december,
    build_city_coordinates,
    build_features,
    build_market_index_lookup,
    make_preprocessor,
)
from freight_rate.predict import (
    FinalModel,
    load_artifact,
    predict_dollars,
    save_artifact,
    train_final_model,
)
from freight_rate.validation import ROLLING_ORIGIN, make_time_folds


@pytest.fixture(scope="module")
def config():
    return load_config()


@pytest.fixture(scope="module")
def train(config):
    frame = load_raw("train_test", config)
    frame["date"] = pd.to_datetime(frame["date"], format="%Y-%m-%d")
    return frame


@pytest.fixture(scope="module")
def validation(config):
    frame = load_raw("validation", config)
    frame["date"] = pd.to_datetime(frame["date"], format="%Y-%m-%d")
    return frame


# ---------------------------------------------------------------- the production training path


def test_train_final_model_round_trips_through_disk(config, validation, tmp_path, monkeypatch):
    """Trains for real. The submission model's own code path should not go untested."""
    path = tmp_path / "final_model.joblib"
    monkeypatch.setattr(predict_module, "artifact_path", lambda _config: path)

    artifact = train_final_model(config)
    assert artifact.trained_rows == 48_000
    assert artifact.smearing_factor > 1.0
    assert len(artifact.feature_columns) == 14

    assert save_artifact(artifact, config) == path
    reloaded = load_artifact(config)

    sample = validation.head(200)
    assert np.allclose(predict_dollars(artifact, sample), predict_dollars(reloaded, sample))


def test_load_artifact_without_a_trained_model_names_the_fix(config, tmp_path, monkeypatch):
    monkeypatch.setattr(predict_module, "artifact_path", lambda _config: tmp_path / "absent.joblib")
    with pytest.raises(FileNotFoundError, match="scripts/train.py"):
        load_artifact(config)


# ---------------------------------------------------------------- predict_dollars guards


class _StubModel:
    """Returns whatever log-space values a test needs, to reach guards a real model never trips."""

    def __init__(self, value: float):
        self.value = value

    def predict(self, matrix):
        return np.full(len(matrix), self.value)


def _stub_artifact(config, train, value: float, feature_columns=None) -> FinalModel:
    preprocessor = make_preprocessor("catboost")
    features = build_features(train.head(50))
    preprocessor.fit(features)
    return FinalModel(
        model=_StubModel(value),
        preprocessor=preprocessor,
        smearing_factor=1.0,
        feature_columns=feature_columns or list(features.columns),
        trained_rows=50,
        fingerprint=predict_module.fingerprint(config),
    )


def test_predict_dollars_rejects_a_schema_that_does_not_match_the_model(config, train):
    artifact = _stub_artifact(config, train, 7.0, feature_columns=["distance", "weight"])
    with pytest.raises(ValueError, match="feature schema does not match"):
        predict_dollars(artifact, train.head(10))


def test_predict_dollars_rejects_non_finite_predictions(config, train):
    artifact = _stub_artifact(config, train, np.inf)
    with pytest.raises(ValueError, match="non-finite"):
        predict_dollars(artifact, train.head(10))


def test_predict_dollars_rejects_predictions_that_underflow_to_zero(config, train):
    """exp() of a large negative log value is 0.0, which score.py rejects."""
    artifact = _stub_artifact(config, train, -800.0)
    with pytest.raises(ValueError, match="non-positive"):
        predict_dollars(artifact, train.head(10))


# ---------------------------------------------------------------- make_preprocessor branches


def test_imputation_cannot_be_disabled_for_models_that_reject_nan(config):
    for model_kind in ("linear", "forest"):
        with pytest.raises(ValueError, match="cannot consume missing values"):
            make_preprocessor(model_kind, impute=False)


def test_native_models_can_pass_nan_through(train):
    """The E5/E6 ablation path: no imputer in the numeric block."""
    features = build_features(train)
    matrix = make_preprocessor("lightgbm", impute=False).fit_transform(features)
    assert matrix["weight"].isna().sum() == int(train["weight"].isna().sum())


def test_unknown_city_encoding_is_rejected():
    with pytest.raises(ValueError, match="unknown city_encoding"):
        make_preprocessor("forest", city_encoding="frequency")


def test_target_encoding_replaces_the_city_columns(train):
    """The E7 path: pickup/delivery arrive pre-encoded, equipment stays one-hot."""
    features = build_features(train.head(500))
    features = features.assign(pickup_target=0.1, delivery_target=-0.1)

    matrix = make_preprocessor("forest", city_encoding="target").fit_transform(features)
    assert {"pickup_target", "delivery_target"} <= set(matrix.columns)
    assert not any(column.startswith("pickup_") and column.endswith(tuple("0123456789"))
                   for column in matrix.columns)
    assert any(column.startswith("equipment_") for column in matrix.columns)


def test_time_index_adds_exactly_one_column(train):
    """The E3 path, off by default since amendment A2 selected T0."""
    without = build_features(train.head(100))
    with_index = build_features(train.head(100), include_time_index=True)

    assert len(with_index.columns) == len(without.columns) + 1
    assert TIME_INDEX in with_index.columns
    assert (with_index[TIME_INDEX] >= 0).all()


# ---------------------------------------------------------------- lookup invariants


def test_a_city_with_two_coordinate_pairs_is_refused(train):
    """The invariant the December coordinate lookup depends on, checked rather than assumed."""
    corrupted = train.head(1000).copy()
    corrupted.iloc[0, corrupted.columns.get_loc("pickup_lat")] += 5.0

    with pytest.raises(ValueError, match=corrupted.iloc[0]["pickup"]):
        build_city_coordinates(corrupted)


def test_market_index_lookup_requires_parsed_dates(validation):
    unparsed = validation.copy()
    unparsed["date"] = unparsed["date"].astype(str)
    with pytest.raises(TypeError, match="datetime64"):
        build_market_index_lookup(unparsed)


def test_market_index_lookup_refuses_a_date_with_no_values(validation):
    hollow = validation.copy()
    target_day = hollow["date"].iloc[0]
    hollow.loc[hollow["date"] == target_day, "market_index"] = np.nan

    with pytest.raises(ValueError, match="no non-null market_index"):
        build_market_index_lookup(hollow)


def test_augment_december_requires_parsed_dates(config, train, validation):
    december = load_raw("december_chart_inputs", config)  # dates left as strings
    with pytest.raises(TypeError, match="datetime64"):
        augment_december(
            december, build_market_index_lookup(validation), build_city_coordinates(train)
        )


# ---------------------------------------------------------------- configuration guards


@pytest.mark.parametrize("override", [{"n_folds": 0}, {"horizon_months": 0}])
def test_a_nonsensical_fold_configuration_is_refused(override):
    split = {
        "method": ROLLING_ORIGIN, "cutoff_date": "2025-09-01", "n_folds": 3, "horizon_months": 2,
        **override,
    }
    dates = pd.Series(pd.date_range("2025-01-01", "2025-10-31", freq="D"))
    with pytest.raises(ValueError, match="at least 1"):
        make_time_folds(dates, split)


def test_load_raw_names_the_valid_datasets_when_given_a_bad_one(config):
    with pytest.raises(ValueError, match="expected one of"):
        load_raw("test_set", config)


# ---------------------------------------------------------------- the one experiment-path guard


def test_outlier_exclusion_fits_its_threshold_on_training_rows_only(config, train):
    """`experiments.py` is otherwise untested — see the coverage note in reports/.

    This function is the exception worth covering: experiment E1 rejected outlier exclusion, and
    that rejection is only trustworthy if the exclusion itself was fold-safe. It fits the power
    law that defines `rate_ratio`, and a validation row leaking into that fit would have shifted
    the threshold for every training row.
    """
    from freight_rate.experiments import training_rows_after_exclusion
    from freight_rate.validation import make_time_folds

    fold = make_time_folds(train["date"], config["split"])[-1]
    kept = training_rows_after_exclusion(train, fold.train_index, config["target"], 2.0)

    assert set(kept) <= set(fold.train_index), "exclusion returned rows outside the training slice"
    assert len(kept) < fold.train_size, "nothing was excluded at a 2x threshold"
    assert (len(fold.train_index) - len(kept)) / fold.train_size < 0.02, "excluded far too much"

    # Corrupting validation rows must not move the threshold, because they are never in the fit.
    corrupted = train.copy()
    corrupted.iloc[fold.validation_index, corrupted.columns.get_loc(config["target"])] *= 100
    assert np.array_equal(
        kept, training_rows_after_exclusion(corrupted, fold.train_index, config["target"], 2.0)
    )
