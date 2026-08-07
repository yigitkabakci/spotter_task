"""Tests for the feature layer.

Two properties carry the weight here: the three datasets must produce an identical schema,
and the model-specific preprocessing must differ only where model capability forces it.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from freight_rate.config import load_config
from freight_rate.data import load_raw
from freight_rate.features import (
    BINARY_FEATURES,
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    NUMERIC_FEATURES,
    augment_december,
    build_city_coordinates,
    build_features,
    build_market_index_lookup,
    make_preprocessor,
)


@pytest.fixture(scope="module")
def config():
    return load_config()


def _with_dates(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    frame["date"] = pd.to_datetime(frame["date"], format="%Y-%m-%d")
    return frame


@pytest.fixture(scope="module")
def train(config):
    return _with_dates(load_raw("train_test", config))


@pytest.fixture(scope="module")
def validation(config):
    return _with_dates(load_raw("validation", config))


@pytest.fixture(scope="module")
def december(config):
    return _with_dates(load_raw("december_chart_inputs", config))


@pytest.fixture(scope="module")
def december_augmented(december, train, validation):
    return augment_december(
        december,
        build_market_index_lookup(validation),
        build_city_coordinates(train),
    )


# --------------------------------------------------------------------- build_features


def test_schema_is_identical_across_all_three_datasets(train, validation, december_augmented):
    schemas = [list(build_features(frame).columns)
               for frame in (train, validation, december_augmented)]
    assert schemas[0] == schemas[1] == schemas[2] == FEATURE_COLUMNS


def test_dtypes_are_identical_across_all_three_datasets(train, validation, december_augmented):
    dtypes = [build_features(frame).dtypes.astype(str).to_dict()
              for frame in (train, validation, december_augmented)]
    assert dtypes[0] == dtypes[1] == dtypes[2]


def test_categorical_columns_are_left_unencoded(train):
    features = build_features(train)
    for column in CATEGORICAL_FEATURES:
        assert features[column].dtype == object
    assert set(features["equipment"].unique()) == {"Dry Van", "Reefer", "Flatbed"}


def test_weight_sign_is_repaired_and_preserved(train):
    features = build_features(train)
    assert (features["weight"].dropna() >= 0).all()
    assert features["was_weight_negative"].sum() == int((train["weight"] < 0).sum())
    # The magnitude must survive the repair untouched.
    negative = train["weight"] < 0
    assert np.allclose(
        features.loc[negative, "weight"].to_numpy(),
        train.loc[negative, "weight"].abs().to_numpy(),
    )


def test_missing_indicators_match_the_raw_columns(train):
    features = build_features(train)
    assert features["weight_missing"].sum() == int(train["weight"].isna().sum())
    assert features["market_index_missing"].sum() == int(train["market_index"].isna().sum())


def test_quarter_end_flags_the_third_month_of_each_quarter(train):
    features = build_features(train)
    flagged = set(train.loc[features["quarter_end"].to_numpy(), "date"].dt.month.unique())
    assert flagged == {3, 6, 9}


def test_build_features_is_deterministic(train):
    first, second = build_features(train), build_features(train)
    pd.testing.assert_frame_equal(first, second)


def test_build_features_rejects_unparsed_dates(train):
    frame = train.copy()
    frame["date"] = frame["date"].astype(str)
    with pytest.raises(TypeError, match="datetime64"):
        build_features(frame)


def test_build_features_rejects_the_raw_december_schema(december):
    with pytest.raises(KeyError, match="augment_december"):
        build_features(december)


# --------------------------------------------------------------------- December path


def test_december_augmentation_fills_every_missing_column(december_augmented):
    assert len(december_augmented) == 31
    for column in ("market_index", "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"):
        assert column in december_augmented.columns
        assert december_augmented[column].notna().all()


def test_december_market_index_matches_the_daily_lookup(december_augmented, validation):
    lookup = build_market_index_lookup(validation)
    for _, row in december_augmented.iterrows():
        assert row["market_index"] == pytest.approx(lookup.loc[row["date"]])


def test_december_coordinates_match_the_city_lookup(december_augmented, train):
    coordinates = build_city_coordinates(train)
    row = december_augmented.iloc[0]
    assert row["pickup_lat"] == pytest.approx(coordinates.loc[row["pickup"], "lat"])
    assert row["delivery_lon"] == pytest.approx(coordinates.loc[row["delivery"], "lon"])


def test_market_index_lookup_is_read_only(validation):
    lookup = build_market_index_lookup(validation)
    with pytest.raises(ValueError):
        lookup.to_numpy()[0] = 1.0


def test_augment_december_fails_loudly_on_an_unknown_date(december, train, validation):
    lookup = build_market_index_lookup(validation).drop(index=pd.Timestamp("2025-12-15"))
    with pytest.raises(KeyError, match="2025-12-15"):
        augment_december(december, lookup, build_city_coordinates(train))


def test_augment_december_fails_loudly_on_an_unknown_city(december, train, validation):
    coordinates = build_city_coordinates(train).drop(index="Lexington")
    with pytest.raises(KeyError, match="Lexington"):
        augment_december(december, build_market_index_lookup(validation), coordinates)


def test_city_coordinates_are_unique_per_city(train):
    coordinates = build_city_coordinates(train)
    assert coordinates.index.is_unique
    assert len(coordinates) == 64


# --------------------------------------------------------------------- make_preprocessor


@pytest.mark.parametrize("model_kind", ["linear", "forest", "lightgbm", "catboost"])
def test_preprocessor_produces_a_frame_with_no_missing_values(train, model_kind):
    features = build_features(train)
    pre = make_preprocessor(model_kind)
    matrix = pre.fit_transform(features)

    assert isinstance(matrix, pd.DataFrame)
    assert len(matrix) == len(features)
    assert matrix[NUMERIC_FEATURES].notna().all().all()


@pytest.mark.parametrize("model_kind", ["linear", "forest"])
def test_one_hot_models_receive_no_raw_categoricals(train, model_kind):
    matrix = make_preprocessor(model_kind).fit_transform(build_features(train))
    assert not set(CATEGORICAL_FEATURES) & set(matrix.columns)
    assert all(pd.api.types.is_numeric_dtype(matrix[c]) or matrix[c].dtype == bool
               for c in matrix.columns)


@pytest.mark.parametrize("model_kind", ["lightgbm", "catboost"])
def test_native_categorical_models_receive_the_raw_columns(train, model_kind):
    matrix = make_preprocessor(model_kind).fit_transform(build_features(train))
    assert set(CATEGORICAL_FEATURES) <= set(matrix.columns)
    assert list(matrix.columns) == NUMERIC_FEATURES + BINARY_FEATURES + CATEGORICAL_FEATURES


def test_only_linear_regression_is_scaled(train):
    features = build_features(train)
    scaled = make_preprocessor("linear").fit_transform(features)
    unscaled = make_preprocessor("forest").fit_transform(features)

    assert scaled["distance"].mean() == pytest.approx(0.0, abs=1e-9)
    assert scaled["distance"].std(ddof=0) == pytest.approx(1.0)
    assert unscaled["distance"].mean() == pytest.approx(features["distance"].mean())


def test_all_four_models_receive_the_same_imputed_values(train):
    """Imputation is deliberately uniform: native NaN handling is a Milestone 5 ablation."""
    features = build_features(train)
    imputed = {
        kind: make_preprocessor(kind).fit_transform(features)["weight"]
        for kind in ("forest", "lightgbm", "catboost")
    }
    pd.testing.assert_series_equal(imputed["forest"], imputed["lightgbm"])
    pd.testing.assert_series_equal(imputed["forest"], imputed["catboost"])


def test_unseen_city_becomes_an_all_zero_block(train):
    features = build_features(train)
    pre = make_preprocessor("forest")
    pre.fit(features.iloc[:1000])

    unseen = features.iloc[:1].copy()
    unseen["pickup"] = "Atlantis"
    transformed = pre.transform(unseen)

    pickup_columns = [c for c in transformed.columns if c.startswith("pickup_")
                      and c not in ("pickup_lat", "pickup_lon")]
    assert pickup_columns, "expected one-hot columns for pickup"
    assert (transformed[pickup_columns].to_numpy() == 0).all()


def test_preprocessor_rejects_an_unknown_model_kind():
    with pytest.raises(ValueError, match="unknown model kind"):
        make_preprocessor("xgboost")


def test_preprocessor_is_returned_unfitted(train):
    from sklearn.exceptions import NotFittedError

    with pytest.raises(NotFittedError):
        make_preprocessor("linear").transform(build_features(train))
