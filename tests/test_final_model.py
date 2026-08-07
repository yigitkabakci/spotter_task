"""Correctness checks on the final model and its two prediction paths.

Not performance tests — nothing here asserts an error level, because that would freeze a number
the pipeline is allowed to improve. These check the properties `score.py` requires and the
properties the Milestone 6 explainability numbers depend on.

The model is fitted once and shared across the module.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from catboost import Pool

from freight_rate.config import load_config
from freight_rate.data import load_raw
from freight_rate.features import (
    CATEGORICAL_FEATURES,
    augment_december,
    build_city_coordinates,
    build_features,
    build_market_index_lookup,
    make_preprocessor,
)
from freight_rate.models import fit_predict, make_model

MODEL_KIND = "catboost"


@pytest.fixture(scope="module")
def config():
    return load_config()


@pytest.fixture(scope="module")
def datasets(config):
    frames = {}
    for name in ("train_test", "validation", "december_chart_inputs"):
        frame = load_raw(name, config)
        frame["date"] = pd.to_datetime(frame["date"], format="%Y-%m-%d")
        frames[name] = frame
    return frames


@pytest.fixture(scope="module")
def fitted(config, datasets):
    """The final model: trained on all of train-test.csv, exactly as the submission will be."""
    train = datasets["train_test"]
    features = build_features(train)
    preprocessor = make_preprocessor(MODEL_KIND)
    preprocessor.fit(features)
    matrix = preprocessor.transform(features)

    model = make_model(MODEL_KIND, config)
    model.fit(matrix, np.log(train[config["target"]].to_numpy()))
    return model, preprocessor, matrix


def _predict(model, preprocessor, frame, config):
    matrix = preprocessor.transform(build_features(frame))
    residual = None
    return np.exp(model.predict(matrix)), matrix


# ------------------------------------------------------------------ score.py's requirements


def test_validation_predictions_satisfy_the_scorer(fitted, datasets, config):
    model, preprocessor, _ = fitted
    predictions, _ = _predict(model, preprocessor, datasets["validation"], config)

    assert len(predictions) == 12_000
    assert np.isfinite(predictions).all()
    assert (predictions > 0).all(), "score.py rejects non-positive predicted_rate"


def test_december_predictions_satisfy_the_scorer(fitted, datasets, config):
    model, preprocessor, _ = fitted
    december = augment_december(
        datasets["december_chart_inputs"],
        build_market_index_lookup(datasets["validation"]),
        build_city_coordinates(datasets["train_test"]),
    )
    predictions, _ = _predict(model, preprocessor, december, config)

    assert len(predictions) == 31
    assert np.isfinite(predictions).all()
    assert (predictions > 0).all()


def test_predictions_land_in_a_plausible_range(fitted, datasets, config):
    """A loose sanity band, not a performance assertion."""
    model, preprocessor, _ = fitted
    predictions, _ = _predict(model, preprocessor, datasets["validation"], config)
    observed = datasets["train_test"][config["target"]]

    assert predictions.min() > observed.min() / 10
    assert predictions.max() < observed.max() * 2


# ------------------------------------------------------------------ the log/exp contract


def test_exponentiating_guarantees_positive_predictions(fitted, datasets, config):
    """The reason no clipping is needed anywhere in the pipeline."""
    model, preprocessor, matrix = fitted
    log_predictions = model.predict(matrix)
    assert (np.exp(log_predictions) > 0).all()


def test_smearing_factor_is_a_small_upward_correction(fitted, datasets, config):
    model, preprocessor, matrix = fitted
    train = datasets["train_test"]
    residual = np.log(train[config["target"]].to_numpy()) - model.predict(matrix)
    factor = float(np.mean(np.exp(residual)))

    assert factor > 1.0, "smearing corrects upward for a right-skewed target"
    assert factor < 1.1, "a correction this large would mean the log fit is badly off"


def test_fit_predict_applies_smearing_only_when_asked(fitted, datasets, config):
    model, preprocessor, matrix = fitted
    train = datasets["train_test"]
    target = train[config["target"]].to_numpy()

    plain = fit_predict(make_model(MODEL_KIND, config), matrix, target, matrix.iloc[:200])
    smeared = fit_predict(
        make_model(MODEL_KIND, config), matrix, target, matrix.iloc[:200], smearing=True
    )
    assert (smeared > plain).all()


# ------------------------------------------------------------------ explainability integrity


def test_shap_values_reconstruct_the_prediction(fitted):
    """If this fails, every number in reports/explainability.md is meaningless."""
    model, _, matrix = fitted
    sample = matrix.iloc[:500]
    raw = model.get_feature_importance(
        Pool(sample, cat_features=CATEGORICAL_FEATURES), type="ShapValues"
    )
    reconstructed = raw.sum(axis=1)  # contributions plus the expected value
    assert np.allclose(reconstructed, model.predict(sample), atol=1e-6)


def test_missing_indicator_features_carry_almost_no_weight(fitted):
    """EDA said the missingness is MCAR; the model should agree rather than lean on it."""
    model, _, matrix = fitted
    importance = pd.Series(
        model.get_feature_importance(Pool(matrix, cat_features=CATEGORICAL_FEATURES)),
        index=matrix.columns,
    )
    indicators = ["weight_missing", "market_index_missing", "was_weight_negative"]
    assert importance[indicators].max() < 1.0, "an indicator carrying real weight contradicts MCAR"
