"""Inference pipeline: the two prediction paths and the two submission files.

The properties checked here are `score.py`'s, restated independently. If the scorer's rules were
only enforced inside the scripts that write the files, a refactor could quietly break the
submission and nothing would notice until a reviewer ran the scorer.

The two on-disk deliverables are checked when they exist. They are build outputs, not source, so a
fresh clone has neither — those tests skip with the command that produces them.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from freight_rate.config import load_config
from freight_rate.data import load_raw
from freight_rate.features import (
    augment_december,
    build_city_coordinates,
    build_market_index_lookup,
)
from freight_rate.predict import (
    artifact_path,
    fingerprint,
    load_artifact,
    predict_dollars,
    train_final_model,
)

EXPECTED_VALIDATION_ROWS = 12_000
EXPECTED_DECEMBER_ROWS = 31
DECEMBER_COLUMNS = [
    "pickup", "delivery", "distance", "equipment", "weight", "date", "predicted_rate",
]


@pytest.fixture(scope="module")
def config():
    return load_config()


@pytest.fixture(scope="module")
def artifact(config):
    """Reuse the trained artifact when present; train one otherwise so tests never skip."""
    if artifact_path(config).is_file():
        return load_artifact(config)
    return train_final_model(config)


@pytest.fixture(scope="module")
def validation(config):
    frame = load_raw("validation", config)
    frame["date"] = pd.to_datetime(frame["date"], format="%Y-%m-%d")
    return frame


@pytest.fixture(scope="module")
def december_augmented(config):
    december = load_raw("december_chart_inputs", config)
    december["date"] = pd.to_datetime(december["date"], format="%Y-%m-%d")
    train = load_raw("train_test", config)
    validation = load_raw("validation", config)
    validation["date"] = pd.to_datetime(validation["date"], format="%Y-%m-%d")
    return december, augment_december(
        december, build_market_index_lookup(validation), build_city_coordinates(train)
    )


def _read(config, key: str) -> pd.DataFrame | None:
    path = Path(config["paths"][key])
    return pd.read_csv(path) if path.is_file() else None


# ------------------------------------------------------------------ the prediction paths


def test_validation_path_needs_no_augmentation(artifact, validation):
    """validation.csv already carries coordinates and market_index — only December does not."""
    predictions = predict_dollars(artifact, validation)
    assert len(predictions) == EXPECTED_VALIDATION_ROWS
    assert np.isfinite(predictions).all()
    assert (predictions > 0).all()


def test_december_path_goes_through_augment_december(artifact, december_augmented):
    raw, augmented = december_augmented
    added = set(augmented.columns) - set(raw.columns)
    assert added == {"market_index", "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"}

    predictions = predict_dollars(artifact, augmented)
    assert len(predictions) == EXPECTED_DECEMBER_ROWS
    assert (predictions > 0).all()


def test_raw_december_frame_cannot_be_predicted(artifact, december_augmented):
    """Without augmentation the schema is incomplete, and it must fail loudly rather than guess."""
    raw, _ = december_augmented
    with pytest.raises(KeyError, match="augment_december"):
        predict_dollars(artifact, raw)


def test_smearing_is_applied_on_every_path(artifact, validation, december_augmented):
    _, augmented = december_augmented
    assert artifact.smearing_factor > 1.0

    for frame in (validation, augmented):
        from freight_rate.features import build_features

        matrix = artifact.preprocessor.transform(build_features(frame))
        unsmeared = np.exp(artifact.model.predict(matrix))
        assert np.allclose(predict_dollars(artifact, frame), unsmeared * artifact.smearing_factor)


# ------------------------------------------------------------------ the artifact contract


def test_artifact_round_trip_preserves_predictions(config, artifact, validation, tmp_path):
    import joblib

    path = tmp_path / "artifact.joblib"
    joblib.dump(artifact, path)
    reloaded = joblib.load(path)

    assert np.allclose(predict_dollars(artifact, validation), predict_dollars(reloaded, validation))
    assert reloaded.smearing_factor == artifact.smearing_factor


def test_a_stale_artifact_is_refused(config, artifact, tmp_path, monkeypatch):
    """A model trained under a different config must not be used silently."""
    import joblib

    from freight_rate import predict as predict_module

    stale = type(artifact)(
        model=artifact.model,
        preprocessor=artifact.preprocessor,
        smearing_factor=artifact.smearing_factor,
        feature_columns=artifact.feature_columns,
        trained_rows=artifact.trained_rows,
        fingerprint={**fingerprint(config), "seed": 999},
    )
    path = tmp_path / "final_model.joblib"
    joblib.dump(stale, path)
    monkeypatch.setattr(predict_module, "artifact_path", lambda _config: path)

    with pytest.raises(RuntimeError, match="different configuration"):
        predict_module.load_artifact(config)


# ------------------------------------------------------------------ the submission files


def test_validation_output_satisfies_the_scorer(config):
    output = _read(config, "validation_predictions")
    if output is None:
        pytest.skip("run `python scripts/predict_validation.py` to produce this file")

    assert list(output.columns) == ["load_id", "predicted_rate"]
    assert len(output) == EXPECTED_VALIDATION_ROWS
    assert not output["load_id"].isna().any()
    assert not output["load_id"].duplicated().any()
    assert set(output["load_id"]) == {
        f"TE-{index:06d}" for index in range(1, EXPECTED_VALIDATION_ROWS + 1)
    }
    assert np.isfinite(output["predicted_rate"]).all()
    assert (output["predicted_rate"] > 0).all()


def test_validation_output_row_order_matches_the_template(config):
    output = _read(config, "validation_predictions")
    if output is None:
        pytest.skip("run `python scripts/predict_validation.py` to produce this file")
    template = load_raw("validation_predictions_template", config)
    assert output["load_id"].tolist() == template["load_id"].tolist()


def test_december_output_keeps_exactly_the_original_columns(config):
    """The augmented columns must never reach the file — score.py compares the column list."""
    output = _read(config, "december_predictions")
    if output is None:
        pytest.skip("run `python scripts/predict_december.py` to produce this file")

    assert list(output.columns) == DECEMBER_COLUMNS
    for leaked in ("market_index", "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"):
        assert leaked not in output.columns


def test_december_output_satisfies_the_scorer(config):
    output = _read(config, "december_predictions")
    if output is None:
        pytest.skip("run `python scripts/predict_december.py` to produce this file")

    assert len(output) == EXPECTED_DECEMBER_ROWS
    dates = pd.to_datetime(output["date"])
    assert not dates.duplicated().any()
    assert set(dates) == set(pd.date_range("2025-12-01", "2025-12-31", freq="D"))
    assert output["pickup"].eq("Lexington").all()
    assert output["delivery"].eq("Fort Wayne").all()
    assert output["equipment"].eq("Dry Van").all()
    assert np.isclose(output["distance"], 360.0).all()
    assert np.isclose(output["weight"], 32_000.0).all()
    assert (output["predicted_rate"] > 0).all()
