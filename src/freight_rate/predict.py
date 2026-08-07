"""Final model training and inference.

Everything the two prediction paths share lives here, so `scripts/` stays thin. The reason that
matters is narrow and specific: **the smearing correction must be applied on every path**. It was
adopted in experiment E8, it cannot be recomputed at prediction time because there is no target
there, and applying it in one script while forgetting it in another would be silent and hard to
catch. There is therefore exactly one function that turns a model into dollars, and both scripts
call it.

A note on scope, because it looks like a contradiction. Throughout Milestones 3-5 every statistic
was fitted on `fold.train_index` alone. Here the preprocessor is fitted on all 48,000 rows of
`train-test.csv`. That is not a relaxation of the rule: fold discipline existed to protect held-out
rows during model *selection*, and at final training there are none. `validation.csv` is unlabelled
and never enters training at any point.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from freight_rate.features import build_features, make_preprocessor
from freight_rate.models import make_model

MODEL_KIND = "catboost"
ARTIFACT_NAME = "final_model.joblib"


@dataclass(frozen=True)
class FinalModel:
    """A trained model plus everything prediction needs and cannot recompute."""

    model: Any
    preprocessor: Any
    smearing_factor: float
    feature_columns: list[str]
    trained_rows: int
    fingerprint: dict[str, Any]

    def __str__(self) -> str:
        return (
            f"{MODEL_KIND} trained on {self.trained_rows:,} rows, "
            f"{len(self.feature_columns)} features, "
            f"smearing factor {self.smearing_factor:.6f}"
        )


def fingerprint(config: dict[str, Any]) -> dict[str, Any]:
    """The configuration a prediction depends on.

    Stored with the artifact so a stale model cannot be used silently against a changed config.
    Paths are excluded — moving a file does not invalidate a model.
    """
    return {
        "seed": config["seed"],
        "target": config["target"],
        "models": config["models"],
    }


def train_final_model(config: dict[str, Any]) -> FinalModel:
    """Train on the whole of `train-test.csv`, as Milestone 3 requires.

    No split, no fold: model selection is finished, so every labelled row is training data.
    """
    from freight_rate.data import load_raw

    train = load_raw("train_test", config)
    train["date"] = pd.to_datetime(train["date"], format="%Y-%m-%d")

    features = build_features(train)
    preprocessor = make_preprocessor(MODEL_KIND)
    preprocessor.fit(features)
    matrix = preprocessor.transform(features)

    target = train[config["target"]].to_numpy()
    if (target <= 0).any():
        raise ValueError("target must be positive dollars before taking logs")
    log_target = np.log(target)

    model = make_model(MODEL_KIND, config)
    model.fit(matrix, log_target)

    # Duan's smearing factor (experiment E8). Computed here because it needs the training
    # residuals, and stored because prediction has no target to recompute it from.
    smearing = 1.0
    if config["models"].get("smearing", False):
        smearing = float(np.mean(np.exp(log_target - model.predict(matrix))))

    return FinalModel(
        model=model,
        preprocessor=preprocessor,
        smearing_factor=smearing,
        feature_columns=list(features.columns),
        trained_rows=len(train),
        fingerprint=fingerprint(config),
    )


def artifact_path(config: dict[str, Any]) -> Path:
    return Path(config["paths"]["model_dir"]) / ARTIFACT_NAME


def save_artifact(artifact: FinalModel, config: dict[str, Any]) -> Path:
    path = artifact_path(config)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, path)
    return path


def load_artifact(config: dict[str, Any]) -> FinalModel:
    """Load the trained model, refusing one that no longer matches the configuration."""
    path = artifact_path(config)
    if not path.is_file():
        raise FileNotFoundError(
            f"no trained model at {path} — run `python scripts/train.py` first. "
            "The artifact is deliberately not committed; models/ is gitignored."
        )

    artifact: FinalModel = joblib.load(path)
    current = fingerprint(config)
    if artifact.fingerprint != current:
        raise RuntimeError(
            "the trained model was built under a different configuration and would give "
            "predictions that do not match config.yaml.\n"
            f"  artifact: {artifact.fingerprint}\n"
            f"  current : {current}\n"
            "Re-run `python scripts/train.py`."
        )
    return artifact


def predict_dollars(artifact: FinalModel, frame: pd.DataFrame) -> np.ndarray:
    """The only path from a raw frame to dollars. Both prediction scripts go through here.

    `frame` must already carry the full feature schema — for the December scenario that means
    `augment_december()` has run first, since that file ships without `market_index` or
    coordinates.
    """
    features = build_features(frame)
    if list(features.columns) != artifact.feature_columns:
        raise ValueError(
            "feature schema does not match the trained model.\n"
            f"  expected: {artifact.feature_columns}\n"
            f"  got     : {list(features.columns)}"
        )

    matrix = artifact.preprocessor.transform(features)
    predictions = np.exp(artifact.model.predict(matrix)) * artifact.smearing_factor

    if not np.isfinite(predictions).all():
        raise ValueError("model produced non-finite predictions")
    if (predictions <= 0).any():
        raise ValueError("model produced non-positive predictions, which score.py rejects")
    return predictions
