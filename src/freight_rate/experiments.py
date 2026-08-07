"""Running experiments over the rolling-origin folds.

One function does the work — :func:`run_fold` — and every experiment in the Milestone 5 matrix
is a single keyword argument to it. That is deliberate: an ablation that forks into its own code
path is an ablation whose "everything else identical" claim nobody can verify.

The fold contract, in one place:

* the preprocessor is fitted on `fold.train_index` and on nothing else;
* the target is logged immediately before `fit` and exponentiated immediately after `predict`;
* every arm of every experiment scores the *whole* validation slice of the fold, so comparisons
  are paired row by row. Excluding rows (experiment E1) affects training only.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from freight_rate.encoding import OutOfFoldTargetEncoder
from freight_rate.evaluate import METRICS, bootstrap_se
from freight_rate.features import build_features, make_preprocessor
from freight_rate.models import align_categoricals, fit_predict, make_model
from freight_rate.validation import TimeFold, make_time_folds

REPORTED_METRICS = ("mae", "rmse", "median_ape", "mean_signed_error")


@dataclass(frozen=True)
class FoldResult:
    experiment: str
    model_kind: str
    fold: int
    train_rows: int
    validation_rows: int
    metrics: dict[str, float]
    standard_errors: dict[str, float]
    predictions: np.ndarray = field(repr=False)
    actual: np.ndarray = field(repr=False)

    def as_row(self) -> dict[str, Any]:
        row = {
            "experiment": self.experiment,
            "model": self.model_kind,
            "fold": self.fold,
            "train_rows": self.train_rows,
            "validation_rows": self.validation_rows,
        }
        for name in REPORTED_METRICS:
            row[name] = self.metrics[name]
            row[f"{name}_se"] = self.standard_errors[name]
        return row


def training_rows_after_exclusion(
    frame: pd.DataFrame, train_index: np.ndarray, target: str, threshold: float
) -> np.ndarray:
    """Drop the injected-noise population from the training rows only (experiment E1).

    The power law that defines `rate_ratio` is fitted on `train_index` alone, so neither the
    threshold nor the exclusion decision can see a validation row. Rows beyond `threshold` or
    below its reciprocal are the population EDA §4.1 found beyond a genuine gap in the data.
    """
    subset = frame.iloc[train_index]
    log_distance = np.log(subset["distance"].to_numpy())
    log_rate = np.log(subset[target].to_numpy())

    slope, intercept = np.polyfit(log_distance, log_rate, 1)
    implied = np.exp(intercept) * subset["distance"].to_numpy() ** slope
    ratio = subset[target].to_numpy() / implied

    keep = (ratio <= threshold) & (ratio >= 1 / threshold)
    return train_index[keep]


def _log_trend_offsets(
    frame: pd.DataFrame, train_index: np.ndarray, validation_index: np.ndarray, target: str
) -> tuple[np.ndarray, np.ndarray]:
    """Log-space trend offsets for experiment E4.

    The slope is estimated on the training rows alone, then applied to both slices. Only the
    time-varying part is returned — the intercept is left in the target, so the model still fits
    the level and only the drift is handled explicitly. Extrapolating the slope past the training
    window is the point of the experiment, and its risk.
    """
    days = (frame["date"] - frame["date"].min()).dt.days.to_numpy(dtype=float)
    train_days = days[train_index]
    slope = np.polyfit(train_days, np.log(frame[target].to_numpy()[train_index]), 1)[0]
    centre = train_days.mean()
    return slope * (train_days - centre), slope * (days[validation_index] - centre)


def run_fold(
    frame: pd.DataFrame,
    features: pd.DataFrame,
    fold: TimeFold,
    model_kind: str,
    config: dict[str, Any],
    *,
    experiment: str = "E0_primary",
    objective: str = "squared",
    exclude_outliers_above: float | None = None,
    impute: bool = True,
    trend_handling: str = "none",
    city_encoding: str = "one_hot",
    smearing: bool = False,
) -> FoldResult:
    """Train one model on one fold and score it on that fold's validation slice.

    Every Milestone 5 ablation is one of these keyword arguments; everything else stays fixed.

    * `objective` — E2, robust loss.
    * `exclude_outliers_above` — E1, training-set exclusion.
    * `impute` — E5/E6, native NaN handling for the boosters.
    * `city_encoding` — E7a/E7b, out-of-fold target encoding for `pickup` / `delivery`.
    * `trend_handling` — E3/E4: `none`, `feature` (a time index the model can split on) or
      `detrend` (remove the training-window trend, model the residual, add it back).

    `features` must already carry the time index when `trend_handling="feature"` — build it with
    `build_features(frame, include_time_index=True)`.
    """
    if trend_handling not in {"none", "feature", "detrend"}:
        raise ValueError(f"unknown trend_handling {trend_handling!r}")

    target_column = config["target"]
    train_index = fold.train_index
    if exclude_outliers_above is not None:
        train_index = training_rows_after_exclusion(
            frame, train_index, target_column, exclude_outliers_above
        )

    train_features = features.iloc[train_index]
    validation_features = features.iloc[fold.validation_index]

    if city_encoding == "target":
        # E7a/E7b. Cross-fitted on the training rows, full-training encoding for validation —
        # the asymmetry is the point, so the encoder offers no fit-then-transform path.
        encoder = OutOfFoldTargetEncoder(seed=int(config["seed"]))
        encoded_train = encoder.fit_transform(
            train_features,
            frame[target_column].to_numpy()[train_index],
            frame["distance"].to_numpy()[train_index],
        )
        train_features = train_features.join(encoded_train)
        validation_features = validation_features.join(encoder.transform(validation_features))

    preprocessor = make_preprocessor(
        model_kind,
        impute=impute,
        include_time_index=trend_handling == "feature",
        city_encoding=city_encoding,
    )
    preprocessor.fit(train_features)  # the only fit on feature statistics
    train_matrix = preprocessor.transform(train_features)
    validation_matrix = preprocessor.transform(validation_features)
    train_matrix, validation_matrix = align_categoricals(
        model_kind, train_matrix, validation_matrix
    )

    train_target = frame[target_column].to_numpy()[train_index]
    actual = frame[target_column].to_numpy()[fold.validation_index]

    train_offset = predict_offset = None
    if trend_handling == "detrend":
        train_offset, predict_offset = _log_trend_offsets(
            frame, train_index, fold.validation_index, target_column
        )

    model = make_model(model_kind, config, objective=objective)
    predictions = fit_predict(
        model,
        train_matrix,
        train_target,
        validation_matrix,
        train_log_offset=train_offset,
        predict_log_offset=predict_offset,
        smearing=smearing,
    )

    resamples = int(config["experiments"]["bootstrap_resamples"])
    seed = int(config["seed"])
    return FoldResult(
        experiment=experiment,
        model_kind=model_kind,
        fold=fold.number,
        train_rows=len(train_index),
        validation_rows=fold.validation_size,
        metrics={name: METRICS[name](actual, predictions) for name in REPORTED_METRICS},
        standard_errors={
            name: bootstrap_se(actual, predictions, name, seed=seed, n_resamples=resamples)
            for name in REPORTED_METRICS
        },
        predictions=predictions,
        actual=actual,
    )


def prepare(
    config: dict[str, Any], frame: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, list[TimeFold]]:
    """Parsed frame, features and folds — built once, reused by every experiment."""
    frame = frame.copy()
    frame["date"] = pd.to_datetime(frame["date"], format="%Y-%m-%d")
    return frame, build_features(frame), make_time_folds(frame["date"], config["split"])


def results_table(results: list[FoldResult]) -> pd.DataFrame:
    return pd.DataFrame([result.as_row() for result in results])
