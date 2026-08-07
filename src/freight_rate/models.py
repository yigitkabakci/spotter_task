"""The four candidate models, and the target transform they share.

Hyperparameters come from `config.yaml`. They are equal-budget settings rather than library
defaults — the three tree models all get the same number of estimators, and both boosters the
same learning rate — so the primary comparison measures algorithm capacity rather than tuning
effort. Tuning happens only for the selected model, as a separate documented step.

**No early stopping.** Stopping on a fold's validation set would make that fold part of
training, which is the leakage this project is built to avoid.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import RegressorMixin
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import HuberRegressor, LinearRegression

from freight_rate.features import CATEGORICAL_FEATURES, MODEL_KINDS, NATIVE_CATEGORICAL_MODELS

# Objectives used by the outlier ablation (experiment E2). "squared" is the default.
ROBUST_OBJECTIVES = {"squared", "absolute"}


def make_model(model_kind: str, config: dict[str, Any], objective: str = "squared") -> RegressorMixin:
    """Build one unfitted candidate model.

    Parameters
    ----------
    model_kind:
        One of `linear`, `forest`, `lightgbm`, `catboost`.
    objective:
        `squared` for the primary comparison; `absolute` selects the robust loss used by
        experiment E2. Only the loss changes — every other setting is held identical.
    """
    if model_kind not in MODEL_KINDS:
        raise ValueError(
            f"unknown model kind {model_kind!r}; expected one of {', '.join(sorted(MODEL_KINDS))}"
        )
    if objective not in ROBUST_OBJECTIVES:
        raise ValueError(f"unknown objective {objective!r}; expected one of {ROBUST_OBJECTIVES}")

    settings = config["models"]
    seed = int(config["seed"])
    n_estimators = int(settings["n_estimators"])

    if model_kind == "linear":
        if objective == "absolute":
            return HuberRegressor(**settings.get("linear_robust", {}))
        return LinearRegression(**settings.get("linear", {}))

    if model_kind == "forest":
        return RandomForestRegressor(
            n_estimators=n_estimators,
            criterion="absolute_error" if objective == "absolute" else "squared_error",
            random_state=seed,
            **settings.get("forest", {}),
        )

    if model_kind == "lightgbm":
        from lightgbm import LGBMRegressor

        return LGBMRegressor(
            n_estimators=n_estimators,
            objective="mae" if objective == "absolute" else "regression",
            random_state=seed,
            **settings.get("lightgbm", {}),
        )

    from catboost import CatBoostRegressor

    return CatBoostRegressor(
        iterations=n_estimators,
        loss_function="MAE" if objective == "absolute" else "RMSE",
        random_seed=seed,
        cat_features=CATEGORICAL_FEATURES,
        **settings.get("catboost", {}),
    )


def align_categoricals(
    model_kind: str, train: pd.DataFrame, *others: pd.DataFrame
) -> tuple[pd.DataFrame, ...]:
    """Give a native-categorical model the dtype it needs, using training categories only.

    LightGBM reads `category` dtype; the category list must be fitted on the training rows and
    then imposed on the validation rows. Calling `.astype("category")` on each frame separately
    would assign different codes to the same city — a silent and very hard-to-spot bug.

    A category present in validation but not in training becomes NaN, which LightGBM treats as
    missing. That is the same unseen-city fallback the one-hot models get from an all-zero block.

    CatBoost consumes the object columns directly and handles unseen categories itself, so this
    is a no-op for it. For the one-hot models the columns are already gone.
    """
    if model_kind != "lightgbm":
        return (train, *others)

    dtypes = {
        column: pd.CategoricalDtype(categories=sorted(train[column].dropna().unique()))
        for column in CATEGORICAL_FEATURES
        if column in train.columns
    }
    return tuple(frame.astype(dtypes) for frame in (train, *others))


def fit_predict(
    model: RegressorMixin,
    train_matrix: pd.DataFrame,
    train_target: np.ndarray,
    predict_matrix: pd.DataFrame,
    *,
    train_log_offset: np.ndarray | None = None,
    predict_log_offset: np.ndarray | None = None,
    smearing: bool = False,
) -> np.ndarray:
    """Fit on the log target and return predictions in dollars.

    This is the only place the target transform is applied, and the only place it is undone.
    `log` goes on immediately before `fit`; `exp` comes off immediately after `predict`, so no
    caller ever holds a log-space value. Exponentiating also guarantees strictly positive
    predictions, which `score.py` requires.

    The optional log-space offsets exist for experiment E4 (detrend, model, reattach). Subtracting
    an offset before fitting and adding it back after predicting keeps the detrending a pure
    additive shift in log space, so `log` and `exp` still happen in exactly one place each rather
    than being duplicated into a second code path.
    """
    if (train_target <= 0).any():
        raise ValueError("target must be positive dollars — it is logged here, not by the caller")

    log_target = np.log(train_target)
    if train_log_offset is not None:
        log_target = log_target - train_log_offset

    model.fit(train_matrix, log_target)

    log_prediction = model.predict(predict_matrix)
    if predict_log_offset is not None:
        log_prediction = log_prediction + predict_log_offset
    predictions = np.exp(log_prediction)

    if smearing:
        # Duan's smearing estimator (experiment E8). Fitting on the log target with a squared
        # loss estimates the conditional mean of log(y); exponentiating therefore lands near the
        # conditional median in dollars, which is low for a right-skewed target. Multiplying by
        # the mean of exp(residual) corrects that.
        #
        # The residuals are in-sample, which is the standard formulation but under-states the
        # correction here: a boosted model's training residuals are optimistically small, so the
        # factor comes out closer to 1 than the out-of-sample truth. Recorded rather than
        # engineered around — an out-of-fold residual estimate would be a different experiment.
        residuals = log_target - model.predict(train_matrix)
        predictions = predictions * float(np.mean(np.exp(residuals)))

    return predictions
