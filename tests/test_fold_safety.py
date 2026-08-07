"""Fold safety: no learned statistic may see a validation row.

A single test proving "training output is unchanged when validation rows change" would be
vacuous — it passes trivially for a pipeline that never fits on anything at all. So the two
tests here work as a pair:

* :func:`test_learned_statistics_are_scope_sensitive` shows that fitting scope *does* change
  the output, so the check below has something to catch.
* :func:`test_validation_rows_cannot_change_the_training_output` then shows that corrupting
  validation rows changes nothing, given the fold-scoped fit we actually use.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from freight_rate.config import load_config
from freight_rate.data import load_raw
from freight_rate.features import build_features, make_preprocessor
from freight_rate.validation import make_time_folds

MODEL_KINDS = ["linear", "forest", "lightgbm", "catboost"]


@pytest.fixture(scope="module")
def setup():
    config = load_config()
    frame = load_raw("train_test", config)
    frame["date"] = pd.to_datetime(frame["date"], format="%Y-%m-%d")
    features = build_features(frame)
    folds = make_time_folds(frame["date"], config["split"])
    return features, folds


def _fit_on_fold(features: pd.DataFrame, indices: np.ndarray, model_kind: str) -> pd.DataFrame:
    pre = make_preprocessor(model_kind)
    pre.fit(features.iloc[indices])
    return pre.transform(features.iloc[indices])


@pytest.mark.parametrize(
    ("model_kind", "probe"),
    [
        # Scaling touches every row, so any numeric column shows the difference.
        ("linear", "distance"),
        # Imputation only touches missing rows, so the probe has to be a column that has some.
        # `distance` is never missing, which is exactly why it would prove nothing here.
        ("forest", "weight"),
    ],
)
def test_learned_statistics_are_scope_sensitive(setup, model_kind, probe):
    """Establishes that the check below is not vacuous."""
    features, folds = setup
    fold = folds[-1]

    fold_scoped = _fit_on_fold(features, fold.train_index, model_kind)

    leaky = make_preprocessor(model_kind)
    leaky.fit(features)  # deliberately wrong: fitted on every row, validation included
    leaked = leaky.transform(features.iloc[fold.train_index])

    assert not np.allclose(fold_scoped[probe].to_numpy(), leaked[probe].to_numpy()), (
        f"fitting scope made no difference to {probe!r} — "
        "the fold-safety test below would prove nothing"
    )


@pytest.mark.parametrize("model_kind", MODEL_KINDS)
def test_validation_rows_cannot_change_the_training_output(setup, model_kind):
    features, folds = setup
    fold = folds[-1]

    baseline = _fit_on_fold(features, fold.train_index, model_kind)

    corrupted = features.copy()
    validation_rows = corrupted.index[fold.validation_index]
    corrupted.loc[validation_rows, "weight"] = 1e9
    corrupted.loc[validation_rows, "market_index"] = -1e9
    corrupted.loc[validation_rows, "distance"] = 1e9
    corrupted.loc[validation_rows, "pickup"] = "Atlantis"

    after = _fit_on_fold(corrupted, fold.train_index, model_kind)

    assert list(baseline.columns) == list(after.columns)
    pd.testing.assert_frame_equal(baseline, after)


@pytest.mark.parametrize("model_kind", MODEL_KINDS)
def test_every_fold_transforms_its_validation_slice_without_refitting(setup, model_kind):
    features, folds = setup
    for fold in folds:
        pre = make_preprocessor(model_kind)
        pre.fit(features.iloc[fold.train_index])

        train_matrix = pre.transform(features.iloc[fold.train_index])
        validation_matrix = pre.transform(features.iloc[fold.validation_index])

        assert list(train_matrix.columns) == list(validation_matrix.columns)
        assert len(train_matrix) == fold.train_size
        assert len(validation_matrix) == fold.validation_size


def test_imputation_median_comes_from_the_training_slice_only(setup):
    """Spot-check one learned statistic against its hand-computed fold-scoped value."""
    features, folds = setup
    fold = folds[-1]

    pre = make_preprocessor("forest")
    pre.fit(features.iloc[fold.train_index])
    fitted_medians = pre.named_transformers_["numeric"].named_steps["impute"].statistics_

    expected = features.iloc[fold.train_index]["weight"].median()
    assert fitted_medians[1] == pytest.approx(expected)
    assert fitted_medians[1] != pytest.approx(features["weight"].median())
