"""Experiments E1 and E2 — the outlier policy left open as risk R5.

Three arms, each differing from the reference by exactly one component:

    A (reference)  squared loss, all training rows
    B (E1)         squared loss, rows beyond 2x / 0.5x of their distance-implied rate
                   excluded FROM TRAINING ONLY
    C (E2)         robust loss (MAE), all training rows

B - A isolates the training set; C - A isolates the loss function. The original two-arm
design changed both at once and could not attribute a difference to either.

Every arm scores the whole validation slice of the fold, so the comparisons are paired row by
row. The power law defining `rate_ratio` is fitted on `fold.train_index` alone, so neither the
threshold nor the exclusion decision can see a validation row.

Also reports two diagnostics that cost nothing here because the machinery is already built:
how much of RMSE the contaminated population actually accounts for (risk R6), and whether the
under-prediction seen in E0 is present in-sample, which separates retransformation bias from
the trend clamping of risk R10.

    python scripts/ablate_outliers.py
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from freight_rate.config import load_config
from freight_rate.data import load_raw
from freight_rate.evaluate import mean_signed_error, paired_difference
from freight_rate.experiments import prepare, results_table, run_fold

MODEL_KIND = "catboost"  # the E0 winner; ablation conclusions are reported as model-specific
EXCLUSION_THRESHOLD = 2.0

ARMS = {
    "A_reference": {},
    "B_exclude_outliers": {"exclude_outliers_above": EXCLUSION_THRESHOLD},
    "C_robust_loss": {"objective": "absolute"},
}


def rate_ratio(frame: pd.DataFrame, train_index: np.ndarray, index: np.ndarray, target: str):
    """Actual / distance-implied rate, with the power law fitted on training rows only."""
    train = frame.iloc[train_index]
    slope, intercept = np.polyfit(
        np.log(train["distance"].to_numpy()), np.log(train[target].to_numpy()), 1
    )
    subset = frame.iloc[index]
    implied = np.exp(intercept) * subset["distance"].to_numpy() ** slope
    return subset[target].to_numpy() / implied


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        default="outlier_ablation.md",
        help="file name, written under the reports directory from config.yaml",
    )
    arguments = parser.parse_args()

    config = load_config()
    output_path = Path(config["paths"]["reports_dir"]) / arguments.output
    target = config["target"]
    frame, features, folds = prepare(config, load_raw("train_test", config))
    seed, resamples = int(config["seed"]), int(config["experiments"]["bootstrap_resamples"])

    results = {}
    for arm, overrides in ARMS.items():
        for fold in folds:
            started = time.perf_counter()
            result = run_fold(
                frame, features, fold, MODEL_KIND, config, experiment=arm, **overrides
            )
            results[(arm, fold.number)] = result
            excluded = fold.train_size - result.train_rows
            print(
                f"{arm:<19} fold {fold.number}  "
                f"MAE ${result.metrics['mae']:>8,.2f} ± {result.standard_errors['mae']:.2f}   "
                f"RMSE ${result.metrics['rmse']:>9,.2f}   "
                f"bias ${result.metrics['mean_signed_error']:>+8,.2f}   "
                f"trained on {result.train_rows:,} rows"
                f"{f' (-{excluded:,})' if excluded else ''}   "
                f"[{time.perf_counter() - started:.1f}s]"
            )
        print()

    decisive = folds[-1].number
    reference = results[("A_reference", decisive)]

    print("=" * 78)
    print(f"DECISION — fold {decisive}, each arm against the reference")
    print("=" * 78)
    comparisons = []
    for arm in ("B_exclude_outliers", "C_robust_loss"):
        for metric in ("mae", "rmse"):
            comparison = paired_difference(
                reference.actual, results[(arm, decisive)].predictions, reference.predictions,
                metric, seed=seed, n_resamples=resamples,
            )
            comparisons.append((arm, comparison))
            print(f"  {arm:<19} {comparison}")
    print()

    _report_noise_share(frame, folds[-1], reference, target)
    _report_in_sample_bias(frame, features, folds[-1], config, target)

    _write_report(output_path, results_table(list(results.values())), decisive, comparisons)
    print(f"\nWrote {output_path}")


def _report_noise_share(frame, fold, reference, target) -> None:
    """R6: how much of RMSE does the contaminated population actually account for?"""
    ratio = rate_ratio(frame, fold.train_index, fold.validation_index, target)
    contaminated = (ratio > EXCLUSION_THRESHOLD) | (ratio < 1 / EXCLUSION_THRESHOLD)
    squared = (reference.actual - reference.predictions) ** 2

    print("=" * 78)
    print("DIAGNOSTIC (R6) — is RMSE really dominated by the injected population?")
    print("=" * 78)
    print(f"  contaminated validation rows : {contaminated.sum():,} of {len(ratio):,} "
          f"({100 * contaminated.mean():.2f}%)")
    print(f"  share of total squared error : {100 * squared[contaminated].sum() / squared.sum():.1f}%")
    print(f"  RMSE on all rows             : ${np.sqrt(squared.mean()):,.2f}")
    print(f"  RMSE excluding them          : ${np.sqrt(squared[~contaminated].mean()):,.2f}")
    print(f"  MAE  on all rows             : "
          f"${np.abs(reference.actual - reference.predictions).mean():,.2f}")
    print(f"  MAE  excluding them          : "
          f"${np.abs(reference.actual - reference.predictions)[~contaminated].mean():,.2f}")
    print()


def _report_in_sample_bias(frame, features, fold, config, target) -> None:
    """R10 vs retransformation bias: the former is out-of-sample only, the latter is not."""
    from freight_rate.features import make_preprocessor
    from freight_rate.models import align_categoricals, fit_predict, make_model

    pre = make_preprocessor(MODEL_KIND)
    pre.fit(features.iloc[fold.train_index])
    train_matrix = pre.transform(features.iloc[fold.train_index])
    validation_matrix = pre.transform(features.iloc[fold.validation_index])
    train_matrix, validation_matrix = align_categoricals(
        MODEL_KIND, train_matrix, validation_matrix
    )

    train_target = frame[target].to_numpy()[fold.train_index]
    model = make_model(MODEL_KIND, config)
    in_sample = fit_predict(model, train_matrix, train_target, train_matrix)
    out_of_sample = np.exp(model.predict(validation_matrix))
    actual_validation = frame[target].to_numpy()[fold.validation_index]

    in_bias = mean_signed_error(train_target, in_sample)
    out_bias = mean_signed_error(actual_validation, out_of_sample)

    print("=" * 78)
    print("DIAGNOSTIC (R10) — separating retransformation bias from trend clamping")
    print("=" * 78)
    print(f"  in-sample mean signed error     : ${in_bias:>+8,.2f} "
          f"({100 * in_bias / train_target.mean():+.2f}% of the mean rate)")
    print(f"  out-of-sample mean signed error : ${out_bias:>+8,.2f} "
          f"({100 * out_bias / actual_validation.mean():+.2f}% of the mean rate)")
    print(f"  attributable to extrapolation   : ${out_bias - in_bias:>+8,.2f}")
    print("  In-sample bias cannot come from trend clamping — the model has seen those dates.")
    print("  Whatever remains out-of-sample is what E3/E4 have to explain.")
    print()


def _write_report(path, table, decisive, comparisons) -> None:
    lines = [
        "# Experiments E1 / E2 — outlier policy (risk R5)",
        "",
        f"Model: **{MODEL_KIND}** (the E0 winner). Conclusions are model-specific and reported as such.",
        "",
        "Three arms, each differing from the reference by exactly one component:",
        "",
        "| arm | loss | training rows |",
        "|---|---|---|",
        "| A (reference) | squared | all |",
        f"| B (E1) | squared | rows beyond {EXCLUSION_THRESHOLD:g}x / "
        f"{1 / EXCLUSION_THRESHOLD:g}x excluded **from training only** |",
        "| C (E2) | absolute (MAE) | all |",
        "",
        "Every arm scores the entire validation slice of its fold, so comparisons are paired",
        "row by row. The power law defining `rate_ratio` is fitted on training rows alone.",
        "",
        "## Fold-wise results",
        "",
        _markdown_table(table),
        "",
        f"## Decision (fold {decisive}, against the reference)",
        "",
        "| arm | metric | arm | reference | difference | paired SE | ratio | verdict |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for arm, comparison in comparisons:
        verdict = "separable" if comparison.separable else "**not separable**"
        lines.append(
            f"| {arm} | {comparison.metric} | {comparison.value_a:,.2f} | "
            f"{comparison.value_b:,.2f} | {comparison.difference:+,.2f} | "
            f"{comparison.standard_error:,.2f} | {comparison.ratio:.1f}x | {verdict} |"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _markdown_table(frame: pd.DataFrame) -> str:
    def cell(value) -> str:
        return f"{value:,.2f}" if isinstance(value, float) else str(value)

    header = "| " + " | ".join(frame.columns) + " |"
    divider = "|" + "|".join("---" for _ in frame.columns) + "|"
    rows = ["| " + " | ".join(cell(v) for v in row) + " |" for row in frame.itertuples(index=False)]
    return "\n".join([header, divider, *rows])


if __name__ == "__main__":
    main()
