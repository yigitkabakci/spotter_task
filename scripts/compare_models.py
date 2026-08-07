"""Experiment E0 — the primary four-model comparison.

Trains Linear Regression, Random Forest, LightGBM and CatBoost across the three rolling-origin
folds on identical median-imputed data, and reports fold-wise MAE, RMSE, median APE and mean
signed error with bootstrap standard errors. Model selection is decided on the last fold using
paired standard errors; earlier folds are stability evidence only.

    python scripts/compare_models.py
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd

from freight_rate.config import load_config
from freight_rate.data import load_raw
from freight_rate.evaluate import paired_difference
from freight_rate.experiments import prepare, results_table, run_fold

MODEL_KINDS = ["linear", "forest", "lightgbm", "catboost"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        default="model_comparison.md",
        help="file name, written under the reports directory from config.yaml",
    )
    arguments = parser.parse_args()

    config = load_config()
    output_path = Path(config["paths"]["reports_dir"]) / arguments.output
    frame, features, folds = prepare(config, load_raw("train_test", config))
    print(f"{len(frame):,} rows | {features.shape[1]} features | {len(folds)} folds\n")

    results = []
    for model_kind in MODEL_KINDS:
        for fold in folds:
            started = time.perf_counter()
            result = run_fold(frame, features, fold, model_kind, config)
            results.append(result)
            print(
                f"{model_kind:<9} fold {fold.number}  "
                f"MAE ${result.metrics['mae']:>8,.2f} ± {result.standard_errors['mae']:.2f}   "
                f"RMSE ${result.metrics['rmse']:>9,.2f}   "
                f"medAPE {result.metrics['median_ape']:>5.2f}%   "
                f"bias ${result.metrics['mean_signed_error']:>+8,.2f}   "
                f"[{time.perf_counter() - started:.1f}s]"
            )
        print()

    table = results_table(results)
    decisive = max(fold.number for fold in folds)
    final = {result.model_kind: result for result in results if result.fold == decisive}
    ranking = sorted(final, key=lambda kind: final[kind].metrics["mae"])
    best = ranking[0]

    print(f"Fold {decisive} ranking by MAE: " + " < ".join(ranking))
    print(f"\nPaired comparisons against {best} on fold {decisive}:")
    comparisons = []
    for challenger in ranking[1:]:
        comparison = paired_difference(
            final[challenger].actual,
            final[challenger].predictions,
            final[best].predictions,
            metric="mae",
            seed=int(config["seed"]),
            n_resamples=int(config["experiments"]["bootstrap_resamples"]),
        )
        comparisons.append((challenger, comparison))
        print(f"  {challenger:<9} {comparison}")

    _write_report(output_path, table, decisive, best, comparisons, config)
    print(f"\nWrote {output_path}")


def _markdown_table(frame: pd.DataFrame) -> str:
    """Small local formatter — not worth a `tabulate` dependency for one table."""

    def cell(value) -> str:
        return f"{value:,.2f}" if isinstance(value, float) else str(value)

    header = "| " + " | ".join(frame.columns) + " |"
    divider = "|" + "|".join("---" for _ in frame.columns) + "|"
    rows = ["| " + " | ".join(cell(v) for v in row) + " |" for row in frame.itertuples(index=False)]
    return "\n".join([header, divider, *rows])


def _write_report(path, table, decisive, best, comparisons, config) -> None:
    threshold = config["experiments"]["separability_threshold"]
    lines = [
        "# Experiment E0 — primary model comparison",
        "",
        "Four candidate models across three rolling-origin folds, on identical median-imputed",
        "data. No hyperparameter tuning and no early stopping: tuning was excluded from the",
        "primary comparison to avoid conflating algorithm capacity with tuning effort, and",
        "stopping on a fold's validation set would have made that fold part of training.",
        "",
        "All metrics are in dollars — the model is fitted on `log(posted_rate)` and predictions",
        "are exponentiated before any metric sees them.",
        "",
        "## Fold-wise results",
        "",
        _markdown_table(table),
        "",
        f"## Decision (fold {decisive})",
        "",
        f"Best by MAE: **{best}**. A difference counts only if it exceeds "
        f"{threshold}x the paired standard error of the difference.",
        "",
        "| challenger | MAE | vs. best | paired SE | ratio | verdict |",
        "|---|---|---|---|---|---|",
    ]
    for challenger, comparison in comparisons:
        verdict = "separable" if comparison.separable else "**not separable**"
        lines.append(
            f"| {challenger} | {comparison.value_a:,.2f} | {comparison.difference:+,.2f} | "
            f"{comparison.standard_error:,.2f} | {comparison.ratio:.1f}x | {verdict} |"
        )
    lines += [
        "",
        "Folds 1 and 2 are stability evidence, not deployment estimates: fold 1's market regime",
        "has a KS statistic of 0.9999 against the November-December prediction window.",
        "",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
