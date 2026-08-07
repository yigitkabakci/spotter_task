"""Experiments E3 and E4 — trend handling (risk R10).

Three arms, each differing from the reference by exactly one component:

    T0 (reference)  no time information at all
    T1 (E3)         a time index the model can split on
    T2 (E4)         the training-window trend removed from the target, modelled as a residual,
                    and added back at prediction time

The decisive metric is **not** MAE. R10's claim is a level bias, and MAE can hide one. The primary
diagnostic is the mean signed error on the fold's validation slice; MAE is the guard that the fix
does not cost accuracy elsewhere.

    python scripts/ablate_trend.py
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from freight_rate.config import load_config
from freight_rate.data import load_raw
from freight_rate.evaluate import paired_difference
from freight_rate.experiments import prepare, results_table, run_fold
from freight_rate.features import build_features

MODEL_KIND = "catboost"

ARMS = {
    "T0_no_trend": {"trend_handling": "none"},
    "T1_time_feature": {"trend_handling": "feature"},
    "T2_detrend": {"trend_handling": "detrend"},
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="trend_ablation.md")
    arguments = parser.parse_args()

    config = load_config()
    output_path = Path(config["paths"]["reports_dir"]) / arguments.output
    frame, features, folds = prepare(config, load_raw("train_test", config))
    # T1 needs the optional time index; the other two arms must not see it.
    features_with_time = build_features(frame, include_time_index=True)
    seed, resamples = int(config["seed"]), int(config["experiments"]["bootstrap_resamples"])

    results = {}
    for arm, overrides in ARMS.items():
        table = features_with_time if overrides["trend_handling"] == "feature" else features
        for fold in folds:
            started = time.perf_counter()
            result = run_fold(frame, table, fold, MODEL_KIND, config, experiment=arm, **overrides)
            results[(arm, fold.number)] = result
            print(
                f"{arm:<16} fold {fold.number}  "
                f"bias ${result.metrics['mean_signed_error']:>+8,.2f} "
                f"({100 * result.metrics['mean_signed_error'] / result.actual.mean():>+5.2f}%)   "
                f"MAE ${result.metrics['mae']:>8,.2f} ± {result.standard_errors['mae']:.2f}   "
                f"RMSE ${result.metrics['rmse']:>9,.2f}   "
                f"[{time.perf_counter() - started:.1f}s]"
            )
        print()

    decisive = folds[-1].number
    reference = results[("T0_no_trend", decisive)]

    print("=" * 78)
    print(f"DECISION — fold {decisive}, each arm against T0")
    print("=" * 78)
    comparisons = []
    for arm in ("T1_time_feature", "T2_detrend"):
        for metric in ("mean_signed_error", "mae"):
            comparison = paired_difference(
                reference.actual, results[(arm, decisive)].predictions, reference.predictions,
                metric, seed=seed, n_resamples=resamples,
            )
            comparisons.append((arm, comparison))
            print(f"  {arm:<16} {comparison}")
        bias_before = abs(reference.metrics["mean_signed_error"])
        bias_after = abs(results[(arm, decisive)].metrics["mean_signed_error"])
        print(f"  {'':16} |bias| {bias_before:,.2f} -> {bias_after:,.2f} "
              f"({'reduced' if bias_after < bias_before else 'NOT reduced'})\n")

    _report_bias_by_month(frame, folds[-1], results, decisive)
    _write_report(output_path, results_table(list(results.values())), decisive, comparisons, results)
    print(f"Wrote {output_path}")


def _report_bias_by_month(frame, fold, results, decisive) -> None:
    """A trend leaves a signature within the fold: bias should worsen month by month."""
    months = frame.iloc[fold.validation_index]["date"].dt.to_period("M").astype(str).to_numpy()
    rows = []
    for arm in ARMS:
        result = results[(arm, decisive)]
        signed = result.predictions - result.actual
        for month in sorted(set(months)):
            mask = months == month
            rows.append({"arm": arm, "month": month, "bias": signed[mask].mean(),
                         "bias_%": 100 * signed[mask].mean() / result.actual[mask].mean()})

    print("=" * 78)
    print(f"BIAS BY MONTH WITHIN FOLD {decisive} — a drift should worsen across the window")
    print("=" * 78)
    pivot = pd.DataFrame(rows).pivot(index="arm", columns="month", values="bias")
    print(pivot.round(2).to_string())
    print()


def _write_report(path, table, decisive, comparisons, results) -> None:
    lines = [
        "# Experiments E3 / E4 — trend handling (risk R10)",
        "",
        f"Model: **{MODEL_KIND}** (the E0 winner). Conclusions are model-specific.",
        "",
        "| arm | trend handling |",
        "|---|---|",
        "| T0 (reference) | none — no time information |",
        "| T1 (E3) | time index supplied as a feature |",
        "| T2 (E4) | training-window trend removed, residual modelled, trend added back |",
        "",
        "The decisive metric is the **mean signed error**, not MAE: R10 predicts a level bias, and",
        "MAE can hide one. MAE is reported as the guard that a bias fix costs nothing elsewhere.",
        "",
        "## Fold-wise results",
        "",
        _markdown_table(table),
        "",
        f"## Decision (fold {decisive}, against T0)",
        "",
        "| arm | metric | arm | T0 | difference | paired SE | ratio | verdict |",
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
