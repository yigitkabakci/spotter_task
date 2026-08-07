"""Experiment E8 — Duan's smearing correction for retransformation bias.

One variable: the back-transform. Control returns `exp(prediction)`; treatment returns
`exp(prediction) x mean(exp(training residual))`. Nothing else changes.

Trigger, from the registry: E0 showed a mean signed error separable from zero, and the E1/E2
diagnostic attributed an in-sample component of -$27.07 to retransformation rather than to the
trend. Unlike R10 that trigger was not invalidated by any later experiment.

Acceptance, combining the registry's E8 line with the standing dual standard:

    primary  |mean signed error| falls by more than 2x its paired SE **and** by >= 5% relative
    guard    MAE must not degrade both by more than 2x its paired SE and by >= 5% relative
    secondary (registered) fold-3 RMSE reduction > 2x paired SE

    python scripts/ablate_smearing.py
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

MODEL_KIND = "catboost"
RELATIVE_GATE = 0.05
SE_GATE = 2.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="smearing_ablation.md")
    arguments = parser.parse_args()

    config = load_config()
    output_path = Path(config["paths"]["reports_dir"]) / arguments.output
    frame, features, folds = prepare(config, load_raw("train_test", config))
    seed = int(config["seed"])
    resamples = int(config["experiments"]["bootstrap_resamples"])

    results = {}
    for smearing in (False, True):
        arm = "S1_smearing" if smearing else "S0_plain_exp"
        for fold in folds:
            started = time.perf_counter()
            result = run_fold(
                frame, features, fold, MODEL_KIND, config, experiment=arm, smearing=smearing
            )
            results[(smearing, fold.number)] = result
            print(
                f"{arm:<13} fold {fold.number}  "
                f"bias ${result.metrics['mean_signed_error']:>+8,.2f} "
                f"({100 * result.metrics['mean_signed_error'] / result.actual.mean():>+5.2f}%)   "
                f"MAE ${result.metrics['mae']:>8,.2f}   "
                f"RMSE ${result.metrics['rmse']:>9,.2f}   "
                f"[{time.perf_counter() - started:.1f}s]"
            )
        print()

    decisive = folds[-1].number
    control = results[(False, decisive)]
    treatment = results[(True, decisive)]

    factor = np.mean(treatment.predictions / control.predictions)
    print(f"Estimated smearing factor on fold {decisive}: {factor:.6f} "
          f"({100 * (factor - 1):+.3f}% lift)\n")

    comparisons = {
        metric: paired_difference(
            control.actual, treatment.predictions, control.predictions,
            metric, seed=seed, n_resamples=resamples,
        )
        for metric in ("mean_signed_error", "mae", "rmse")
    }

    bias_before = abs(control.metrics["mean_signed_error"])
    bias_after = abs(treatment.metrics["mean_signed_error"])
    bias_reduction = (bias_before - bias_after) / bias_before
    bias_comparison = comparisons["mean_signed_error"]
    mae_comparison = comparisons["mae"]
    mae_relative = mae_comparison.difference / mae_comparison.value_b  # positive = degraded

    primary = bias_comparison.ratio > SE_GATE and bias_reduction >= RELATIVE_GATE
    guard_breached = mae_comparison.ratio > SE_GATE and mae_relative >= RELATIVE_GATE
    passes = primary and not guard_breached

    print("=" * 84)
    print(f"DECISION — fold {decisive}")
    print("=" * 84)
    print(f"  |bias|  ${bias_before:,.2f} -> ${bias_after:,.2f}  "
          f"({100 * bias_reduction:+.2f}% reduction)")
    print(f"          paired SE ${bias_comparison.standard_error:,.2f} "
          f"({bias_comparison.ratio:.1f}x)")
    print(f"  MAE     ${mae_comparison.value_b:,.2f} -> ${mae_comparison.value_a:,.2f}  "
          f"({100 * mae_relative:+.2f}%)   paired SE ${mae_comparison.standard_error:,.2f} "
          f"({mae_comparison.ratio:.1f}x)")
    print(f"  RMSE    {comparisons['rmse']}")
    print()
    print(f"  primary: |bias| reduction > {SE_GATE}x SE and >= {100 * RELATIVE_GATE:.0f}% : "
          f"{'PASS' if primary else 'fail'}")
    print(f"  guard  : MAE not materially degraded                  : "
          f"{'PASS' if not guard_breached else 'BREACHED'}")
    print(f"  -> {'ADOPT' if passes else 'NO CHANGE'}")

    _write_report(output_path, results_table(list(results.values())), decisive, factor,
                  comparisons, bias_before, bias_after, bias_reduction, mae_relative,
                  primary, guard_breached, passes)
    print(f"\nWrote {output_path}")


def _write_report(path, table, decisive, factor, comparisons, bias_before, bias_after,
                  bias_reduction, mae_relative, primary, guard_breached, passes) -> None:
    bias = comparisons["mean_signed_error"]
    mae_comparison = comparisons["mae"]
    lines = [
        "# Experiment E8 — smearing correction for retransformation bias",
        "",
        "One variable: the back-transform. Control returns `exp(prediction)`; treatment returns",
        "`exp(prediction) x mean(exp(training residual))`. Nothing else changes.",
        "",
        f"Estimated smearing factor on fold {decisive}: **{factor:.6f}** "
        f"({100 * (factor - 1):+.3f}%).",
        "",
        "The residuals are in-sample, which is the standard formulation of Duan's estimator but",
        "under-states the correction for a boosted model: training residuals are optimistically",
        "small, so the factor lands closer to 1 than the out-of-sample truth. An out-of-fold",
        "residual estimate would be a different experiment and was not run.",
        "",
        "## Fold-wise results",
        "",
        _markdown_table(table),
        "",
        f"## Decision (fold {decisive})",
        "",
        "| quantity | control | treatment | change | paired SE | ratio |",
        "|---|---|---|---|---|---|",
        f"| \\|mean signed error\\| | {bias_before:,.2f} | {bias_after:,.2f} | "
        f"{100 * bias_reduction:+.2f}% reduction | {bias.standard_error:,.2f} | {bias.ratio:.1f}x |",
        f"| MAE | {mae_comparison.value_b:,.2f} | {mae_comparison.value_a:,.2f} | "
        f"{100 * mae_relative:+.2f}% | {mae_comparison.standard_error:,.2f} | "
        f"{mae_comparison.ratio:.1f}x |",
        f"| RMSE | {comparisons['rmse'].value_b:,.2f} | {comparisons['rmse'].value_a:,.2f} | "
        f"{comparisons['rmse'].difference:+,.2f} | {comparisons['rmse'].standard_error:,.2f} | "
        f"{comparisons['rmse'].ratio:.1f}x |",
        "",
        f"- primary — |bias| reduction > {SE_GATE}x SE and >= {100 * RELATIVE_GATE:.0f}% relative: "
        f"**{'pass' if primary else 'fail'}**",
        f"- guard — MAE not materially degraded: **{'pass' if not guard_breached else 'breached'}**",
        "",
        f"**Verdict: {'ADOPT' if passes else 'NO CHANGE'}**",
        "",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def _markdown_table(frame: pd.DataFrame) -> str:
    def cell(value) -> str:
        return f"{value:,.2f}" if isinstance(value, float) else str(value)

    header = "| " + " | ".join(str(c) for c in frame.columns) + " |"
    divider = "|" + "|".join("---" for _ in frame.columns) + "|"
    rows = ["| " + " | ".join(cell(v) for v in row) + " |" for row in frame.itertuples(index=False)]
    return "\n".join([header, divider, *rows])


if __name__ == "__main__":
    main()
