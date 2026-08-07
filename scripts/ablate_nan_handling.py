"""Experiments E5 and E6 — native NaN handling for LightGBM and CatBoost.

One variable: median imputation on or off. The missing-indicator columns stay in both arms, so
the only thing that changes is whether the numeric columns arrive imputed or with NaN intact.

Linear Regression and Random Forest do not participate — neither can consume NaN, which is a
capability constraint rather than a choice, so they remain on the imputed pipeline permanently.

Acceptance was fixed before the run (see reports/experiment_registry.md): a fold-3 paired MAE
improvement greater than 2x the paired standard error **and** at least 5% relative. The registry
also records the expected outcome — No Change — with the arithmetic behind it: roughly 3% of
fold-3 validation rows carry a missing value, so clearing the 5% bar would need about $247 of
improvement per affected row against a $147 average error.

    python scripts/ablate_nan_handling.py
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from freight_rate.config import load_config
from freight_rate.data import load_raw
from freight_rate.evaluate import mae, paired_difference
from freight_rate.experiments import prepare, results_table, run_fold

MODEL_KINDS = ["lightgbm", "catboost"]
RELATIVE_GATE = 0.05
SE_GATE = 2.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="nan_handling_ablation.md")
    arguments = parser.parse_args()

    config = load_config()
    output_path = Path(config["paths"]["reports_dir"]) / arguments.output
    frame, features, folds = prepare(config, load_raw("train_test", config))
    seed = int(config["seed"])
    resamples = int(config["experiments"]["bootstrap_resamples"])

    results = {}
    for model_kind in MODEL_KINDS:
        for impute in (True, False):
            arm = f"{model_kind}_{'imputed' if impute else 'native_nan'}"
            for fold in folds:
                started = time.perf_counter()
                result = run_fold(
                    frame, features, fold, model_kind, config, experiment=arm, impute=impute
                )
                results[(model_kind, impute, fold.number)] = result
                print(
                    f"{arm:<22} fold {fold.number}  "
                    f"MAE ${result.metrics['mae']:>8,.2f} ± {result.standard_errors['mae']:.2f}   "
                    f"RMSE ${result.metrics['rmse']:>9,.2f}   "
                    f"medAPE {result.metrics['median_ape']:>5.2f}%   "
                    f"[{time.perf_counter() - started:.1f}s]"
                )
            print()

    decisive = folds[-1].number
    verdicts = []

    print("=" * 88)
    print(f"DECISION — fold {decisive}, native NaN against median imputation")
    print("=" * 88)
    for model_kind in MODEL_KINDS:
        control = results[(model_kind, True, decisive)]
        treatment = results[(model_kind, False, decisive)]
        comparison = paired_difference(
            control.actual, treatment.predictions, control.predictions,
            "mae", seed=seed, n_resamples=resamples,
        )
        relative = -comparison.difference / comparison.value_b  # positive = treatment better
        passes = comparison.ratio > SE_GATE and relative >= RELATIVE_GATE
        verdicts.append((model_kind, comparison, relative, passes))

        print(f"  {model_kind}")
        print(f"    imputed  MAE ${comparison.value_b:>8,.2f}")
        print(f"    native   MAE ${comparison.value_a:>8,.2f}")
        print(f"    change       ${comparison.difference:>+8,.2f}  "
              f"({100 * relative:+.2f}% relative)")
        print(f"    paired SE    ${comparison.standard_error:>8,.2f}  "
              f"({comparison.ratio:.1f}x)")
        print(f"    gate (a) > {SE_GATE}x SE       : "
              f"{'PASS' if comparison.ratio > SE_GATE else 'fail'}")
        print(f"    gate (b) >= {100 * RELATIVE_GATE:.0f}% relative : "
              f"{'PASS' if relative >= RELATIVE_GATE else 'fail'}")
        print(f"    -> {'ADOPT' if passes else 'NO CHANGE'}\n")

    _report_affected_rows(frame, features, folds[-1], results, decisive)
    _write_report(output_path, results_table(list(results.values())), decisive, verdicts,
                  _affected_rows_table(frame, features, folds[-1], results, decisive))
    print(f"Wrote {output_path}")


def _affected_mask(frame: pd.DataFrame, fold) -> np.ndarray:
    subset = frame.iloc[fold.validation_index]
    return (subset["weight"].isna() | subset["market_index"].isna()).to_numpy()


def _affected_rows_table(frame, features, fold, results, decisive) -> pd.DataFrame:
    """Secondary, non-decisive: the effect can only live on rows that had a missing value."""
    affected = _affected_mask(frame, fold)
    rows = []
    for model_kind in MODEL_KINDS:
        control = results[(model_kind, True, decisive)]
        treatment = results[(model_kind, False, decisive)]
        rows.append({
            "model": model_kind,
            "affected_rows": int(affected.sum()),
            "share_%": 100 * affected.mean(),
            "imputed_mae": mae(control.actual[affected], control.predictions[affected]),
            "native_mae": mae(treatment.actual[affected], treatment.predictions[affected]),
            "unaffected_imputed_mae": mae(
                control.actual[~affected], control.predictions[~affected]),
            "unaffected_native_mae": mae(
                treatment.actual[~affected], treatment.predictions[~affected]),
        })
    table = pd.DataFrame(rows)
    table["affected_change_%"] = 100 * (table["native_mae"] / table["imputed_mae"] - 1)
    return table


def _report_affected_rows(frame, features, fold, results, decisive) -> None:
    print("=" * 88)
    print("SECONDARY (non-decisive) — rows that actually had a missing value")
    print("=" * 88)
    print(_affected_rows_table(frame, features, fold, results, decisive)
          .to_string(index=False, float_format=lambda v: f"{v:,.2f}"))
    print("\n  The decision rule is the global one above; this shows where any effect lives.\n")


def _write_report(path, table, decisive, verdicts, affected) -> None:
    lines = [
        "# Experiments E5 / E6 — native NaN handling",
        "",
        "One variable: median imputation on or off. Missing-indicator columns are kept in both",
        "arms. Linear Regression and Random Forest do not participate — neither can consume NaN,",
        "so they stay on the imputed pipeline permanently.",
        "",
        "Acceptance criteria were fixed before the run in `reports/experiment_registry.md`:",
        f"a fold-{decisive} paired MAE improvement greater than {SE_GATE}x the paired standard",
        f"error **and** at least {100 * RELATIVE_GATE:.0f}% relative. The registry also records the",
        "expected outcome — No Change — together with the arithmetic behind it.",
        "",
        "## Fold-wise results",
        "",
        _markdown_table(table),
        "",
        f"## Decision (fold {decisive})",
        "",
        "| model | imputed MAE | native MAE | change | relative | paired SE | ratio | gate (a) | gate (b) | verdict |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for model_kind, comparison, relative, passes in verdicts:
        lines.append(
            f"| {model_kind} | {comparison.value_b:,.2f} | {comparison.value_a:,.2f} | "
            f"{comparison.difference:+,.2f} | {100 * relative:+.2f}% | "
            f"{comparison.standard_error:,.2f} | {comparison.ratio:.1f}x | "
            f"{'pass' if comparison.ratio > SE_GATE else 'fail'} | "
            f"{'pass' if relative >= RELATIVE_GATE else 'fail'} | "
            f"**{'ADOPT' if passes else 'NO CHANGE'}** |"
        )
    lines += [
        "",
        "## Secondary diagnostic — rows that had a missing value",
        "",
        "Non-decisive. The global rule above governs; this shows where any effect could live.",
        "",
        _markdown_table(affected),
        "",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def _markdown_table(frame: pd.DataFrame) -> str:
    def cell(value) -> str:
        return f"{value:,.2f}" if isinstance(value, float) else str(value)

    header = "| " + " | ".join(frame.columns) + " |"
    divider = "|" + "|".join("---" for _ in frame.columns) + "|"
    rows = ["| " + " | ".join(cell(v) for v in row) + " |" for row in frame.itertuples(index=False)]
    return "\n".join([header, divider, *rows])


if __name__ == "__main__":
    main()
