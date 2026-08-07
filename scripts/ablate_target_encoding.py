"""Experiments E7a and E7b — out-of-fold target encoding for pickup / delivery.

One variable: how the two high-cardinality city columns are encoded. `equipment` stays one-hot in
both arms — three levels, no sparsity problem — and nothing else changes.

E7a runs on Random Forest, where the trigger fired. E7b runs on Linear Regression, whose expected
result is *no effect*: the proposed failure mechanism is feature subsampling, and Linear Regression
does not subsample. It is run so that "which models should adopt this" is answered by measurement
rather than by extension.

Acceptance, fixed before the run in reports/experiment_registry.md — all three required:

    1. fold-3 paired MAE improvement > 2x the paired standard error
    2. >= 5% relative MAE improvement
    3. attribution — the improvement in the rarest city-exposure quartile exceeds the improvement
       in the most common quartile

Anything less is recorded as No Change.

    python scripts/ablate_target_encoding.py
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

MODEL_KINDS = ["forest", "linear"]
RELATIVE_GATE = 0.05
SE_GATE = 2.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="target_encoding_ablation.md")
    arguments = parser.parse_args()

    config = load_config()
    output_path = Path(config["paths"]["reports_dir"]) / arguments.output
    frame, features, folds = prepare(config, load_raw("train_test", config))
    seed = int(config["seed"])
    resamples = int(config["experiments"]["bootstrap_resamples"])

    results = {}
    for model_kind in MODEL_KINDS:
        for encoding in ("one_hot", "target"):
            arm = f"{model_kind}_{encoding}"
            for fold in folds:
                started = time.perf_counter()
                result = run_fold(
                    frame, features, fold, model_kind, config,
                    experiment=arm, city_encoding=encoding,
                )
                results[(model_kind, encoding, fold.number)] = result
                print(
                    f"{arm:<16} fold {fold.number}  "
                    f"MAE ${result.metrics['mae']:>8,.2f} ± {result.standard_errors['mae']:.2f}   "
                    f"RMSE ${result.metrics['rmse']:>9,.2f}   "
                    f"medAPE {result.metrics['median_ape']:>5.2f}%   "
                    f"[{time.perf_counter() - started:.1f}s]"
                )
            print()

    decisive = folds[-1].number
    exposure = _exposure_quartiles(frame, folds[-1])
    verdicts = []

    print("=" * 88)
    print(f"DECISION — fold {decisive}, target encoding against one-hot")
    print("=" * 88)
    for model_kind in MODEL_KINDS:
        control = results[(model_kind, "one_hot", decisive)]
        treatment = results[(model_kind, "target", decisive)]
        comparison = paired_difference(
            control.actual, treatment.predictions, control.predictions,
            "mae", seed=seed, n_resamples=resamples,
        )
        relative = -comparison.difference / comparison.value_b

        attribution = _attribution(control, treatment, exposure)
        rarest = attribution.loc["rarest 25%", "improvement_%"]
        commonest = attribution.loc["most common 25%", "improvement_%"]

        gate_a = comparison.ratio > SE_GATE and comparison.difference < 0
        gate_b = relative >= RELATIVE_GATE
        gate_c = rarest > commonest
        passes = gate_a and gate_b and gate_c
        verdicts.append((model_kind, comparison, relative, gate_a, gate_b, gate_c, passes,
                         attribution))

        print(f"  {model_kind}")
        print(f"    one-hot MAE ${comparison.value_b:>8,.2f}   "
              f"target MAE ${comparison.value_a:>8,.2f}")
        print(f"    change      ${comparison.difference:>+8,.2f}  ({100 * relative:+.2f}% relative)"
              f"   paired SE ${comparison.standard_error:,.2f} ({comparison.ratio:.1f}x)")
        print(f"    gate (a) improvement > {SE_GATE}x SE        : {'PASS' if gate_a else 'fail'}")
        print(f"    gate (b) >= {100 * RELATIVE_GATE:.0f}% relative          : "
              f"{'PASS' if gate_b else 'fail'}")
        print(f"    gate (c) rarest > commonest quartile : {'PASS' if gate_c else 'fail'}  "
              f"({rarest:+.2f}% vs {commonest:+.2f}%)")
        print(f"    -> {'ADOPT' if passes else 'NO CHANGE'}")
        print(attribution.to_string(float_format=lambda v: f"{v:,.2f}"))
        print()

    _write_report(output_path, results_table(list(results.values())), decisive, verdicts)
    print(f"Wrote {output_path}")


def _exposure_quartiles(frame: pd.DataFrame, fold) -> pd.Series:
    """City exposure in the fold's training rows — the axis the attribution check runs on."""
    train = frame.iloc[fold.train_index]
    counts = pd.concat([train["pickup"], train["delivery"]]).value_counts()
    validation = frame.iloc[fold.validation_index]
    exposure = (validation["pickup"].map(counts).fillna(0)
                + validation["delivery"].map(counts).fillna(0))
    return pd.qcut(exposure, 4, labels=["rarest 25%", "q2", "q3", "most common 25%"])


def _attribution(control, treatment, exposure: pd.Series) -> pd.DataFrame:
    buckets = exposure.to_numpy()
    rows = []
    for bucket in ["rarest 25%", "q2", "q3", "most common 25%"]:
        mask = buckets == bucket
        one_hot = mae(control.actual[mask], control.predictions[mask])
        target = mae(treatment.actual[mask], treatment.predictions[mask])
        rows.append({
            "bucket": bucket,
            "rows": int(mask.sum()),
            "one_hot_mae": one_hot,
            "target_mae": target,
            "improvement_%": 100 * (one_hot - target) / one_hot,
        })
    return pd.DataFrame(rows).set_index("bucket")


def _write_report(path, table, decisive, verdicts) -> None:
    lines = [
        "# Experiments E7a / E7b — out-of-fold target encoding",
        "",
        "One variable: the encoding of `pickup` and `delivery` (one-hot vs. out-of-fold target",
        "encoding). `equipment` stays one-hot in both arms and nothing else changes.",
        "",
        "The encoder was verified against leakage before this ran — `tests/test_encoding_leakage.py`,",
        "10 tests, the load-bearing one showing that corrupting a row's target by 50x leaves that",
        "row's own encoding unchanged while other rows' encodings move.",
        "",
        "Acceptance was fixed in advance and required **all three** gates: improvement greater than",
        f"{SE_GATE}x the paired standard error, at least {100 * RELATIVE_GATE:.0f}% relative, and an",
        "attribution check that the gain concentrates on low-frequency cities.",
        "",
        "## Fold-wise results",
        "",
        _markdown_table(table),
        "",
        f"## Decision (fold {decisive})",
        "",
        "| model | one-hot MAE | target MAE | change | relative | paired SE | ratio | (a) | (b) | (c) | verdict |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for model_kind, comparison, relative, a, b, c, passes, _ in verdicts:
        lines.append(
            f"| {model_kind} | {comparison.value_b:,.2f} | {comparison.value_a:,.2f} | "
            f"{comparison.difference:+,.2f} | {100 * relative:+.2f}% | "
            f"{comparison.standard_error:,.2f} | {comparison.ratio:.1f}x | "
            f"{'pass' if a else 'fail'} | {'pass' if b else 'fail'} | {'pass' if c else 'fail'} | "
            f"**{'ADOPT' if passes else 'NO CHANGE'}** |"
        )
    for model_kind, *_rest, attribution in verdicts:
        lines += [
            "",
            f"### Attribution — {model_kind}, by city exposure in the training fold",
            "",
            _markdown_table(attribution.reset_index()),
        ]
    lines.append("")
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
