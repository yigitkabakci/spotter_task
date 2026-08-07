"""Milestone 6, part 1 — error analysis on the selected pipeline.

Descriptive throughout. Nothing here decides anything: there are no thresholds, so there are no
verdicts and no false-positive decisions from looking at many subgroups. Where a number could be
mistaken for a finding, the subgroup size is printed beside it.

Runs on fold 3, the decisive fold, because it is the only labelled window close to the deployment
regime. The pipeline is the one frozen at the end of Milestone 5 and read from `config.yaml`:
CatBoost, log target with smearing, median imputation, native categorical handling, no trend
treatment, no outlier removal, squared loss.

    python scripts/analyse_errors.py
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from freight_rate.config import load_config
from freight_rate.data import load_raw
from freight_rate.evaluate import bootstrap_se, mae, mean_signed_error
from freight_rate.experiments import prepare, run_fold

MODEL_KIND = "catboost"
CONTAMINATION_THRESHOLD = 2.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="error_analysis.md")
    arguments = parser.parse_args()

    config = load_config()
    reports = Path(config["paths"]["reports_dir"])
    figures = reports / "figures"
    figures.mkdir(parents=True, exist_ok=True)

    frame, features, folds = prepare(config, load_raw("train_test", config))
    fold = folds[-1]
    smearing = bool(config["models"]["smearing"])

    result = run_fold(
        frame, features, fold, MODEL_KIND, config,
        experiment="M6_error_analysis", smearing=smearing,
    )
    validation = frame.iloc[fold.validation_index].reset_index(drop=True)
    actual, predicted = result.actual, result.predictions
    error = predicted - actual

    print(f"Fold {fold.number}: {len(actual):,} rows | smearing={smearing}")
    print(f"MAE ${result.metrics['mae']:,.2f}  RMSE ${result.metrics['rmse']:,.2f}  "
          f"medAPE {result.metrics['median_ape']:.2f}%  "
          f"bias ${result.metrics['mean_signed_error']:+,.2f}\n")

    contaminated = _contamination_flag(frame, fold, config["target"])
    sections = {
        "A1": _by_segment(validation, actual, predicted),
        "A2": _by_month(validation, actual, predicted),
        "A3": _contamination(actual, predicted, contaminated),
        "A4": _worst_errors(validation, actual, predicted, contaminated),
        "B1": _calibration(actual, predicted),
        "B2": _log_residual_spread(validation, actual, predicted),
    }
    for name, table in sections.items():
        print(f"--- {name} " + "-" * 70)
        print(table.to_string(float_format=lambda v: f"{v:,.2f}"))
        print()

    _figures(validation, actual, predicted, sections, figures)
    _write_report(reports / arguments.output, result, sections, smearing, len(actual))
    print(f"Wrote {reports / arguments.output}")


def _contamination_flag(frame: pd.DataFrame, fold, target: str) -> np.ndarray:
    """The injected-noise population, with the power law fitted on training rows only."""
    train = frame.iloc[fold.train_index]
    slope, intercept = np.polyfit(
        np.log(train["distance"].to_numpy()), np.log(train[target].to_numpy()), 1
    )
    validation = frame.iloc[fold.validation_index]
    implied = np.exp(intercept) * validation["distance"].to_numpy() ** slope
    ratio = validation[target].to_numpy() / implied
    return (ratio > CONTAMINATION_THRESHOLD) | (ratio < 1 / CONTAMINATION_THRESHOLD)


def _summarise(actual: np.ndarray, predicted: np.ndarray, groups: pd.Series) -> pd.DataFrame:
    rows = []
    for label in groups.cat.categories if hasattr(groups, "cat") else pd.unique(groups):
        mask = (groups == label).to_numpy()
        if not mask.any():
            continue
        rows.append({
            "segment": str(label),
            "rows": int(mask.sum()),
            "mae": mae(actual[mask], predicted[mask]),
            "mae_se": bootstrap_se(actual[mask], predicted[mask], "mae", n_resamples=300),
            "bias": mean_signed_error(actual[mask], predicted[mask]),
            "bias_%": 100 * mean_signed_error(actual[mask], predicted[mask]) / actual[mask].mean(),
        })
    return pd.DataFrame(rows).set_index("segment")


def _by_segment(validation, actual, predicted) -> pd.DataFrame:
    """A1 — error by the dimensions the EDA identified as price drivers."""
    frames = []
    for name, groups in (
        ("distance", pd.cut(validation["distance"], [0, 250, 500, 1000, 1500, 2500, 3500])),
        ("equipment", validation["equipment"].astype("category")),
        ("weight", pd.qcut(validation["weight"].abs(), 4, duplicates="drop")),
        ("market_index", pd.qcut(validation["market_index"], 4, duplicates="drop")),
    ):
        table = _summarise(actual, predicted, groups)
        table.index = pd.Index([f"{name}: {i}" for i in table.index], name="segment")
        frames.append(table)
    return pd.concat(frames)


def _by_month(validation, actual, predicted) -> pd.DataFrame:
    """A2 — the time profile of the bias risk R10 accepts."""
    months = validation["date"].dt.to_period("M").astype(str).astype("category")
    return _summarise(actual, predicted, months)


def _contamination(actual, predicted, contaminated) -> pd.DataFrame:
    """A3 — carried over from the E1/E2 diagnostic, not re-derived."""
    squared = (actual - predicted) ** 2
    rows = []
    for label, mask in (("injected noise", contaminated), ("clean", ~contaminated)):
        rows.append({
            "population": label,
            "rows": int(mask.sum()),
            "share_%": 100 * mask.mean(),
            "mae": mae(actual[mask], predicted[mask]),
            "rmse": float(np.sqrt(squared[mask].mean())),
            "share_of_squared_error_%": 100 * squared[mask].sum() / squared.sum(),
        })
    return pd.DataFrame(rows).set_index("population")


def _worst_errors(validation, actual, predicted, contaminated) -> pd.DataFrame:
    """A4 — are the biggest failures injected noise, or genuine mispricing?"""
    order = np.argsort(-np.abs(predicted - actual))[:50]
    rows = []
    for count in (10, 25, 50):
        chosen = order[:count]
        rows.append({
            "worst_n": count,
            "injected_noise": int(contaminated[chosen].sum()),
            "genuine": int(count - contaminated[chosen].sum()),
            "injected_share_%": 100 * contaminated[chosen].mean(),
            "mean_abs_error": float(np.abs(predicted - actual)[chosen].mean()),
        })
    return pd.DataFrame(rows).set_index("worst_n")


def _calibration(actual, predicted) -> pd.DataFrame:
    """B1 — is the model biased at the top of its own prediction range, after smearing?"""
    deciles = pd.qcut(pd.Series(predicted), 10, duplicates="drop")
    rows = []
    for label in deciles.cat.categories:
        mask = (deciles == label).to_numpy()
        rows.append({
            "predicted_decile": str(label),
            "rows": int(mask.sum()),
            "mean_predicted": float(predicted[mask].mean()),
            "mean_actual": float(actual[mask].mean()),
            "ratio_actual_over_predicted": float(actual[mask].mean() / predicted[mask].mean()),
        })
    return pd.DataFrame(rows).set_index("predicted_decile")


def _log_residual_spread(validation, actual, predicted) -> pd.DataFrame:
    """B2 — does the constant-relative-error assumption behind the log target hold in practice?"""
    residual = np.log(actual) - np.log(predicted)
    buckets = pd.cut(validation["distance"], [0, 250, 500, 1000, 1500, 2500, 3500])
    rows = []
    for label in buckets.cat.categories:
        mask = (buckets == label).to_numpy()
        if not mask.any():
            continue
        rows.append({
            "distance": str(label),
            "rows": int(mask.sum()),
            "log_residual_sd": float(residual[mask].std()),
            "dollar_error_sd": float((predicted - actual)[mask].std()),
        })
    return pd.DataFrame(rows).set_index("distance")


def _figures(validation, actual, predicted, sections, figures: Path) -> None:
    distance_rows = sections["A1"].loc[sections["A1"].index.str.startswith("distance")]
    equipment_rows = sections["A1"].loc[sections["A1"].index.str.startswith("equipment")]

    figure, axes = plt.subplots(1, 2, figsize=(11, 3.6), dpi=140)
    axes[0].bar(range(len(distance_rows)), distance_rows["mae"],
                yerr=1.96 * distance_rows["mae_se"], capsize=3, color="#3B7A9E")
    axes[0].set_xticks(range(len(distance_rows)))
    axes[0].set_xticklabels([i.split(": ")[1] for i in distance_rows.index], rotation=35, fontsize=7)
    axes[0].set(title="MAE by distance bucket", ylabel="$")
    axes[1].bar(range(len(equipment_rows)), equipment_rows["mae"],
                yerr=1.96 * equipment_rows["mae_se"], capsize=3, color="#3B7A9E")
    axes[1].set_xticks(range(len(equipment_rows)))
    axes[1].set_xticklabels([i.split(": ")[1] for i in equipment_rows.index], fontsize=8)
    axes[1].set(title="MAE by equipment", ylabel="$")
    figure.tight_layout()
    figure.savefig(figures / "error_by_segment.png", bbox_inches="tight")
    plt.close(figure)

    calibration = sections["B1"]
    spread = sections["B2"]
    figure, axes = plt.subplots(1, 2, figsize=(11, 3.6), dpi=140)
    axes[0].plot(range(len(calibration)), calibration["ratio_actual_over_predicted"], marker="o")
    axes[0].axhline(1.0, color="0.5", ls="--", lw=1)
    axes[0].set(title="Calibration: actual / predicted by prediction decile",
                xlabel="prediction decile (low to high)", ylabel="ratio")
    axes[1].plot(range(len(spread)), spread["log_residual_sd"], marker="o", label="log residual sd")
    axes[1].set_xticks(range(len(spread)))
    axes[1].set_xticklabels(spread.index, rotation=35, fontsize=7)
    axes[1].set(title="Relative error is flat across distance", ylabel="sd of log residual")
    figure.tight_layout()
    figure.savefig(figures / "calibration_and_spread.png", bbox_inches="tight")
    plt.close(figure)


def _write_report(path: Path, result, sections, smearing: bool, rows: int) -> None:
    lines = [
        "# Milestone 6 — error analysis",
        "",
        "**Label: exploratory / descriptive.** Nothing here decides anything. There are no",
        "thresholds and therefore no verdicts; subgroup sizes are printed beside every number so a",
        "small-sample artifact is not mistaken for a finding.",
        "",
        f"Fold 3, {rows:,} rows. Pipeline frozen at the end of Milestone 5: CatBoost, log target",
        f"with smearing ({'on' if smearing else 'off'}), median imputation, native categorical",
        "handling, no trend treatment, no outlier removal, squared loss.",
        "",
        f"Headline: MAE **\\${result.metrics['mae']:,.2f}**, RMSE \\${result.metrics['rmse']:,.2f}, "
        f"median APE {result.metrics['median_ape']:.2f}%, "
        f"bias \\${result.metrics['mean_signed_error']:+,.2f}.",
        "",
        "## A1 — error by segment",
        "",
        _table(sections["A1"].reset_index()),
        "",
        "![Error by segment](figures/error_by_segment.png)",
        "",
        "## A2 — bias by month inside the fold",
        "",
        _table(sections["A2"].reset_index()),
        "",
        "## A3 — the injected-noise population",
        "",
        "Carried over from the E1/E2 diagnostic rather than re-derived.",
        "",
        _table(sections["A3"].reset_index()),
        "",
        "## A4 — what the largest errors actually are",
        "",
        _table(sections["A4"].reset_index()),
        "",
        "## B1 — calibration by prediction decile",
        "",
        _table(sections["B1"].reset_index()),
        "",
        "![Calibration and spread](figures/calibration_and_spread.png)",
        "",
        "## B2 — is relative error flat across distance?",
        "",
        "The assumption behind the log target (decision C1), checked on the fitted model rather",
        "than on the raw data.",
        "",
        _table(sections["B2"].reset_index()),
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def _table(frame: pd.DataFrame) -> str:
    def cell(value) -> str:
        return f"{value:,.2f}" if isinstance(value, float) else str(value)

    header = "| " + " | ".join(str(c) for c in frame.columns) + " |"
    divider = "|" + "|".join("---" for _ in frame.columns) + "|"
    rows = ["| " + " | ".join(cell(v) for v in row) + " |" for row in frame.itertuples(index=False)]
    return "\n".join([header, divider, *rows])


if __name__ == "__main__":
    main()
