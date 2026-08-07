"""Milestone 6, part 2 — explainability for the selected pipeline.

Descriptive throughout. The question is not "can the model be improved" but "did it learn the
structure the EDA documented" — and, for the December chart, "what makes that curve the shape it
is". Both are report deliverables, neither is an experiment.

Uses CatBoost's built-in SHAP values, so no new dependency. Runs on the **final model**, trained on
all of `train-test.csv`, because that is the model that produces the submission.

    python scripts/explain_model.py
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from catboost import Pool

from freight_rate.config import load_config
from freight_rate.data import load_raw
from freight_rate.features import (
    CATEGORICAL_FEATURES,
    augment_december,
    build_city_coordinates,
    build_features,
    build_market_index_lookup,
    make_preprocessor,
)
from freight_rate.models import fit_predict, make_model

MODEL_KIND = "catboost"

# What the EDA measured, for the comparison in section C3. Percentages on the rate.
EDA_EFFECTS = {
    "Flatbed premium over Dry Van": 8.3,
    "Reefer premium over Dry Van": 13.0,
    "weight, lightest to heaviest decile": 7.6,
    "market_index, lowest to highest decile": 6.4,
    "quarter-end lift (all equipment)": 1.98,
    "origin city spread (min to max)": 6.4,  # -3.63% to +2.81%
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="explainability.md")
    arguments = parser.parse_args()

    config = load_config()
    reports = Path(config["paths"]["reports_dir"])
    figures = reports / "figures"
    figures.mkdir(parents=True, exist_ok=True)

    train = load_raw("train_test", config)
    train["date"] = pd.to_datetime(train["date"], format="%Y-%m-%d")
    validation = load_raw("validation", config)
    validation["date"] = pd.to_datetime(validation["date"], format="%Y-%m-%d")
    december = load_raw("december_chart_inputs", config)
    december["date"] = pd.to_datetime(december["date"], format="%Y-%m-%d")

    features = build_features(train)
    preprocessor = make_preprocessor(MODEL_KIND)
    preprocessor.fit(features)
    matrix = preprocessor.transform(features)

    model = make_model(MODEL_KIND, config)
    fit_predict(
        model, matrix, train[config["target"]].to_numpy(), matrix.iloc[:1],
        smearing=bool(config["models"]["smearing"]),
    )
    print(f"Final model trained on {len(train):,} rows ({matrix.shape[1]} features)\n")

    importance = _importance(model, matrix)
    shap = _shap_values(model, matrix)

    print("--- C1/C2: importance and mean |SHAP| " + "-" * 40)
    print(importance.to_string(float_format=lambda v: f"{v:,.4f}"))
    print()

    comparison = _learned_vs_measured(matrix, shap, train)
    print("--- C3: what the model learned vs what the EDA measured " + "-" * 20)
    print(comparison.to_string(float_format=lambda v: f"{v:,.2f}"))
    print()

    curves = _dependence(matrix, shap)
    december_table, december_full = _december(
        model, preprocessor, train, validation, december, config
    )
    print("--- D1: what shapes the December curve " + "-" * 38)
    print(december_table.to_string(float_format=lambda v: f"{v:,.4f}"))
    print()

    _figures(importance, curves, december_full, figures)
    _write_report(reports / arguments.output, importance, comparison, december_table, len(train))
    print(f"Wrote {reports / arguments.output}")


def _pool(matrix: pd.DataFrame) -> Pool:
    return Pool(matrix, cat_features=CATEGORICAL_FEATURES)


def _importance(model, matrix: pd.DataFrame) -> pd.DataFrame:
    values = model.get_feature_importance(_pool(matrix))
    shap = _shap_values(model, matrix)
    table = pd.DataFrame({
        "importance_%": values,
        "mean_abs_shap": np.abs(shap).mean(axis=0),
    }, index=matrix.columns)
    return table.sort_values("mean_abs_shap", ascending=False)


def _shap_values(model, matrix: pd.DataFrame) -> np.ndarray:
    """SHAP in log space — the model's target — so exp(sum) reconstructs the prediction."""
    raw = model.get_feature_importance(_pool(matrix), type="ShapValues")
    return raw[:, :-1]  # last column is the expected value


def _effect(shap_column: np.ndarray, high: np.ndarray, low: np.ndarray) -> float:
    """A SHAP difference in log space, expressed as a percentage effect on the rate."""
    return 100 * (np.exp(shap_column[high].mean() - shap_column[low].mean()) - 1)


def _learned_vs_measured(matrix: pd.DataFrame, shap: np.ndarray, train: pd.DataFrame) -> pd.DataFrame:
    columns = {name: index for index, name in enumerate(matrix.columns)}
    equipment = matrix["equipment"].to_numpy()
    dry_van = equipment == "Dry Van"

    weight = matrix["weight"].to_numpy()
    weight_deciles = pd.qcut(weight, 10, labels=False, duplicates="drop")
    index_values = matrix["market_index"].to_numpy()
    index_deciles = pd.qcut(index_values, 10, labels=False, duplicates="drop")
    quarter_end = matrix["quarter_end"].to_numpy().astype(bool)

    # The origin effect is not carried by the `pickup` categorical alone. The EDA found the city
    # price level is regional (latitude correlates -0.858 with it), and the model appears to have
    # taken that route: pickup_lat carries roughly eight times the mean |SHAP| of `pickup` itself.
    # Comparing only the categorical column against the EDA's total city effect would understate
    # what the model learned by construction, so all origin-side contributions are summed.
    origin_columns = ["pickup", "pickup_lat", "pickup_lon"]
    origin_shap = shap[:, [columns[name] for name in origin_columns]].sum(axis=1)
    city_means = pd.Series(origin_shap, index=matrix["pickup"].to_numpy()).groupby(level=0).mean()

    learned = {
        "Flatbed premium over Dry Van":
            _effect(shap[:, columns["equipment"]], equipment == "Flatbed", dry_van),
        "Reefer premium over Dry Van":
            _effect(shap[:, columns["equipment"]], equipment == "Reefer", dry_van),
        "weight, lightest to heaviest decile":
            _effect(shap[:, columns["weight"]], weight_deciles == 9, weight_deciles == 0),
        "market_index, lowest to highest decile":
            _effect(shap[:, columns["market_index"]], index_deciles == 9, index_deciles == 0),
        "quarter-end lift (all equipment)":
            _effect(shap[:, columns["quarter_end"]], quarter_end, ~quarter_end),
        "origin city spread (min to max)":
            100 * (np.exp(city_means.max() - city_means.min()) - 1),
    }

    table = pd.DataFrame({
        "eda_measured_%": pd.Series(EDA_EFFECTS),
        "model_learned_%": pd.Series(learned),
    })
    table["difference_pp"] = table["model_learned_%"] - table["eda_measured_%"]
    return table


def _dependence(matrix: pd.DataFrame, shap: np.ndarray) -> dict[str, pd.DataFrame]:
    columns = {name: index for index, name in enumerate(matrix.columns)}
    curves = {}
    for name in ("distance", "weight", "market_index"):
        values = matrix[name].to_numpy()
        buckets = pd.qcut(values, 20, duplicates="drop")
        frame = pd.DataFrame({"value": values, "shap": shap[:, columns[name]], "bucket": buckets})
        curves[name] = frame.groupby("bucket", observed=True).agg(
            value=("value", "median"), shap=("shap", "mean")
        )
    return curves


def _december(model, preprocessor, train, validation, december, config):
    december_full = augment_december(
        december, build_market_index_lookup(validation), build_city_coordinates(train)
    )
    features = build_features(december_full)
    matrix = preprocessor.transform(features)
    shap = _shap_values(model, matrix)

    contributions = pd.DataFrame(shap, columns=matrix.columns)
    # A feature's SHAP can move across the 31 days even when its own value is constant, because
    # SHAP attributes interactions. Only a feature whose *input* varies can genuinely shape the
    # curve; everything else is attribution shifting around a fixed level.
    input_varies = matrix.nunique() > 1
    table = pd.DataFrame({
        "input_varies": input_varies,
        "mean_contribution": contributions.mean(),
        "sd_across_days": contributions.std(),
    })
    table = table.sort_values(["input_varies", "sd_across_days"], ascending=[False, False])

    december_full = december_full.copy()
    december_full["predicted"] = np.exp(model.predict(matrix)) * _smearing_factor(config, model, train, preprocessor)
    december_full["market_index_shap"] = shap[:, list(matrix.columns).index("market_index")]
    return table, december_full


def _smearing_factor(config, model, train, preprocessor) -> float:
    if not config["models"]["smearing"]:
        return 1.0
    matrix = preprocessor.transform(build_features(train))
    residual = np.log(train[config["target"]].to_numpy()) - model.predict(matrix)
    return float(np.mean(np.exp(residual)))


def _figures(importance, curves, december_full, figures: Path) -> None:
    top = importance.head(10).iloc[::-1]
    figure, axis = plt.subplots(figsize=(7, 3.6), dpi=140)
    axis.barh(range(len(top)), top["mean_abs_shap"], color="#3B7A9E")
    axis.set_yticks(range(len(top)))
    axis.set_yticklabels(top.index, fontsize=8)
    axis.set(title="Mean |SHAP| (log-space contribution)", xlabel="mean |SHAP|")
    figure.tight_layout()
    figure.savefig(figures / "feature_importance.png", bbox_inches="tight")
    plt.close(figure)

    figure, axes = plt.subplots(1, 3, figsize=(12, 3.4), dpi=140)
    for axis, (name, curve) in zip(axes, curves.items()):
        axis.plot(curve["value"], 100 * (np.exp(curve["shap"]) - 1), marker="o", ms=3)
        axis.axhline(0, color="0.5", ls="--", lw=1)
        axis.set(title=f"{name}", xlabel=name, ylabel="effect on rate (%)")
    figure.tight_layout()
    figure.savefig(figures / "dependence_curves.png", bbox_inches="tight")
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(9, 3.2), dpi=140)
    axis.plot(december_full["date"], december_full["predicted"], marker="o", ms=3, lw=1.6)
    axis.set(title="December scenario — predicted rate", ylabel="$")
    axis.tick_params(axis="x", rotation=35)
    figure.tight_layout()
    figure.savefig(figures / "december_preview.png", bbox_inches="tight")
    plt.close(figure)


def _write_report(path: Path, importance, comparison, december_table, rows: int) -> None:
    lines = [
        "# Milestone 6 — explainability",
        "",
        "**Label: exploratory / descriptive.** No experiment, no decision, no tuning. The question",
        "is whether the model learned the structure the EDA documented, and what shapes the",
        "December curve.",
        "",
        f"Final model, trained on all {rows:,} rows of `train-test.csv`. SHAP values come from",
        "CatBoost's built-in implementation — no additional dependency — and are in log space, the",
        "model's target, so a contribution of *s* means a multiplicative effect of exp(*s*).",
        "",
        "## C1 / C2 — feature importance",
        "",
        _table(importance.reset_index(names="feature")),
        "",
        "![Feature importance](figures/feature_importance.png)",
        "",
        "## C3 — what the model learned vs. what the EDA measured",
        "",
        "The strongest check available: the EDA measured these effects directly from the data,",
        "before any model existed. If the model reproduces them, it learned the documented",
        "structure rather than something incidental.",
        "",
        _table(comparison.reset_index(names="effect")),
        "",
        "## C4 — dependence curves",
        "",
        "![Dependence curves](figures/dependence_curves.png)",
        "",
        "## D1 — what shapes the December curve",
        "",
        "The scenario fixes route, equipment and weight, so only date-driven features can move.",
        "`input_varies` is the diagnostic that matters: a feature whose own value is constant",
        "across the 31 days cannot shape the curve, however much its SHAP moves — SHAP attributes",
        "interactions, so a constant feature's contribution still shifts as the varying one does.",
        "",
        _table(december_table.reset_index(names="feature")),
        "",
        "![December preview](figures/december_preview.png)",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def _table(frame: pd.DataFrame) -> str:
    def cell(value) -> str:
        if isinstance(value, float):
            return f"{value:,.4f}" if abs(value) < 1 else f"{value:,.2f}"
        return str(value)

    header = "| " + " | ".join(str(c) for c in frame.columns) + " |"
    divider = "|" + "|".join("---" for _ in frame.columns) + "|"
    rows = ["| " + " | ".join(cell(v) for v in row) + " |" for row in frame.itertuples(index=False)]
    return "\n".join([header, divider, *rows])


if __name__ == "__main__":
    main()
