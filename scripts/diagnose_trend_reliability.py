"""Is the trend safe to extrapolate two months past the training window?

The residual drift is defined on `log(rate_ratio)` after removing equipment, weight and
`market_index` — so it needs the target, and `validation.csv` has none. Whether the drift
continues into November-December therefore **cannot be measured**. What can be measured is how
reliable the assumption has been historically, whether the drift is compositional (which would
make it visible without labels), and how many dollars the choice actually moves.

    python scripts/diagnose_trend_reliability.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from freight_rate.config import load_config
from freight_rate.data import load_raw
from freight_rate.experiments import prepare
from freight_rate.features import (
    augment_december,
    build_city_coordinates,
    build_features,
    build_market_index_lookup,
    make_preprocessor,
)
from freight_rate.models import align_categoricals, fit_predict, make_model

MODEL_KIND = "catboost"


def structural_residual(frame: pd.DataFrame, target: str) -> pd.Series:
    """log(rate_ratio) with equipment, weight and market_index removed — the EDA §9 residual."""
    usable = frame.dropna(subset=["market_index", "weight"]).copy()
    slope, intercept = np.polyfit(
        np.log(usable["distance"]), np.log(usable[target]), 1
    )
    implied = np.exp(intercept) * usable["distance"] ** slope
    response = np.log(usable[target] / implied).to_numpy()

    blocks = pd.concat([
        pd.get_dummies(usable["equipment"], drop_first=True).astype(float),
        np.log(usable[["weight"]].abs()),
        np.log(usable[["market_index"]]),
    ], axis=1)
    matrix = np.column_stack([np.ones(len(blocks)), blocks.to_numpy()])
    coefficients, *_ = np.linalg.lstsq(matrix, response, rcond=None)
    return pd.Series(response - matrix @ coefficients, index=usable.index)


def backtest_extrapolation(frame: pd.DataFrame, residual: pd.Series) -> pd.DataFrame:
    """At each origin, fit the trend on everything before it and predict the next two months.

    The comparison that matters is against the naive alternative a tree model implements by
    default: assume the level stays where it was. If extrapolating does not beat "stay flat",
    there is no case for T1 or T2.
    """
    dates = frame.loc[residual.index, "date"]
    days = (dates - dates.min()).dt.days.to_numpy(dtype=float)
    months = dates.dt.to_period("M")

    rows = []
    for origin_month in range(4, 10):  # April .. September origins
        origin = pd.Timestamp(2025, origin_month, 1)
        horizon_end = origin + pd.DateOffset(months=2)

        is_train = dates < origin
        is_ahead = (dates >= origin) & (dates < horizon_end)
        if is_train.sum() < 5000 or is_ahead.sum() < 1000:
            continue

        slope, intercept = np.polyfit(days[is_train], residual[is_train], 1)
        predicted_trend = np.polyval([slope, intercept], days[is_ahead]).mean()
        predicted_flat = residual[is_train][days[is_train] >= days[is_train].max() - 60].mean()
        actual = residual[is_ahead].mean()

        rows.append({
            "origin": origin.strftime("%Y-%m"),
            "horizon": f"{origin.strftime('%b')}-{(horizon_end - pd.Timedelta(days=1)).strftime('%b')}",
            "train_months": int(months[is_train].nunique()),
            "slope_%_per_30d": 100 * slope * 30,
            "actual_%": 100 * actual,
            "trend_pred_%": 100 * predicted_trend,
            "flat_pred_%": 100 * predicted_flat,
            "trend_err_pp": 100 * abs(predicted_trend - actual),
            "flat_err_pp": 100 * abs(predicted_flat - actual),
        })

    table = pd.DataFrame(rows)
    table["trend_wins"] = table["trend_err_pp"] < table["flat_err_pp"]
    return table


def compositional_check(train: pd.DataFrame, validation: pd.DataFrame, config) -> None:
    """If the drift were a change in the mix of loads, it would be visible without labels."""
    features_train = build_features(train)
    features_validation = build_features(validation)

    preprocessor = make_preprocessor(MODEL_KIND)
    preprocessor.fit(features_train)
    train_matrix = preprocessor.transform(features_train)
    validation_matrix = preprocessor.transform(features_validation)
    train_matrix, validation_matrix = align_categoricals(
        MODEL_KIND, train_matrix, validation_matrix
    )

    model = make_model(MODEL_KIND, config)
    target = train[config["target"]].to_numpy()
    predicted_validation = fit_predict(model, train_matrix, target, validation_matrix)
    predicted_train = np.exp(model.predict(train_matrix))

    late_train = train["date"] >= "2025-09-01"
    print("What the features alone imply about the price level (no labels needed):")
    print(f"  mean predicted rate, Sep-Oct (in-sample)  : ${predicted_train[late_train].mean():,.2f}")
    print(f"  mean predicted rate, Nov-Dec              : ${predicted_validation.mean():,.2f}")
    print(f"  implied level change                      : "
          f"{100 * (predicted_validation.mean() / predicted_train[late_train.to_numpy()].mean() - 1):+.2f}%")
    print("  That change comes from market_index and quarter_end only. The residual drift is by")
    print("  construction the part features cannot express, so it is invisible here.")
    print()
    return model, preprocessor


def exposure(train, validation, december, config) -> None:
    """How many dollars does the T0/T1/T2 choice actually move on the deliverable?"""
    target = config["target"]
    december_full = augment_december(
        december,
        build_market_index_lookup(validation),
        build_city_coordinates(train),
    )

    days_epoch = pd.Timestamp("2025-01-01")
    train_days = (train["date"] - days_epoch).dt.days.to_numpy(dtype=float)
    december_days = (december_full["date"] - days_epoch).dt.days.to_numpy(dtype=float)
    slope = np.polyfit(train_days, np.log(train[target].to_numpy()), 1)[0]
    centre = train_days.mean()

    results = {}
    for arm in ("T0_no_trend", "T1_time_feature", "T2_detrend"):
        use_time = arm == "T1_time_feature"
        features_train = build_features(train, include_time_index=use_time)
        features_december = build_features(december_full, include_time_index=use_time)

        preprocessor = make_preprocessor(MODEL_KIND, include_time_index=use_time)
        preprocessor.fit(features_train)
        train_matrix = preprocessor.transform(features_train)
        december_matrix = preprocessor.transform(features_december)
        train_matrix, december_matrix = align_categoricals(
            MODEL_KIND, train_matrix, december_matrix
        )

        offsets = (None, None)
        if arm == "T2_detrend":
            offsets = (slope * (train_days - centre), slope * (december_days - centre))

        model = make_model(MODEL_KIND, config)
        results[arm] = fit_predict(
            model, train_matrix, train[target].to_numpy(), december_matrix,
            train_log_offset=offsets[0], predict_log_offset=offsets[1],
        )

    print("December scenario (Lexington -> Fort Wayne, 360 mi, Dry Van, 32,000 lb):")
    baseline = results["T0_no_trend"].mean()
    for arm, predictions in results.items():
        print(f"  {arm:<16} mean ${predictions.mean():>8,.2f}   "
              f"range ${predictions.min():,.2f}-${predictions.max():,.2f}   "
              f"vs T0 {100 * (predictions.mean() / baseline - 1):+.2f}%")
    print()
    print(f"  Days extrapolated beyond the training window: "
          f"{int(december_days.max() - train_days.max())} (Dec 31 vs Oct 31)")


def main() -> None:
    config = load_config()
    target = config["target"]
    train, _, _ = prepare(config, load_raw("train_test", config))
    validation = load_raw("validation", config)
    validation["date"] = pd.to_datetime(validation["date"], format="%Y-%m-%d")
    december = load_raw("december_chart_inputs", config)
    december["date"] = pd.to_datetime(december["date"], format="%Y-%m-%d")

    print("=" * 92)
    print("1. BACKTEST — how reliable is a two-month trend extrapolation, historically?")
    print("=" * 92)
    residual = structural_residual(train, target)
    table = backtest_extrapolation(train, residual)
    print(table.to_string(index=False, float_format=lambda v: f"{v:,.2f}"))
    wins = int(table["trend_wins"].sum())
    print(f"\n  Trend extrapolation beat 'assume flat' in {wins} of {len(table)} origins.")
    print(f"  Mean absolute error — trend {table['trend_err_pp'].mean():.2f}pp "
          f"vs flat {table['flat_err_pp'].mean():.2f}pp")
    print(f"  Worst case         — trend {table['trend_err_pp'].max():.2f}pp "
          f"vs flat {table['flat_err_pp'].max():.2f}pp")

    print()
    print("=" * 92)
    print("2. IS THE DRIFT COMPOSITIONAL? (if it were, it would be visible without labels)")
    print("=" * 92)
    compositional_check(train, validation, config)

    print("=" * 92)
    print("3. EXPOSURE — how much does the choice move the deliverable?")
    print("=" * 92)
    exposure(train, validation, december, config)


if __name__ == "__main__":
    main()
