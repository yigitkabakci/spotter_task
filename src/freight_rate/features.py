"""Feature engineering.

Two layers, deliberately separated:

* :func:`build_features` is deterministic and model-agnostic. It fits nothing and encodes
  nothing — it produces the semantic columns, leaving `equipment`, `pickup` and `delivery`
  as plain categorical values. Every model sees the same information here.
* :func:`make_preprocessor` is where the *only* model-specific choices live, and where every
  learned transformation happens. It returns an unfitted transformer; the caller fits it
  inside a fold, on `fold.train_index` alone.

The split matters. If encoding leaked into `build_features`, the four candidate models would
stop being comparable, because the feature set and the model would vary together.

Constraints established in Milestone 2 (EDA). These are findings, not opinions;
see notebooks/01_eda.ipynb for the evidence behind each one.

1. Coordinates are approximate and must not be trusted at short range.
   Cities are placed a degree or two away from their real positions
   (Philadelphia sits at lon -72.97 vs. the true -75.16), and `distance` is
   floored at exactly 70 miles. On short lanes the two disagree wildly —
   Shreveport -> New Orleans reports 70 miles against a 7.3 mile great-circle
   distance, a circuity factor of 9.6. Median circuity is a realistic 1.18, so
   the columns agree in aggregate and only break down at the short end.

   Consequence: `distance` is the trustworthy geography column. lat/lon may be
   used as coarse regional identifiers (rough clusters, broad direction) but
   NOT for derived geometry — no great-circle features, no bearing, no
   circuity ratio, no "detour" signals. Anything that assumes the coordinates
   are metrically accurate will encode noise on exactly the short-haul lanes
   where rate-per-mile is most volatile.

2. `weight` carries sign corruption and synthetic bounds.
   292 training rows are negative; their |weight| distribution is
   indistinguishable from the positive rows, so `abs(weight)` recovers the
   true value and the rows should be kept, not dropped. Preserve the raw sign
   as a binary `was_weight_negative` feature so the information is not lost.
   The column is clipped to [5,000, 47,500] by the data generator, so values
   above the 45,000 lb legal payload are an artifact of that cap and must not
   be filtered as invalid.

3. Any city- or lane-level encoding needs an explicit unseen-category path.
   Eight of the 72 cities appear in validation but never in training.

4. Features must be derivable for the December scenario, or a second model is
   required. `december-chart-inputs.csv` supplies only pickup, delivery,
   distance, equipment, weight and date. lat/lon are recoverable by city
   lookup and `market_index` by date lookup (see :func:`augment_december`);
   `quote_signal` is rejected outright, so nothing depends on it.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC_FEATURES = [
    "distance",
    "weight",
    "market_index",
    "pickup_lat",
    "pickup_lon",
    "delivery_lat",
    "delivery_lon",
]
BINARY_FEATURES = [
    "was_weight_negative",
    "weight_missing",
    "market_index_missing",
    "quarter_end",
]
CATEGORICAL_FEATURES = ["equipment", "pickup", "delivery"]
FEATURE_COLUMNS = NUMERIC_FEATURES + BINARY_FEATURES + CATEGORICAL_FEATURES

# Optional, off by default — experiment E3 only. Days since a FIXED epoch rather than since the
# first row of whatever frame is passed, so train, validation and December all sit on one axis
# and December extrapolates naturally instead of restarting at zero.
TIME_INDEX = "days_since_epoch"
TIME_INDEX_EPOCH = pd.Timestamp("2025-01-01")

# Models that cannot consume raw categorical values and therefore need one-hot encoding.
ONE_HOT_MODELS = frozenset({"linear", "forest"})
# Models that consume categorical columns directly. LightGBM wants `category` dtype and
# CatBoost wants column indices; both are set at fit time in Milestone 5, not here.
NATIVE_CATEGORICAL_MODELS = frozenset({"lightgbm", "catboost"})
MODEL_KINDS = ONE_HOT_MODELS | NATIVE_CATEGORICAL_MODELS

_REQUIRED_INPUT_COLUMNS = [
    "distance",
    "weight",
    "market_index",
    "equipment",
    "pickup",
    "delivery",
    "pickup_lat",
    "pickup_lon",
    "delivery_lat",
    "delivery_lon",
    "date",
]


def build_features(frame: pd.DataFrame, include_time_index: bool = False) -> pd.DataFrame:
    """Turn a raw frame into the model-agnostic feature table.

    Deterministic: no statistic is estimated, so this is safe to run on any dataset before
    splitting. Categorical columns come out as plain values — encoding belongs to
    :func:`make_preprocessor`.

    The input must already carry `market_index` and coordinates; the December scenario is
    brought up to this schema by :func:`augment_december` first, so there is exactly one
    feature path for all three datasets.
    """
    missing = [column for column in _REQUIRED_INPUT_COLUMNS if column not in frame.columns]
    if missing:
        raise KeyError(
            f"missing input columns: {', '.join(missing)}. "
            "The December scenario must go through augment_december() first."
        )
    if not pd.api.types.is_datetime64_any_dtype(frame["date"]):
        raise TypeError(
            "date must already be datetime64 — parse it at the call site so the format "
            "is visible rather than guessed here"
        )

    weight = frame["weight"]
    features = pd.DataFrame(index=frame.index)

    features["distance"] = frame["distance"].astype(float)
    # EDA constraint 2: the sign is corruption, the magnitude is real.
    features["weight"] = weight.abs().astype(float)
    features["market_index"] = frame["market_index"].astype(float)
    for column in ("pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"):
        features[column] = frame[column].astype(float)

    features["was_weight_negative"] = (weight < 0).fillna(False).astype(bool)
    features["weight_missing"] = weight.isna().to_numpy()
    features["market_index_missing"] = frame["market_index"].isna().to_numpy()
    # EDA finding C10: the lift is on the third month of each quarter, not the month of year.
    features["quarter_end"] = (frame["date"].dt.month % 3 == 0).to_numpy()

    for column in CATEGORICAL_FEATURES:
        features[column] = frame[column].astype(object)

    if not include_time_index:
        return features[FEATURE_COLUMNS]

    features[TIME_INDEX] = (frame["date"] - TIME_INDEX_EPOCH).dt.days.astype(float)
    return features[[*NUMERIC_FEATURES, TIME_INDEX, *BINARY_FEATURES, *CATEGORICAL_FEATURES]]


def make_preprocessor(
    model_kind: str,
    impute: bool = True,
    include_time_index: bool = False,
    city_encoding: str = "one_hot",
) -> ColumnTransformer:
    """Return the unfitted preprocessing pipeline for one candidate model.

    Fit it inside a fold and nowhere else::

        pre = make_preprocessor("linear")
        pre.fit(features.iloc[fold.train_index])
        train_matrix = pre.transform(features.iloc[fold.train_index])
        valid_matrix = pre.transform(features.iloc[fold.validation_index])

    Every learned statistic — imputation medians, the one-hot category list, scaler means and
    standard deviations — is therefore estimated on training rows alone.

    Only two things vary across models, and both are forced by model capability rather than
    chosen for performance:

    * **One-hot encoding** — required for Linear Regression and Random Forest, which cannot
      consume raw categorical values. Not applied for LightGBM or CatBoost, which handle
      categoricals natively.
    * **Scaling** — required for Linear Regression only.

    Median imputation is applied for *all four* models. LightGBM and CatBoost could handle
    missing values natively, but letting them do so in the primary comparison would confound
    "which model is better" with "which preprocessing is better". `impute=False` switches it
    off for those two, and exists solely for the Milestone 5 ablation (experiments E5/E6) —
    it is a parameter rather than a second code path so the two pipelines cannot drift apart.
    """
    if model_kind not in MODEL_KINDS:
        raise ValueError(
            f"unknown model kind {model_kind!r}; expected one of {', '.join(sorted(MODEL_KINDS))}"
        )
    if not impute and model_kind not in NATIVE_CATEGORICAL_MODELS:
        raise ValueError(
            f"{model_kind} cannot consume missing values; impute=False is only available "
            f"for {', '.join(sorted(NATIVE_CATEGORICAL_MODELS))}"
        )

    numeric_steps: list[tuple[str, Any]] = []
    if impute:
        numeric_steps.append(("impute", SimpleImputer(strategy="median")))
    if model_kind == "linear":
        numeric_steps.append(("scale", StandardScaler()))
    if city_encoding not in {"one_hot", "target"}:
        raise ValueError(f"unknown city_encoding {city_encoding!r}; expected 'one_hot' or 'target'")

    numeric: Any = Pipeline(numeric_steps) if numeric_steps else "passthrough"
    numeric_columns = [*NUMERIC_FEATURES, TIME_INDEX] if include_time_index else [*NUMERIC_FEATURES]
    categorical_columns = CATEGORICAL_FEATURES
    if city_encoding == "target":
        # Experiments E7a/E7b: the two high-cardinality columns arrive already encoded as numbers
        # (see encoding.py). `equipment` keeps one-hot — three levels, no sparsity problem.
        numeric_columns = [*numeric_columns, "pickup_target", "delivery_target"]
        categorical_columns = ["equipment"]

    if model_kind in ONE_HOT_MODELS:
        # handle_unknown="ignore" is the unseen-city path: a city absent from the fold's
        # training rows produces an all-zero block, and the model falls back on lat/lon.
        categorical = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    else:
        categorical = "passthrough"

    return ColumnTransformer(
        transformers=[
            ("numeric", numeric, numeric_columns),
            ("binary", "passthrough", BINARY_FEATURES),
            ("categorical", categorical, categorical_columns),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")


def build_market_index_lookup(validation: pd.DataFrame) -> pd.Series:
    """Daily `market_index`, keyed by date, for the December scenario.

    `december-chart-inputs.csv` has no `market_index` column, but `validation.csv` covers the
    same December and does. The index is a market-level quantity — 97.8% of its variance is
    between days, with a within-day standard deviation of 0.0246 against a between-day spread
    of 0.0713 — so the daily mean is a precise estimate of the day's index rather than a
    statistic fitted to the validation set.

    Built once and returned read-only. `build_features` never touches `validation.csv`; the
    lookup is passed explicitly into :func:`augment_december`, so the one place this judgement
    call is made is visible in the call graph.
    """
    if not pd.api.types.is_datetime64_any_dtype(validation["date"]):
        raise TypeError("validation['date'] must already be datetime64")

    lookup = validation.groupby("date")["market_index"].mean().sort_index()
    if lookup.isna().any():
        raise ValueError("some dates have no non-null market_index values")

    lookup.to_numpy().setflags(write=False)
    return lookup


def build_city_coordinates(frame: pd.DataFrame) -> pd.DataFrame:
    """City -> (lat, lon), for the December scenario, which supplies no coordinates.

    Every city maps to exactly one coordinate pair in this dataset (verified in EDA §2.4);
    that invariant is re-checked here rather than assumed.
    """
    pickup = frame[["pickup", "pickup_lat", "pickup_lon"]].set_axis(
        ["city", "lat", "lon"], axis=1)
    delivery = frame[["delivery", "delivery_lat", "delivery_lon"]].set_axis(
        ["city", "lat", "lon"], axis=1)
    coordinates = pd.concat([pickup, delivery], ignore_index=True)

    distinct = coordinates.groupby("city")[["lat", "lon"]].nunique()
    inconsistent = distinct[(distinct["lat"] > 1) | (distinct["lon"] > 1)]
    if not inconsistent.empty:
        raise ValueError(
            f"cities with more than one coordinate pair: {', '.join(inconsistent.index)}"
        )

    return coordinates.groupby("city")[["lat", "lon"]].first()


def augment_december(
    december: pd.DataFrame,
    market_index_lookup: pd.Series,
    city_coordinates: pd.DataFrame,
) -> pd.DataFrame:
    """Raise the December scenario to the same schema as `validation.csv`.

    `december-chart-inputs.csv` supplies six inputs; `market_index` and the four coordinate
    columns are filled in here from lookups built elsewhere and passed in explicitly. After
    this, one `build_features` path serves all three datasets and December is not a special
    case anywhere downstream.

    Both lookups are treated as read-only. Fails loudly on a missing date or an unknown city
    rather than emitting a silent NaN that would be imputed away later.
    """
    if not pd.api.types.is_datetime64_any_dtype(december["date"]):
        raise TypeError("december['date'] must already be datetime64")

    augmented = december.copy()

    unknown_dates = set(augmented["date"]) - set(market_index_lookup.index)
    if unknown_dates:
        raise KeyError(
            f"{len(unknown_dates)} December date(s) absent from the market_index lookup: "
            f"{', '.join(str(pd.Timestamp(d).date()) for d in sorted(unknown_dates))}"
        )
    augmented["market_index"] = augmented["date"].map(market_index_lookup).to_numpy()

    cities = set(augmented["pickup"]) | set(augmented["delivery"])
    unknown_cities = cities - set(city_coordinates.index)
    if unknown_cities:
        raise KeyError(f"cities absent from the coordinate lookup: {', '.join(sorted(unknown_cities))}")

    for role in ("pickup", "delivery"):
        for axis in ("lat", "lon"):
            augmented[f"{role}_{axis}"] = (
                augmented[role].map(city_coordinates[axis]).to_numpy(dtype=float)
            )

    return augmented
