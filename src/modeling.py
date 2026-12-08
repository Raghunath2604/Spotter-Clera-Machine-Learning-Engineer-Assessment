from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.compose import ColumnTransformer
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import OneHotEncoder

NUMERIC_FEATURES = [
    "pickup_lat",
    "pickup_lon",
    "delivery_lat",
    "delivery_lon",
    "distance",
    "weight",
    "weight_was_negative",
    "weight_was_missing",
    "market_index",
    "market_index_was_missing",
    "haversine_miles",
    "route_circuity",
    "delta_lat",
    "delta_lon",
    "sin_doy",
    "cos_doy",
    "sin_dow",
    "cos_dow",
    "is_weekend",
    "holiday_proximity",
    "is_holiday",
]
CATEGORICAL_FEATURES = ["equipment"]
TARGET_MIN_RPM = 1.25
TARGET_MAX_RPM = 4.0
HOLDOUT_START = pd.Timestamp("2025-09-01")


def _nth_weekday(year: int, month: int, weekday: int, occurrence: int) -> date:
    first = date(year, month, 1)
    return first + timedelta(days=(weekday - first.weekday()) % 7 + 7 * (occurrence - 1))


def _last_weekday(year: int, month: int, weekday: int) -> date:
    next_month = date(year + (month == 12), month % 12 + 1, 1)
    last = next_month - timedelta(days=1)
    return last - timedelta(days=(last.weekday() - weekday) % 7)


def us_federal_holidays(year: int) -> list[date]:
    return [
        date(year, 1, 1),
        _nth_weekday(year, 1, 0, 3),
        _nth_weekday(year, 2, 0, 3),
        _last_weekday(year, 5, 0),
        date(year, 6, 19),
        date(year, 7, 4),
        _nth_weekday(year, 9, 0, 1),
        _nth_weekday(year, 10, 0, 2),
        date(year, 11, 11),
        _nth_weekday(year, 11, 3, 4),
        date(year, 12, 25),
    ]


def prepare_features(
    frame: pd.DataFrame,
    market_fallback: float | None = None,
    weight_fallback: float | None = None,
) -> tuple[pd.DataFrame, float]:
    result = frame.copy()
    result["date"] = pd.to_datetime(result["date"], errors="coerce")
    if result["date"].isna().any():
        raise ValueError("date contains invalid values")

    weight = pd.to_numeric(result["weight"], errors="coerce")
    result["weight_was_missing"] = weight.isna().astype("int8")
    result["weight_was_negative"] = weight.lt(0).fillna(False).astype("int8")
    weight = weight.abs()
    weight_median = float(weight.median()) if weight_fallback is None else float(weight_fallback)
    if not np.isfinite(weight_median):
        raise ValueError("weight has no finite values for median imputation")
    result["weight"] = weight.fillna(weight_median)

    market = pd.to_numeric(result["market_index"], errors="coerce")
    result["market_index_was_missing"] = market.isna().astype("int8")
    daily_market = market.groupby(result["date"]).transform("mean")
    if market_fallback is None:
        market_fallback = float(market.median())
    if not np.isfinite(market_fallback):
        raise ValueError("market_index has no finite values for fallback imputation")
    result["market_index"] = market.fillna(daily_market).fillna(market_fallback)

    for column in ["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon", "distance"]:
        result[column] = pd.to_numeric(result[column], errors="coerce")
    if result[["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon", "distance"]].isna().any().any():
        raise ValueError("spatial feature columns contain missing or invalid values")
    if (result["distance"] <= 0).any():
        raise ValueError("distance must be positive")

    latitude_1 = np.radians(result["pickup_lat"].to_numpy())
    latitude_2 = np.radians(result["delivery_lat"].to_numpy())
    delta_latitude = latitude_2 - latitude_1
    delta_longitude = np.radians(
        result["delivery_lon"].to_numpy() - result["pickup_lon"].to_numpy()
    )
    haversine = (
        np.sin(delta_latitude / 2) ** 2
        + np.cos(latitude_1) * np.cos(latitude_2) * np.sin(delta_longitude / 2) ** 2
    )
    result["haversine_miles"] = 3958.7613 * 2 * np.arcsin(np.sqrt(np.clip(haversine, 0, 1)))
    result["route_circuity"] = result["distance"] / result["haversine_miles"].clip(lower=1)
    result["delta_lat"] = result["delivery_lat"] - result["pickup_lat"]
    result["delta_lon"] = result["delivery_lon"] - result["pickup_lon"]

    day_of_year = result["date"].dt.dayofyear
    day_of_week = result["date"].dt.dayofweek
    result["sin_doy"] = np.sin(2 * np.pi * day_of_year / 365.25)
    result["cos_doy"] = np.cos(2 * np.pi * day_of_year / 365.25)
    result["sin_dow"] = np.sin(2 * np.pi * day_of_week / 7)
    result["cos_dow"] = np.cos(2 * np.pi * day_of_week / 7)
    result["is_weekend"] = day_of_week.isin([5, 6]).astype("int8")
    holiday_dates = sorted(
        holiday for year in result["date"].dt.year.unique() for holiday in us_federal_holidays(int(year))
    )
    dates = result["date"].dt.date
    result["holiday_proximity"] = dates.map(
        lambda value: min(abs((value - holiday).days) for holiday in holiday_dates)
    )
    result["is_holiday"] = dates.isin(holiday_dates).astype("int8")

    for column in CATEGORICAL_FEATURES:
        result[column] = result[column].fillna("Unknown").astype(str)

    features = result[NUMERIC_FEATURES + CATEGORICAL_FEATURES].copy()
    return features, market_fallback


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        [
            ("numeric", "passthrough", NUMERIC_FEATURES),
            ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def build_model(seed: int) -> LGBMRegressor:
    return LGBMRegressor(
        objective="regression_l1",
        n_estimators=100,
        learning_rate=0.045,
        num_leaves=31,
        max_depth=-1,
        min_child_samples=35,
        subsample=0.9,
        subsample_freq=1,
        colsample_bytree=0.9,
        reg_lambda=2.0,
        random_state=seed,
        n_jobs=2,
        verbosity=-1,
    )


def fit_ensemble(features: pd.DataFrame, target: pd.Series) -> tuple[ColumnTransformer, list[LGBMRegressor]]:
    preprocessor = build_preprocessor()
    transformed = preprocessor.fit_transform(features)
    models = []
    for seed in (17, 47, 91):
        model = build_model(seed)
        model.fit(transformed, target)
        models.append(model)
    return preprocessor, models


def predict_ensemble(
    preprocessor: ColumnTransformer,
    models: list[LGBMRegressor],
    features: pd.DataFrame,
) -> np.ndarray:
    transformed = preprocessor.transform(features)
    return np.mean([model.predict(transformed) for model in models], axis=0)


def regression_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    return {
        "mae": float(mean_absolute_error(actual, predicted)),
        "rmse": float(np.sqrt(mean_squared_error(actual, predicted))),
        "mape_percent": float(np.mean(np.abs((actual - predicted) / actual)) * 100),
    }


def clean_target_mask(frame: pd.DataFrame) -> pd.Series:
    rate = pd.to_numeric(frame["posted_rate"], errors="coerce")
    distance = pd.to_numeric(frame["distance"], errors="coerce")
    rpm = rate / distance
    return np.isfinite(rpm) & rpm.between(TARGET_MIN_RPM, TARGET_MAX_RPM, inclusive="both")
