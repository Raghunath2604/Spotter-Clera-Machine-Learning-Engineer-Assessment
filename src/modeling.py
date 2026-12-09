from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

TARGET_MIN_RPM = 1.25
TARGET_MAX_RPM = 4.0
HOLDOUT_START = pd.Timestamp("2025-09-01")

SHARED_FEATURES = [
    "inv_d",
    "log_d",
    "distance",
    "sqrt_d",
    "weight_k",
    "weight_c2",
    "weight_c3",
    "sin_w1",
    "cos_w1",
    "weight_was_missing",
    "weight_was_negative",
    "market_index",
    "market_c2",
    "log_market_index",
    "market_index_was_missing",
    "is_reefer",
    "is_flatbed",
    "is_dry_van",
    "reefer_inv_d",
    "flatbed_inv_d",
    "reefer_log_d",
    "flatbed_log_d",
    "reefer_mkt",
    "flatbed_mkt",
    "pickup_lat",
    "pickup_lon",
    "delivery_lat",
    "delivery_lon",
    "pickup_lat_c2",
    "pickup_lon_c2",
    "delivery_lat_c2",
    "delivery_lon_c2",
    "pickup_lat_lon_c",
    "delivery_lat_lon_c",
    "delta_lat",
    "delta_lon",
    "abs_delta_lat",
    "abs_delta_lon",
    "mid_lat",
    "mid_lon",
    "sin_bearing",
    "cos_bearing",
    "haversine_miles",
    "route_circuity",
    "log_circuity",
    "sin_dow",
    "cos_dow",
    "is_weekend",
    "holiday_proximity",
    "exp_holiday",
    "is_holiday",
    "quarter_progress",
    "quarter_progress2",
    "exp_qe_7",
    "exp_qe_14",
    "exp_me_5",
]

LINEAR_FEATURES = SHARED_FEATURES + ["t_year"]
TREE_FEATURES = SHARED_FEATURES + ["sin_doy", "cos_doy", "days_to_qe", "days_to_me"]


@dataclass
class ResidualEnsemble:
    """Linear log(RPM) baseline paired with multi-seed L1 GBDT residual learners."""

    linear_base: Pipeline
    lgbm_models: list[LGBMRegressor]
    hgbr_models: list[HistGradientBoostingRegressor]
    lgbm_weight: float = 0.5


def _nth_weekday(year: int, month: int, weekday: int, occurrence: int) -> date:
    first = date(year, month, 1)
    return first + timedelta(days=(weekday - first.weekday()) % 7 + 7 * (occurrence - 1))


def _last_weekday(year: int, month: int, weekday: int) -> date:
    next_month = date(year + (month == 12), month % 12 + 1, 1)
    last = next_month - timedelta(days=1)
    return last - timedelta(days=(last.weekday() - weekday) % 7)


def us_federal_holidays(year: int) -> list[date]:
    """Return US federal holidays for calendar year."""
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
    """Clean weight/market inputs and engineer spatial, equipment, and calendar features."""
    result = frame.copy()
    dt = pd.to_datetime(result["date"], errors="coerce")
    if dt.isna().any():
        raise ValueError("date contains invalid values")

    weight_raw = pd.to_numeric(result["weight"], errors="coerce")
    weight_was_missing = weight_raw.isna().astype("float64")
    weight_was_negative = weight_raw.lt(0).fillna(False).astype("float64")
    weight_abs = weight_raw.abs()
    weight_median = float(weight_abs.median()) if weight_fallback is None else float(weight_fallback)
    if not np.isfinite(weight_median):
        raise ValueError("weight has no finite values for median imputation")
    weight_k = weight_abs.fillna(weight_median) / 1000.0
    weight_c = (weight_k - 31.0) / 8.0

    market_raw = pd.to_numeric(result["market_index"], errors="coerce")
    market_was_missing = market_raw.isna().astype("float64")
    daily_market = market_raw.groupby(dt).transform("mean")
    if market_fallback is None:
        market_fallback = float(market_raw.median())
    if not np.isfinite(market_fallback):
        raise ValueError("market_index has no finite values for fallback imputation")
    market = market_raw.fillna(daily_market).fillna(market_fallback)
    market_c = (market - 1.05) / 0.15

    for column in ["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon", "distance"]:
        result[column] = pd.to_numeric(result[column], errors="coerce")
    if result[["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon", "distance"]].isna().any().any():
        raise ValueError("spatial feature columns contain missing or invalid values")
    if (result["distance"] <= 0).any():
        raise ValueError("distance must be positive")

    plat = result["pickup_lat"]
    plon = result["pickup_lon"]
    dlat = result["delivery_lat"]
    dlon = result["delivery_lon"]
    distance = result["distance"]

    lat1 = np.radians(plat.to_numpy())
    lon1 = np.radians(plon.to_numpy())
    lat2 = np.radians(dlat.to_numpy())
    lon2 = np.radians(dlon.to_numpy())
    dlat_r = lat2 - lat1
    dlon_r = lon2 - lon1
    hav = np.sin(dlat_r / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon_r / 2) ** 2
    haversine_miles = 3958.7613 * 2 * np.arcsin(np.sqrt(np.clip(hav, 0, 1)))
    route_circuity = distance / np.maximum(haversine_miles, 1.0)
    bearing = np.arctan2(
        np.sin(dlon_r) * np.cos(lat2),
        np.cos(lat1) * np.sin(lat2) - np.sin(lat1) * np.cos(lat2) * np.cos(dlon_r),
    )

    plat_c = (plat - 37.0) / 5.0
    plon_c = (plon + 95.0) / 15.0
    dlat_c = (dlat - 37.0) / 5.0
    dlon_c = (dlon + 95.0) / 15.0

    equipment = result["equipment"].fillna("Unknown").astype(str)
    is_reefer = (equipment == "Reefer").astype("float64")
    is_flatbed = (equipment == "Flatbed").astype("float64")
    is_dry_van = (equipment == "Dry Van").astype("float64")
    inv_d = 1.0 / distance
    log_d = np.log(distance)

    day_of_year = dt.dt.dayofyear
    day_of_week = dt.dt.dayofweek
    q_start = dt.dt.to_period("Q").dt.start_time
    q_end = dt.dt.to_period("Q").dt.end_time
    doq = (dt - q_start).dt.days
    q_len = (q_end - q_start).dt.days + 1
    days_to_qe = (q_end - dt).dt.days
    days_to_me = dt.dt.days_in_month - dt.dt.day
    q_prog = doq / q_len

    holiday_dates = sorted(
        holiday for year in dt.dt.year.unique() for holiday in us_federal_holidays(int(year))
    )
    dates = dt.dt.date
    holiday_proximity = dates.map(lambda value: min(abs((value - h).days) for h in holiday_dates))
    is_holiday = dates.isin(holiday_dates).astype("float64")

    features = pd.DataFrame(
        {
            "inv_d": inv_d,
            "log_d": log_d,
            "distance": distance,
            "sqrt_d": np.sqrt(distance),
            "weight_k": weight_k,
            "weight_c2": weight_c**2,
            "weight_c3": weight_c**3,
            "sin_w1": np.sin(2 * np.pi * weight_k / 47.5),
            "cos_w1": np.cos(2 * np.pi * weight_k / 47.5),
            "weight_was_missing": weight_was_missing,
            "weight_was_negative": weight_was_negative,
            "market_index": market,
            "market_c2": market_c**2,
            "log_market_index": np.log(np.maximum(market, 1e-4)),
            "market_index_was_missing": market_was_missing,
            "is_reefer": is_reefer,
            "is_flatbed": is_flatbed,
            "is_dry_van": is_dry_van,
            "reefer_inv_d": is_reefer * inv_d,
            "flatbed_inv_d": is_flatbed * inv_d,
            "reefer_log_d": is_reefer * log_d,
            "flatbed_log_d": is_flatbed * log_d,
            "reefer_mkt": is_reefer * market,
            "flatbed_mkt": is_flatbed * market,
            "pickup_lat": plat,
            "pickup_lon": plon,
            "delivery_lat": dlat,
            "delivery_lon": dlon,
            "pickup_lat_c2": plat_c**2,
            "pickup_lon_c2": plon_c**2,
            "delivery_lat_c2": dlat_c**2,
            "delivery_lon_c2": dlon_c**2,
            "pickup_lat_lon_c": plat_c * plon_c,
            "delivery_lat_lon_c": dlat_c * dlon_c,
            "delta_lat": dlat - plat,
            "delta_lon": dlon - plon,
            "abs_delta_lat": (dlat - plat).abs(),
            "abs_delta_lon": (dlon - plon).abs(),
            "mid_lat": 0.5 * (plat + dlat),
            "mid_lon": 0.5 * (plon + dlon),
            "sin_bearing": np.sin(bearing),
            "cos_bearing": np.cos(bearing),
            "haversine_miles": haversine_miles,
            "route_circuity": route_circuity,
            "log_circuity": np.log(np.maximum(route_circuity, 1.0)),
            "sin_doy": np.sin(2 * np.pi * day_of_year / 365.25),
            "cos_doy": np.cos(2 * np.pi * day_of_year / 365.25),
            "sin_dow": np.sin(2 * np.pi * day_of_week / 7.0),
            "cos_dow": np.cos(2 * np.pi * day_of_week / 7.0),
            "is_weekend": day_of_week.isin([5, 6]).astype("float64"),
            "holiday_proximity": holiday_proximity.astype("float64"),
            "exp_holiday": np.exp(-holiday_proximity / 3.0),
            "is_holiday": is_holiday,
            "quarter_progress": q_prog,
            "quarter_progress2": q_prog**2,
            "days_to_qe": days_to_qe.astype("float64"),
            "days_to_me": days_to_me.astype("float64"),
            "exp_qe_7": np.exp(-days_to_qe / 7.0),
            "exp_qe_14": np.exp(-days_to_qe / 14.0),
            "exp_me_5": np.exp(-days_to_me / 5.0),
            "t_year": day_of_year / 365.25,
        },
        index=result.index,
    )
    return features, market_fallback


def _build_lgbm(seed: int) -> LGBMRegressor:
    # n_jobs=1 avoids OpenMP thread contention on Windows while preserving deterministic speed.
    return LGBMRegressor(
        objective="regression_l1",
        n_estimators=900,
        learning_rate=0.03,
        num_leaves=63,
        max_depth=-1,
        min_child_samples=30,
        subsample=0.9,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_lambda=2.0,
        random_state=seed,
        n_jobs=1,
        verbosity=-1,
    )


def _build_hgbr(seed: int) -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(
        loss="absolute_error",
        max_iter=500,
        learning_rate=0.04,
        max_leaf_nodes=63,
        min_samples_leaf=30,
        l2_regularization=2.0,
        random_state=seed,
    )


def fit_ensemble(features: pd.DataFrame, target_rpm: pd.Series) -> ResidualEnsemble:
    """Fit Ridge log(RPM) baseline and multi-seed L1 GBDT residual learners."""
    target_log = np.log(np.maximum(target_rpm.to_numpy(dtype=float), 1e-4))
    linear_base = make_pipeline(StandardScaler(), Ridge(alpha=5.0))
    linear_base.fit(features[LINEAR_FEATURES], target_log)

    residuals = target_log - linear_base.predict(features[LINEAR_FEATURES])
    tree_x = features[TREE_FEATURES]

    lgbm_models = []
    for seed in (17, 47, 91):
        model = _build_lgbm(seed)
        model.fit(tree_x, residuals)
        lgbm_models.append(model)

    hgbr_models = []
    for seed in (17, 47):
        model = _build_hgbr(seed)
        model.fit(tree_x, residuals)
        hgbr_models.append(model)

    return ResidualEnsemble(
        linear_base=linear_base,
        lgbm_models=lgbm_models,
        hgbr_models=hgbr_models,
        lgbm_weight=0.5,
    )


def predict_components(
    ensemble: ResidualEnsemble, features: pd.DataFrame
) -> dict[str, np.ndarray]:
    """Predict RPM from the linear base and blended GBDT residual components."""
    base_log = ensemble.linear_base.predict(features[LINEAR_FEATURES])
    tree_x = features[TREE_FEATURES]
    lgbm_res = np.mean([model.predict(tree_x) for model in ensemble.lgbm_models], axis=0)
    hgbr_res = np.mean([model.predict(tree_x) for model in ensemble.hgbr_models], axis=0)
    blended_res = ensemble.lgbm_weight * lgbm_res + (1.0 - ensemble.lgbm_weight) * hgbr_res
    return {
        "linear_rpm": np.exp(base_log),
        "lgbm_hybrid_rpm": np.exp(base_log + lgbm_res),
        "hgbr_hybrid_rpm": np.exp(base_log + hgbr_res),
        "ensemble_rpm": np.exp(base_log + blended_res),
    }


def predict_ensemble(ensemble: ResidualEnsemble, features: pd.DataFrame) -> np.ndarray:
    """Predict rate-per-mile using the full Ridge + L1 GBDT residual ensemble."""
    return predict_components(ensemble, features)["ensemble_rpm"]


def regression_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    """Compute MAE, RMSE, and MAPE (%) on dollar-per-load predictions."""
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    return {
        "mae": float(mean_absolute_error(actual, predicted)),
        "rmse": float(np.sqrt(mean_squared_error(actual, predicted))),
        "mape_percent": float(np.mean(np.abs((actual - predicted) / actual)) * 100),
    }


def clean_target_mask(frame: pd.DataFrame) -> pd.Series:
    """Flag training targets inside [1.25, 4.00] $/mile."""
    rate = pd.to_numeric(frame["posted_rate"], errors="coerce")
    distance = pd.to_numeric(frame["distance"], errors="coerce")
    rpm = rate / distance
    return np.isfinite(rpm) & rpm.between(TARGET_MIN_RPM, TARGET_MAX_RPM, inclusive="both")
