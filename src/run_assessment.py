from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from eda import summarize_data
from modeling import (
    HOLDOUT_START,
    clean_target_mask,
    fit_ensemble,
    predict_components,
    predict_ensemble,
    prepare_features,
    regression_metrics,
)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


def _city_coordinates(train: pd.DataFrame, validation: pd.DataFrame) -> dict[str, dict[str, float]]:
    combined = pd.concat(
        [
            train[["pickup", "pickup_lat", "pickup_lon"]].rename(
                columns={"pickup": "city", "pickup_lat": "lat", "pickup_lon": "lon"}
            ),
            train[["delivery", "delivery_lat", "delivery_lon"]].rename(
                columns={"delivery": "city", "delivery_lat": "lat", "delivery_lon": "lon"}
            ),
            validation[["pickup", "pickup_lat", "pickup_lon"]].rename(
                columns={"pickup": "city", "pickup_lat": "lat", "pickup_lon": "lon"}
            ),
            validation[["delivery", "delivery_lat", "delivery_lon"]].rename(
                columns={"delivery": "city", "delivery_lat": "lat", "delivery_lon": "lon"}
            ),
        ],
        ignore_index=True,
    )
    return combined.dropna().groupby("city")[["lat", "lon"]].median().to_dict("index")


def _rate_predictions(rpm: np.ndarray, distances: pd.Series) -> np.ndarray:
    return np.maximum(0.01, rpm) * pd.to_numeric(distances).to_numpy()


def run() -> dict:
    """Validate temporally, refit on all eligible development data, and write outputs."""
    train = pd.read_csv(DATA / "train_test.csv")
    validation = pd.read_csv(DATA / "validation.csv")
    template = pd.read_csv(DATA / "validation_predictions_template.csv")
    december = pd.read_csv(DATA / "december_chart_inputs_raw.csv")

    eda = summarize_data(train, validation)
    train_dates = pd.to_datetime(train["date"])
    fit_window = train_dates.lt(HOLDOUT_START)

    fit_weight_fallback = float(pd.to_numeric(train["weight"], errors="coerce").abs().loc[fit_window].median())
    fit_market_fallback = float(pd.to_numeric(train["market_index"], errors="coerce").loc[fit_window].median())
    train_features_holdout, fit_market_fallback = prepare_features(
        train, fit_market_fallback, fit_weight_fallback
    )

    target_rpm = pd.to_numeric(train["posted_rate"]) / pd.to_numeric(train["distance"])
    eligible = clean_target_mask(train)
    fit_mask = eligible & fit_window
    holdout_window = train_dates.ge(HOLDOUT_START) & train_dates.le("2025-10-31")
    holdout_clean_mask = eligible & holdout_window

    print(f"Fitting temporal holdout ensemble on {int(fit_mask.sum()):,} clean rows.", flush=True)
    holdout_ensemble = fit_ensemble(train_features_holdout.loc[fit_mask], target_rpm.loc[fit_mask])

    clean_components = predict_components(
        holdout_ensemble, train_features_holdout.loc[holdout_clean_mask]
    )
    all_components = predict_components(
        holdout_ensemble, train_features_holdout.loc[holdout_window]
    )

    clean_actual = pd.to_numeric(train.loc[holdout_clean_mask, "posted_rate"]).to_numpy()
    clean_dist = train.loc[holdout_clean_mask, "distance"]
    all_actual = pd.to_numeric(train.loc[holdout_window, "posted_rate"]).to_numpy()
    all_dist = train.loc[holdout_window, "distance"]

    metrics = {
        "split": {
            "train_start": str(train_dates.min().date()),
            "train_end": "2025-08-31",
            "holdout_start": "2025-09-01",
            "holdout_end": "2025-10-31",
            "train_rows_before_filter": int(fit_window.sum()),
            "train_rows_after_filter": int(fit_mask.sum()),
            "holdout_rows_before_filter": int(holdout_window.sum()),
            "holdout_rows_after_filter": int(holdout_clean_mask.sum()),
        },
        "holdout_clean": regression_metrics(
            clean_actual, _rate_predictions(clean_components["ensemble_rpm"], clean_dist)
        ),
        "holdout_all": regression_metrics(
            all_actual, _rate_predictions(all_components["ensemble_rpm"], all_dist)
        ),
        "component_comparison_clean": {
            "ridge_log_base": regression_metrics(
                clean_actual, _rate_predictions(clean_components["linear_rpm"], clean_dist)
            ),
            "ridge_plus_lgbm": regression_metrics(
                clean_actual, _rate_predictions(clean_components["lgbm_hybrid_rpm"], clean_dist)
            ),
            "ridge_plus_hgbr": regression_metrics(
                clean_actual, _rate_predictions(clean_components["hgbr_hybrid_rpm"], clean_dist)
            ),
            "blended_ensemble": regression_metrics(
                clean_actual, _rate_predictions(clean_components["ensemble_rpm"], clean_dist)
            ),
        },
    }

    # Refit on all eligible development rows using full-development fallback medians
    full_weight_fallback = float(pd.to_numeric(train["weight"], errors="coerce").abs().median())
    full_market_fallback = float(pd.to_numeric(train["market_index"], errors="coerce").median())
    train_features_full, full_market_fallback = prepare_features(
        train, full_market_fallback, full_weight_fallback
    )

    print(f"Refitting final ensemble on {int(eligible.sum()):,} clean development rows.", flush=True)
    final_ensemble = fit_ensemble(train_features_full.loc[eligible], target_rpm.loc[eligible])

    validation_features, _ = prepare_features(
        validation, full_market_fallback, full_weight_fallback
    )
    validation_rpm = predict_ensemble(final_ensemble, validation_features)
    validation_rates = _rate_predictions(validation_rpm, validation["distance"])

    print(f"Predicting {len(validation):,} final validation loads.", flush=True)
    predictions = template[["load_id"]].copy()
    if predictions["load_id"].astype(str).tolist() != validation["load_id"].astype(str).tolist():
        raise ValueError("prediction template load_id order does not match validation.csv")
    predictions["predicted_rate"] = np.round(validation_rates, 2)
    predictions.to_csv(ROOT / "validation_predictions.csv", index=False)

    city_coords = _city_coordinates(train, validation)
    december_features = december.copy()
    for place, lat_col, lon_col in [
        ("pickup", "pickup_lat", "pickup_lon"),
        ("delivery", "delivery_lat", "delivery_lon"),
    ]:
        coords = december_features[place].map(city_coords)
        if coords.isna().any():
            raise ValueError(f"coordinates unavailable for December {place}")
        december_features[lat_col] = coords.map(lambda item: item["lat"])
        december_features[lon_col] = coords.map(lambda item: item["lon"])

    validation_market = pd.to_numeric(validation["market_index"], errors="coerce")
    validation_dates = pd.to_datetime(validation["date"])
    daily_validation_market = validation_market.groupby(validation_dates).mean()
    december_features["market_index"] = pd.to_datetime(december_features["date"]).map(
        daily_validation_market
    )
    december_features, _ = prepare_features(
        december_features, full_market_fallback, full_weight_fallback
    )
    december_rpm = predict_ensemble(final_ensemble, december_features)
    december["predicted_rate"] = np.round(_rate_predictions(december_rpm, december["distance"]), 2)
    december.to_csv(DATA / "december_chart_inputs.csv", index=False)

    dec_stats = {
        "min_rate": float(december["predicted_rate"].min()),
        "max_rate": float(december["predicted_rate"].max()),
        "mean_rate": float(december["predicted_rate"].mean()),
        "dec_01_rate": float(december.loc[december["date"] == "2025-12-01", "predicted_rate"].iloc[0]),
        "dec_25_rate": float(december.loc[december["date"] == "2025-12-25", "predicted_rate"].iloc[0]),
        "dec_31_rate": float(december.loc[december["date"] == "2025-12-31", "predicted_rate"].iloc[0]),
    }

    output = {"eda": eda, "metrics": metrics, "december_summary": dec_stats}
    (ROOT / "reports" / "assessment_metrics.json").write_text(
        json.dumps(output, indent=2), encoding="utf-8"
    )
    print(json.dumps(output, indent=2))
    print(f"Wrote {len(predictions)} validation predictions.")
    print(f"Wrote {len(december)} December predictions.")
    return output


if __name__ == "__main__":
    run()
