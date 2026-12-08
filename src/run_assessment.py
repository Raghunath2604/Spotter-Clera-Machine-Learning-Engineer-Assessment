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
    predict_ensemble,
    prepare_features,
    regression_metrics,
)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


def run() -> dict:
    train = pd.read_csv(DATA / "train_test.csv")
    validation = pd.read_csv(DATA / "validation.csv")
    template = pd.read_csv(DATA / "validation_predictions_template.csv")
    december = pd.read_csv(DATA / "december_chart_inputs_raw.csv")

    eda = summarize_data(train, validation)
    train_dates = pd.to_datetime(train["date"])
    fit_window = train_dates.lt(HOLDOUT_START)
    train_weight = pd.to_numeric(train["weight"], errors="coerce").abs()
    weight_fallback = float(train_weight.loc[fit_window].median())
    train_market = pd.to_numeric(train["market_index"], errors="coerce")
    market_fallback = float(train_market.loc[fit_window].median())
    train_features, market_fallback = prepare_features(
        train, market_fallback, weight_fallback
    )
    target_rpm = pd.to_numeric(train["posted_rate"]) / pd.to_numeric(train["distance"])
    eligible = clean_target_mask(train)
    fit_mask = eligible & train_dates.lt(HOLDOUT_START)
    holdout_mask = eligible & train_dates.ge(HOLDOUT_START) & train_dates.le("2025-10-31")

    print(f"Fitting temporal holdout ensemble on {int(fit_mask.sum()):,} clean rows.", flush=True)
    holdout_preprocessor, holdout_models = fit_ensemble(
        train_features.loc[fit_mask], target_rpm.loc[fit_mask]
    )
    holdout_prediction_rpm = predict_ensemble(
        holdout_preprocessor, holdout_models, train_features.loc[holdout_mask]
    )
    holdout_actual_rate = pd.to_numeric(train.loc[holdout_mask, "posted_rate"]).to_numpy()
    holdout_distance = pd.to_numeric(train.loc[holdout_mask, "distance"]).to_numpy()
    holdout_predicted_rate = np.maximum(0.01, holdout_prediction_rpm) * holdout_distance
    holdout_all = clean_target_mask(train.loc[train_dates.ge(HOLDOUT_START)])
    holdout_all_features = train_features.loc[train_dates.ge(HOLDOUT_START)]
    holdout_all_rpm_pred = predict_ensemble(
        holdout_preprocessor, holdout_models, holdout_all_features
    )
    holdout_all_frame = train.loc[train_dates.ge(HOLDOUT_START)]
    holdout_all_rate_pred = np.maximum(0.01, holdout_all_rpm_pred) * pd.to_numeric(
        holdout_all_frame["distance"]
    ).to_numpy()
    holdout_all_actual = pd.to_numeric(holdout_all_frame["posted_rate"]).to_numpy()
    metrics = {
        "split": {
            "train_start": str(train_dates.min().date()),
            "train_end": "2025-08-31",
            "holdout_start": "2025-09-01",
            "holdout_end": "2025-10-31",
            "train_rows_before_filter": int(train_dates.lt(HOLDOUT_START).sum()),
            "train_rows_after_filter": int(fit_mask.sum()),
            "holdout_rows_before_filter": int(train_dates.ge(HOLDOUT_START).sum()),
            "holdout_rows_after_filter": int(holdout_mask.sum()),
        },
        "holdout_clean": regression_metrics(
            holdout_actual_rate, holdout_predicted_rate
        ),
        "holdout_all": regression_metrics(holdout_all_actual, holdout_all_rate_pred),
    }

    print(f"Refitting final ensemble on {int(eligible.sum()):,} clean development rows.", flush=True)
    final_preprocessor, final_models = fit_ensemble(
        train_features.loc[eligible], target_rpm.loc[eligible]
    )
    validation_features, _ = prepare_features(
        validation, market_fallback, weight_fallback
    )
    validation_rpm = predict_ensemble(final_preprocessor, final_models, validation_features)
    validation_rates = np.maximum(0.01, validation_rpm) * pd.to_numeric(
        validation["distance"]
    ).to_numpy()
    print(f"Predicting {len(validation):,} final validation loads.", flush=True)
    predictions = template[["load_id"]].copy()
    if predictions["load_id"].astype(str).tolist() != validation["load_id"].astype(str).tolist():
        raise ValueError("prediction template load_id order does not match validation.csv")
    predictions["predicted_rate"] = np.round(validation_rates, 2)
    predictions.to_csv(ROOT / "validation_predictions.csv", index=False)

    december_features = december.rename(
        columns={
            "pickup": "pickup",
            "delivery": "delivery",
            "distance": "distance",
            "equipment": "equipment",
            "weight": "weight",
            "date": "date",
        }
    ).copy()
    city_coordinates = pd.concat(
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
    city_coordinates = city_coordinates.dropna().groupby("city")[["lat", "lon"]].median()
    for place, lat, lon in [
        ("pickup", "pickup_lat", "pickup_lon"),
        ("delivery", "delivery_lat", "delivery_lon"),
    ]:
        coords = december_features[place].map(city_coordinates.to_dict("index"))
        if coords.isna().any():
            raise ValueError(f"coordinates unavailable for December {place}")
        december_features[lat] = coords.map(lambda item: item["lat"])
        december_features[lon] = coords.map(lambda item: item["lon"])

    validation_market = pd.to_numeric(validation["market_index"], errors="coerce")
    validation_dates = pd.to_datetime(validation["date"])
    daily_validation_market = validation_market.groupby(validation_dates).mean()
    december_features["market_index"] = pd.to_datetime(december_features["date"]).map(
        daily_validation_market
    )
    december_features["quote_signal"] = np.nan
    december_features, _ = prepare_features(
        december_features, market_fallback, weight_fallback
    )
    december_rpm = predict_ensemble(final_preprocessor, final_models, december_features)
    december["predicted_rate"] = np.round(
        np.maximum(0.01, december_rpm) * pd.to_numeric(december["distance"]).to_numpy(), 2
    )
    december.to_csv(DATA / "december_chart_inputs.csv", index=False)

    output = {"eda": eda, "metrics": metrics}
    (ROOT / "reports" / "assessment_metrics.json").write_text(
        json.dumps(output, indent=2), encoding="utf-8"
    )
    print(json.dumps(output, indent=2))
    print(f"Wrote {len(predictions)} validation predictions.")
    print(f"Wrote {len(december)} December predictions.")
    return output


if __name__ == "__main__":
    run()
