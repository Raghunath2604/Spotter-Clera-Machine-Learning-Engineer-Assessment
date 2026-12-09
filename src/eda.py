from __future__ import annotations

import pandas as pd

from modeling import clean_target_mask


def summarize_data(train: pd.DataFrame, validation: pd.DataFrame) -> dict:
    """Compute EDA, data-quality counts, cold-start cities, and quote_signal drift."""
    target_rpm = pd.to_numeric(train["posted_rate"], errors="coerce") / pd.to_numeric(
        train["distance"], errors="coerce"
    )
    train_dates = pd.to_datetime(train["date"])
    validation_dates = pd.to_datetime(validation["date"])

    monthly = train.assign(
        month=train_dates.dt.to_period("M").astype(str),
        rpm=target_rpm,
    ).groupby("month")
    quote_drift = {}
    for month, rows in monthly:
        quote_drift[month] = {
            "rows": int(len(rows)),
            "quote_signal_correlation_with_rpm": float(rows["quote_signal"].corr(rows["rpm"])),
            "quote_signal_mean": float(rows["quote_signal"].mean()),
            "quote_signal_std": float(rows["quote_signal"].std()),
        }

    val_quote = {}
    for month, rows in validation.assign(
        month=validation_dates.dt.to_period("M").astype(str)
    ).groupby("month"):
        val_quote[month] = {
            "rows": int(len(rows)),
            "quote_signal_mean": float(rows["quote_signal"].mean()),
            "quote_signal_std": float(rows["quote_signal"].std()),
        }

    train_pickups = set(train["pickup"].dropna().astype(str))
    train_deliveries = set(train["delivery"].dropna().astype(str))
    pickup_cold = sorted(set(validation["pickup"].dropna().astype(str)) - train_pickups)
    delivery_cold = sorted(set(validation["delivery"].dropna().astype(str)) - train_deliveries)

    return {
        "train_rows": int(len(train)),
        "validation_rows": int(len(validation)),
        "train_date_min": str(train_dates.min().date()),
        "train_date_max": str(train_dates.max().date()),
        "validation_date_min": str(validation_dates.min().date()),
        "validation_date_max": str(validation_dates.max().date()),
        "negative_weights_train": int(pd.to_numeric(train["weight"], errors="coerce").lt(0).sum()),
        "negative_weights_validation": int(
            pd.to_numeric(validation["weight"], errors="coerce").lt(0).sum()
        ),
        "missing_weights_train": int(pd.to_numeric(train["weight"], errors="coerce").isna().sum()),
        "missing_weights_validation": int(
            pd.to_numeric(validation["weight"], errors="coerce").isna().sum()
        ),
        "missing_market_train": int(
            pd.to_numeric(train["market_index"], errors="coerce").isna().sum()
        ),
        "missing_market_validation": int(
            pd.to_numeric(validation["market_index"], errors="coerce").isna().sum()
        ),
        "rpm_below_1_30_train": int(target_rpm.lt(1.30).sum()),
        "rpm_below_1_25_train": int(target_rpm.lt(1.25).sum()),
        "rpm_above_3_80_train": int(target_rpm.gt(3.80).sum()),
        "rpm_above_4_train": int(target_rpm.gt(4.0).sum()),
        "rpm_min_train": float(target_rpm.min()),
        "rpm_max_train": float(target_rpm.max()),
        "target_clean_count": int(clean_target_mask(train).sum()),
        "pickup_cold_start_cities": pickup_cold,
        "delivery_cold_start_cities": delivery_cold,
        "quote_signal_monthly": quote_drift,
        "quote_signal_validation_monthly": val_quote,
    }
