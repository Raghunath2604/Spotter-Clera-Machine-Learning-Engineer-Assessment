from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from modeling import LINEAR_FEATURES, TREE_FEATURES, clean_target_mask, prepare_features, us_federal_holidays
import score


class PipelineTests(unittest.TestCase):
    def test_clean_target_mask_filters_rpm_outliers(self) -> None:
        frame = pd.DataFrame(
            {
                "distance": [100.0, 200.0, 100.0, 100.0],
                "posted_rate": [124.0, 440.0, 400.0, 405.0],
            }
        )
        mask = clean_target_mask(frame)
        self.assertEqual(mask.tolist(), [False, True, True, False])

    def test_prepare_features_handles_negative_missing_and_cold_start(self) -> None:
        sample = pd.DataFrame(
            {
                "pickup": ["UnseenCityA", "UnseenCityB"],
                "delivery": ["UnseenCityC", "UnseenCityD"],
                "pickup_lat": [32.7, 36.8],
                "pickup_lon": [-117.1, -76.3],
                "delivery_lat": [35.2, 40.6],
                "delivery_lon": [-80.8, -75.5],
                "distance": [2400.0, 320.0],
                "equipment": ["Dry Van", "Reefer"],
                "weight": [-32000.0, np.nan],
                "date": ["2025-12-24", "2025-12-25"],
                "market_index": [np.nan, 1.04],
                "quote_signal": [2.05, 99.0],
            }
        )
        features, fallback = prepare_features(sample, market_fallback=1.00, weight_fallback=31500.0)
        self.assertAlmostEqual(fallback, 1.00)
        self.assertEqual(features["weight_was_negative"].tolist(), [1.0, 0.0])
        self.assertEqual(features["weight_was_missing"].tolist(), [0.0, 1.0])
        self.assertEqual(features["weight_k"].tolist(), [32.0, 31.5])
        self.assertEqual(features["market_index_was_missing"].tolist(), [1.0, 0.0])
        self.assertEqual(features["market_index"].tolist(), [1.00, 1.04])
        self.assertTrue(set(LINEAR_FEATURES).issubset(features.columns))
        self.assertTrue(set(TREE_FEATURES).issubset(features.columns))
        self.assertNotIn("quote_signal", features.columns)
        self.assertNotIn("t_year", TREE_FEATURES)
        self.assertFalse(features.isna().any().any())

    def test_us_federal_holidays_contains_christmas_and_thanksgiving(self) -> None:
        holidays = us_federal_holidays(2025)
        self.assertIn(pd.Timestamp("2025-11-27").date(), holidays)
        self.assertIn(pd.Timestamp("2025-12-25").date(), holidays)

    def test_submission_outputs_pass_official_scorer_checks(self) -> None:
        preds = pd.read_csv(ROOT / "validation_predictions.csv")
        dec = pd.read_csv(ROOT / "data" / "december_chart_inputs.csv")
        score.validate_predictions(preds)
        validated_dec = score.validate_december(dec)
        self.assertEqual(len(validated_dec), 31)


if __name__ == "__main__":
    unittest.main()
