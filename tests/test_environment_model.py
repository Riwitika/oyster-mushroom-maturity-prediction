"""
Unit Tests for Environment-Only Oyster Mushroom Maturity Classification Pipeline.

Validates feature selection, absence of visual/temporal leakage, missing-value handling,
preprocessing consistency, model inference, probability validity, and prediction reproducibility.
"""

import os
import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.environment_dataset import (
    load_environment_splits,
    COMMON_ENVIRONMENTAL_FEATURES,
    EXCLUDED_FEATURES,
    LABEL_MAP,
    INV_LABEL_MAP,
    compute_frame_balanced_weights,
)
from src.models.environment_model import (
    get_candidate_models,
    evaluate_model,
)
from src.inference.environment_predictor import (
    EnvironmentMaturityPredictor,
    predict_environment,
)


class TestEnvironmentDataset(unittest.TestCase):
    """Test suite for environmental dataset loading and feature boundary."""

    def setUp(self):
        self.splits = load_environment_splits(project_root=PROJECT_ROOT)

    def test_split_counts_and_common_benchmark_population(self):
        self.assertEqual(len(self.splits["train"]), 5527)
        self.assertEqual(len(self.splits["validation"]), 894)
        self.assertEqual(len(self.splits["test"]), 1214)

    def test_feature_selection_integrity(self):
        """Verify exactly the 11 approved features are defined."""
        self.assertEqual(len(COMMON_ENVIRONMENTAL_FEATURES), 11)
        expected = [
            "air_temperature", "air_humidity", "substrate_temperature",
            "substrate_moisture_resistive", "vapor_pressure_deficit_kpa",
            "temp_roll_mean_15m", "temp_roll_std_15m", "hum_roll_mean_15m",
            "hum_roll_std_15m", "temp_roll_mean_60m", "hum_roll_mean_60m"
        ]
        self.assertEqual(COMMON_ENVIRONMENTAL_FEATURES, expected)

    def test_strict_feature_leakage_exclusion(self):
        """Verify that excluded features (CO2, TVOC, timestamps, IDs) are not in COMMON_ENVIRONMENTAL_FEATURES."""
        for feat in EXCLUDED_FEATURES:
            self.assertNotIn(feat, COMMON_ENVIRONMENTAL_FEATURES)

    def test_target_values_and_mapping(self):
        """Verify target is strictly binary 0 (Immature) and 1 (Mature)."""
        for s_name, df in self.splits.items():
            self.assertEqual(set(df["target"].unique()), {0, 1})
            self.assertEqual(LABEL_MAP["Immature"], 0)
            self.assertEqual(LABEL_MAP["Mature"], 1)

    def test_frame_balanced_sample_weights(self):
        df_train = self.splits["train"]
        weights = compute_frame_balanced_weights(df_train)
        self.assertEqual(len(weights), len(df_train))
        self.assertTrue(np.all(weights > 0.0))
        self.assertAlmostEqual(weights.sum(), len(df_train), places=3)


class TestEnvironmentModel(unittest.TestCase):
    """Test suite for tabular model definitions and evaluation."""

    def setUp(self):
        self.splits = load_environment_splits(project_root=PROJECT_ROOT)
        self.features = list(COMMON_ENVIRONMENTAL_FEATURES)
        self.X_train = self.splits["train"][self.features]
        self.y_train = self.splits["train"]["target"].values
        self.X_val = self.splits["validation"][self.features]
        self.y_val = self.splits["validation"]["target"].values

    def test_candidate_models_instantiation(self):
        models = get_candidate_models(seed=42)
        expected_keys = [
            "Majority Baseline", "Logistic Regression", "Random Forest",
            "Extra Trees", "HistGradientBoosting"
        ]
        for key in expected_keys:
            self.assertIn(key, models)

    def test_hist_gradient_boosting_handles_nans(self):
        """Verify HistGradientBoosting natively handles NaN values without crashing."""
        models = get_candidate_models(seed=42)
        hgb = models["HistGradientBoosting"]
        hgb.fit(self.X_train, self.y_train)

        # Create dummy input with NaNs
        X_nan = self.X_val.copy()
        X_nan.iloc[0, 0] = np.nan
        X_nan.iloc[0, 3] = np.nan
        probs = hgb.predict_proba(X_nan.iloc[:5])
        self.assertEqual(probs.shape, (5, 2))
        self.assertTrue(np.all(probs >= 0.0) and np.all(probs <= 1.0))
        np.testing.assert_allclose(np.sum(probs, axis=1), np.ones(5), atol=1e-5)

    def test_evaluation_metric_dictionary(self):
        models = get_candidate_models(seed=42)
        lr = models["Logistic Regression"]
        lr.fit(self.X_train, self.y_train)
        metrics = evaluate_model(lr, self.X_val, self.y_val)

        required_keys = [
            "accuracy", "balanced_accuracy", "macro_f1", "weighted_f1",
            "roc_auc", "pr_auc", "brier_score", "confusion_matrix"
        ]
        for k in required_keys:
            self.assertIn(k, metrics)
            self.assertIsInstance(metrics[k], (float, list))


class TestEnvironmentPredictor(unittest.TestCase):
    """Test suite for standalone environmental inference module."""

    def setUp(self):
        self.model_path = PROJECT_ROOT / "models" / "environment_model" / "best_environment_model.joblib"
        self.assertTrue(self.model_path.exists(), "Trained model checkpoint should exist.")
        self.predictor = EnvironmentMaturityPredictor(model_path=self.model_path)
        splits = load_environment_splits(project_root=PROJECT_ROOT)
        self.sample_row = splits["test"].iloc[0][COMMON_ENVIRONMENTAL_FEATURES].to_dict()

    def test_predict_environment_single_dict(self):
        result = self.predictor.predict_environment(self.sample_row)

        self.assertIn("predicted_class", result)
        self.assertIn(result["predicted_class"], ["Mature", "Immature"])
        self.assertGreaterEqual(result["mature_probability"], 0.0)
        self.assertLessEqual(result["mature_probability"], 1.0)
        self.assertGreaterEqual(result["immature_probability"], 0.0)
        self.assertLessEqual(result["immature_probability"], 1.0)
        self.assertAlmostEqual(result["mature_probability"] + result["immature_probability"], 1.0, places=4)
        self.assertGreaterEqual(result["confidence"], 0.5)
        self.assertLessEqual(result["confidence"], 1.0)

    def test_identical_input_identical_prediction(self):
        """Verify identical environmental readings strictly generate identical predictions."""
        res1 = self.predictor.predict_environment(self.sample_row)
        res2 = self.predictor.predict_environment(self.sample_row)

        self.assertEqual(res1["predicted_class"], res2["predicted_class"])
        self.assertEqual(res1["mature_probability"], res2["mature_probability"])
        self.assertEqual(res1["immature_probability"], res2["immature_probability"])
        self.assertEqual(res1["confidence"], res2["confidence"])

    def test_predict_environment_array_input(self):
        arr = [self.sample_row[f] for f in COMMON_ENVIRONMENTAL_FEATURES]
        result = self.predictor.predict_environment(arr)
        self.assertIn(result["predicted_class"], ["Mature", "Immature"])

    def test_predictor_missing_keys_raises_error(self):
        incomplete = self.sample_row.copy()
        del incomplete["air_temperature"]
        with self.assertRaises(ValueError):
            self.predictor.predict_environment(incomplete)

    def test_predict_batch(self):
        splits = load_environment_splits(project_root=PROJECT_ROOT)
        df_batch = splits["test"].iloc[:10][COMMON_ENVIRONMENTAL_FEATURES]
        results = self.predictor.predict_batch(df_batch)

        self.assertEqual(len(results), 10)
        for res in results:
            self.assertIn(res["predicted_class"], ["Mature", "Immature"])
            self.assertAlmostEqual(res["mature_probability"] + res["immature_probability"], 1.0, places=4)


if __name__ == "__main__":
    unittest.main()
