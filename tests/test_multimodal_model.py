"""
Unit Tests for Multimodal Oyster Mushroom Maturity Classification Pipeline.

Validates dual-input dataset loading, environmental preprocessor fitting,
multimodal architecture forward pass, probability validity, unfreezing logic,
and standalone multimodal predictor interface.
"""

import os
import sys
import unittest
from pathlib import Path
import numpy as np
import tensorflow as tf

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
os.environ["KERAS_HOME"] = str(PROJECT_ROOT / ".keras")
os.environ["MPLCONFIGDIR"] = str(PROJECT_ROOT / ".cache" / "matplotlib")

import keras
from src.models.multimodal_dataset import (
    load_multimodal_splits,
    fit_environmental_preprocessor,
    create_multimodal_dataset,
)
from src.models.multimodal_model import (
    build_multimodal_model,
    unfreeze_multimodal_backbone,
    compile_multimodal_model,
)
from src.inference.multimodal_predictor import (
    MultimodalMaturityPredictor,
    predict_multimodal,
)
from src.models.environment_dataset import COMMON_ENVIRONMENTAL_FEATURES


class TestMultimodalDataset(unittest.TestCase):
    """Test suite for multimodal data loader and tf.data pipeline."""

    @classmethod
    def setUpClass(cls):
        cls.splits = load_multimodal_splits(project_root=PROJECT_ROOT)
        cls.prep = fit_environmental_preprocessor(cls.splits["train"])

    def test_split_counts_and_benchmark_consistency(self):
        self.assertEqual(len(self.splits["train"]), 5527)
        self.assertEqual(len(self.splits["validation"]), 894)
        self.assertEqual(len(self.splits["test"]), 1214)

    def test_columns_and_features_presence(self):
        df_train = self.splits["train"]
        self.assertIn("image_path", df_train.columns)
        self.assertIn("target", df_train.columns)
        for feat in COMMON_ENVIRONMENTAL_FEATURES:
            self.assertIn(feat, df_train.columns)

    def test_preprocessor_training_fit(self):
        train_env = self.prep.transform(self.splits["train"][COMMON_ENVIRONMENTAL_FEATURES])
        self.assertEqual(train_env.shape, (5527, 11))
        # Mean should be close to 0 and std close to 1 on training data
        np.testing.assert_allclose(np.nanmean(train_env, axis=0), np.zeros(11), atol=1e-1)

    def test_multimodal_tf_dataset_batch_shapes(self):
        df_sample = self.splits["validation"].head(8)
        ds = create_multimodal_dataset(df_sample, self.prep, batch_size=4, is_training=False)

        batch_count = 0
        for batch_inputs, batch_labels in ds:
            batch_count += 1
            self.assertIn("image_input", batch_inputs)
            self.assertIn("environment_input", batch_inputs)
            self.assertEqual(batch_inputs["image_input"].shape, (4, 224, 224, 3))
            self.assertEqual(batch_inputs["environment_input"].shape, (4, 11))
            self.assertEqual(batch_labels.shape, (4, 2))
            row_sums = tf.reduce_sum(batch_labels, axis=1).numpy()
            np.testing.assert_allclose(row_sums, np.ones(4), atol=1e-5)

        self.assertEqual(batch_count, 2)


class TestMultimodalModel(unittest.TestCase):
    """Test suite for dual-branch architecture and unfreezing."""

    def test_model_build_and_forward_pass(self):
        model = build_multimodal_model(freeze_backbone=True)
        self.assertEqual(model.name, "Multimodal_OysterMushroom_Classifier")

        dummy_img = tf.random.uniform(shape=(2, 224, 224, 3), minval=0.0, maxval=255.0)
        dummy_env = tf.random.normal(shape=(2, 11))

        inputs = {"image_input": dummy_img, "environment_input": dummy_env}
        probs = model(inputs, training=False).numpy()

        self.assertEqual(probs.shape, (2, 2))
        self.assertTrue(np.all(probs >= 0.0) and np.all(probs <= 1.0))
        np.testing.assert_allclose(np.sum(probs, axis=1), np.ones(2), atol=1e-5)

    def test_unfreeze_multimodal_backbone(self):
        model = build_multimodal_model(freeze_backbone=True)
        initial_trainable = len(model.trainable_weights)
        model = unfreeze_multimodal_backbone(model, unfreeze_layers=30)
        post_unfreeze = len(model.trainable_weights)
        self.assertGreater(post_unfreeze, initial_trainable)

    def test_compile_multimodal_model(self):
        model = build_multimodal_model()
        compiled = compile_multimodal_model(model, learning_rate=1e-3)
        self.assertIsNotNone(compiled.optimizer)
        self.assertIsNotNone(compiled.loss)


class TestMultimodalPredictor(unittest.TestCase):
    """Test suite for standalone multimodal inference."""

    def setUp(self):
        self.model_path = PROJECT_ROOT / "models" / "multimodal_model" / "best_multimodal_model.keras"
        self.prep_path = PROJECT_ROOT / "models" / "multimodal_model" / "env_preprocessor.joblib"
        if not self.model_path.exists() or not self.prep_path.exists():
            self.skipTest("Multimodal model checkpoint or preprocessor not yet created.")

        self.predictor = MultimodalMaturityPredictor(
            model_path=self.model_path,
            preprocessor_path=self.prep_path,
        )
        splits = load_multimodal_splits(project_root=PROJECT_ROOT)
        self.sample_row = splits["test"].iloc[0]
        self.sample_img = self.sample_row["image_path"]
        self.sample_env = {f: float(self.sample_row[f]) for f in COMMON_ENVIRONMENTAL_FEATURES}

    def test_predict_multimodal_single_sample(self):
        result = self.predictor.predict_multimodal(self.sample_img, self.sample_env)

        self.assertIn("predicted_class", result)
        self.assertIn(result["predicted_class"], ["Mature", "Immature"])
        self.assertGreaterEqual(result["mature_probability"], 0.0)
        self.assertLessEqual(result["mature_probability"], 1.0)
        self.assertGreaterEqual(result["immature_probability"], 0.0)
        self.assertLessEqual(result["immature_probability"], 1.0)
        self.assertAlmostEqual(result["mature_probability"] + result["immature_probability"], 1.0, places=4)
        self.assertGreaterEqual(result["confidence"], 0.5)
        self.assertEqual(result["image_path"], self.sample_img)

    def test_missing_image_file_raises_error(self):
        with self.assertRaises(FileNotFoundError):
            self.predictor.predict_multimodal("non_existent_mushroom.jpg", self.sample_env)

    def test_missing_env_feature_raises_error(self):
        incomplete = self.sample_env.copy()
        del incomplete["air_temperature"]
        with self.assertRaises(ValueError):
            self.predictor.predict_multimodal(self.sample_img, incomplete)


if __name__ == "__main__":
    unittest.main()
