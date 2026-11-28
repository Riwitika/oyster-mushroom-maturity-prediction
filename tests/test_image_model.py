"""
Unit Tests for Image-Only Oyster Mushroom Maturity Classification Pipeline.

Validates dataset loading, data augmentation, MobileNetV3 model architecture,
freeze/unfreeze logic, forward pass shapes, probability constraints, and predictor interface.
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
from src.models.image_dataset import (
    load_split_dataframe,
    create_image_dataset,
    compute_class_weights,
    LABEL_MAP,
    INV_LABEL_MAP,
)
from src.models.image_model import (
    build_mobilenetv3_model,
    unfreeze_top_layers,
    compile_model,
)
from src.inference.image_predictor import ImageMaturityPredictor, predict_image


class TestImageDataset(unittest.TestCase):
    """Test suite for dataset loader and tf.data pipeline."""

    def test_load_split_dataframe_counts(self):
        df_train = load_split_dataframe("train")
        df_val = load_split_dataframe("validation")
        df_test = load_split_dataframe("test")

        self.assertEqual(len(df_train), 5527, f"Expected 5,527 train crops, got {len(df_train)}")
        self.assertEqual(len(df_val), 894, f"Expected 894 validation crops, got {len(df_val)}")
        self.assertEqual(len(df_test), 1214, f"Expected 1,214 test crops, got {len(df_test)}")

    def test_split_columns_and_cleanliness(self):
        df_train = load_split_dataframe("train")
        required_cols = ["crop_id", "maturity_label", "parent_image_id", "cultivation_cycle", "image_path", "label_idx"]
        for col in required_cols:
            self.assertIn(col, df_train.columns, f"Missing column {col}")

        self.assertFalse(df_train["image_path"].isna().any(), "Found NaN in image_path")
        self.assertFalse(df_train["label_idx"].isna().any(), "Found NaN in label_idx")
        self.assertEqual(set(df_train["label_idx"].unique()), {0, 1}, "Labels must be strictly 0 and 1")

    def test_image_existence_on_disk(self):
        df_sample = load_split_dataframe("train").head(50)
        for path in df_sample["image_path"]:
            self.assertTrue(os.path.exists(path), f"Image file does not exist: {path}")

    def test_class_weights_computation(self):
        df_train = load_split_dataframe("train")
        weights = compute_class_weights(df_train)
        self.assertIn(0, weights)
        self.assertIn(1, weights)
        self.assertLess(weights[0], 1.0)
        self.assertGreater(weights[1], 1.0)
        self.assertAlmostEqual(weights[0], 0.8364, delta=0.01)
        self.assertAlmostEqual(weights[1], 1.2431, delta=0.01)

    def test_tf_dataset_pipeline_shapes(self):
        df_sample = load_split_dataframe("validation").head(16)
        ds = create_image_dataset(df_sample, batch_size=8, img_height=224, img_width=224, is_training=False)

        batch_count = 0
        for img_batch, lbl_batch in ds:
            batch_count += 1
            self.assertEqual(img_batch.shape, (8, 224, 224, 3))
            self.assertEqual(lbl_batch.shape, (8, 2))
            self.assertEqual(img_batch.dtype, tf.float32)
            row_sums = tf.reduce_sum(lbl_batch, axis=1).numpy()
            np.testing.assert_allclose(row_sums, np.ones(8), atol=1e-5)

        self.assertEqual(batch_count, 2)


class TestImageModel(unittest.TestCase):
    """Test suite for MobileNetV3 model architecture and compilation."""

    def test_model_build_and_frozen_weights(self):
        model = build_mobilenetv3_model(
            input_shape=(224, 224, 3),
            num_classes=2,
            dropout_rate=0.2,
            freeze_backbone=True,
        )
        self.assertEqual(model.name, "OysterMushroom_MobileNetV3Small")
        self.assertEqual(len(model.trainable_weights), 4, f"Expected 4 trainable tensors in head, got {len(model.trainable_weights)}")

    def test_model_forward_pass_and_probabilities(self):
        model = build_mobilenetv3_model(
            input_shape=(224, 224, 3),
            num_classes=2,
            freeze_backbone=True,
        )
        dummy_input = tf.random.uniform(shape=(3, 224, 224, 3), minval=0.0, maxval=255.0)
        outputs = model(dummy_input, training=False).numpy()

        self.assertEqual(outputs.shape, (3, 2))
        self.assertTrue(np.all(outputs >= 0.0) and np.all(outputs <= 1.0))
        np.testing.assert_allclose(np.sum(outputs, axis=1), np.ones(3), atol=1e-5)

    def test_unfreeze_top_layers(self):
        model = build_mobilenetv3_model(freeze_backbone=True)
        initial_trainable = len(model.trainable_weights)
        model = unfreeze_top_layers(model, unfreeze_layers=30)
        post_unfreeze_trainable = len(model.trainable_weights)

        self.assertGreater(post_unfreeze_trainable, initial_trainable)
        self.assertEqual(post_unfreeze_trainable, 18)

    def test_compile_model(self):
        model = build_mobilenetv3_model()
        compiled = compile_model(model, learning_rate=1e-3)
        self.assertIsNotNone(compiled.optimizer)
        self.assertIsNotNone(compiled.loss)


class TestPredictor(unittest.TestCase):
    """Test suite for ImageMaturityPredictor inference module."""

    def test_predictor_missing_file_raises_error(self):
        with self.assertRaises(FileNotFoundError):
            _ = ImageMaturityPredictor(model_path="models/image_model/non_existent.keras")

    def test_predictor_inference_with_trained_checkpoint(self):
        model_path = PROJECT_ROOT / "models" / "image_model" / "best_image_model.keras"
        self.assertTrue(model_path.exists(), "Trained model checkpoint should exist.")

        predictor = ImageMaturityPredictor(model_path=model_path)
        df_test = load_split_dataframe("test")
        sample_path = df_test.iloc[0]["image_path"]

        result = predictor.predict_image(sample_path)
        self.assertIn("predicted_class", result)
        self.assertIn(result["predicted_class"], ["Mature", "Immature"])
        self.assertGreaterEqual(result["mature_probability"], 0.0)
        self.assertLessEqual(result["mature_probability"], 1.0)
        self.assertGreaterEqual(result["immature_probability"], 0.0)
        self.assertLessEqual(result["immature_probability"], 1.0)
        self.assertAlmostEqual(result["mature_probability"] + result["immature_probability"], 1.0, delta=1e-4)
        self.assertGreaterEqual(result["confidence"], 0.5)
        self.assertLessEqual(result["confidence"], 1.0)
        self.assertEqual(result["image_path"], sample_path)

    def test_predictor_batch_inference(self):
        model_path = PROJECT_ROOT / "models" / "image_model" / "best_image_model.keras"
        predictor = ImageMaturityPredictor(model_path=model_path)
        df_test = load_split_dataframe("test")
        sample_paths = df_test.iloc[:5]["image_path"].tolist()

        batch_results = predictor.predict_batch(sample_paths, batch_size=2)
        self.assertEqual(len(batch_results), 5)
        for res in batch_results:
            self.assertIn(res["predicted_class"], ["Mature", "Immature"])
            self.assertAlmostEqual(res["mature_probability"] + res["immature_probability"], 1.0, delta=1e-4)


if __name__ == "__main__":
    unittest.main()
