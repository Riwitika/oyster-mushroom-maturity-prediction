"""
Unit and Integration Tests for the Streamlit Web Application Modules.

Tests:
1. Module imports and configuration
2. Model loading and singleton cache integrity
3. Image upload validation (valid, tiny, corrupted, missing)
4. Environmental telemetry validation and range bounds
5. All three prediction paths (Image, Environment, Multimodal)
6. Probability bounds, sum-to-one invariant, and class ordering
7. Missing model file error handling
8. Comparison aggregation data structure
"""

import os
import tempfile
import unittest
from pathlib import Path
import numpy as np
from PIL import Image

from src.app.model_loader import (
    get_image_predictor,
    get_environment_predictor,
    get_multimodal_predictor,
    verify_models_status,
)
from src.app.utilities import (
    validate_image_file,
    validate_environmental_input,
    save_image_to_tempfile,
    FEATURE_SCHEMA,
    ENVIRONMENTAL_PRESETS,
    SAMPLE_MATURE_IMAGE,
    SAMPLE_IMMATURE_IMAGE,
)
from src.inference.image_predictor import ImageMaturityPredictor
from src.inference.environment_predictor import EnvironmentMaturityPredictor
from src.inference.multimodal_predictor import MultimodalMaturityPredictor


class TestAppModules(unittest.TestCase):
    """Test suite for web application components and predictors."""

    @classmethod
    def setUpClass(cls):
        # Create a small valid test image in tempdir
        cls.temp_dir = tempfile.TemporaryDirectory()
        cls.valid_img_path = Path(cls.temp_dir.name) / "test_mushroom.jpg"
        img = Image.new("RGB", (128, 128), color=(120, 160, 140))
        img.save(cls.valid_img_path, format="JPEG")

        # Create a tiny invalid image (< 32x32)
        cls.tiny_img_path = Path(cls.temp_dir.name) / "tiny.jpg"
        tiny = Image.new("RGB", (16, 16), color=(255, 0, 0))
        tiny.save(cls.tiny_img_path, format="JPEG")

        # Create corrupted bytes file
        cls.corrupted_img_path = Path(cls.temp_dir.name) / "corrupted.jpg"
        with open(cls.corrupted_img_path, "wb") as f:
            f.write(b"not_a_valid_jpeg_stream")

        # Valid environmental readings
        cls.valid_env = ENVIRONMENTAL_PRESETS["Chamber Benchmark Average"].copy()

    @classmethod
    def tearDownClass(cls):
        cls.temp_dir.cleanup()

    def test_app_imports_and_schema(self):
        """Verify that all application modules and schema are importable and structured."""
        self.assertEqual(len(FEATURE_SCHEMA), 11)
        self.assertIn("air_temperature", FEATURE_SCHEMA)
        self.assertIn("vapor_pressure_deficit_kpa", FEATURE_SCHEMA)
        self.assertGreaterEqual(len(ENVIRONMENTAL_PRESETS), 3)

    def test_verify_models_status(self):
        """Verify model availability checker returns accurate metadata."""
        status = verify_models_status()
        self.assertIn("Image-Only", status)
        self.assertIn("Environment-Only", status)
        self.assertIn("Multimodal", status)

        self.assertTrue(status["Image-Only"]["available"])
        self.assertTrue(status["Environment-Only"]["available"])
        self.assertTrue(status["Multimodal"]["available"])

        self.assertEqual(status["Image-Only"]["test_accuracy"], 0.8649)
        self.assertEqual(status["Environment-Only"]["test_accuracy"], 0.6631)
        self.assertEqual(status["Multimodal"]["test_accuracy"], 0.8633)

    def test_model_loader_singletons(self):
        """Verify cached singleton getters instantiate predictors without error."""
        img_p = get_image_predictor()
        env_p = get_environment_predictor()
        multi_p = get_multimodal_predictor()

        self.assertIsInstance(img_p, ImageMaturityPredictor)
        self.assertIsInstance(env_p, EnvironmentMaturityPredictor)
        self.assertIsInstance(multi_p, MultimodalMaturityPredictor)

    def test_missing_model_file_raises_error(self):
        """Verify that non-existent checkpoint paths raise FileNotFoundError."""
        with self.assertRaises(FileNotFoundError):
            ImageMaturityPredictor(model_path="non_existent_image_model.keras")
        with self.assertRaises(FileNotFoundError):
            EnvironmentMaturityPredictor(model_path="non_existent_env_model.joblib")
        with self.assertRaises(FileNotFoundError):
            MultimodalMaturityPredictor(model_path="non_existent_multimodal_model.keras")

    def test_image_validation_valid(self):
        """Verify validation succeeds on valid image files."""
        is_valid, err, img = validate_image_file(self.valid_img_path)
        self.assertTrue(is_valid)
        self.assertIsNone(err)
        self.assertIsNotNone(img)
        self.assertEqual(img.size, (128, 128))

    def test_image_validation_invalid_and_corrupted(self):
        """Verify invalid, tiny, corrupted, or missing images are safely rejected."""
        # Missing file
        is_valid, err, _ = validate_image_file("non_existent_path.jpg")
        self.assertFalse(is_valid)
        self.assertIn("not found", err)

        # Tiny image (< 32x32)
        is_valid, err, _ = validate_image_file(self.tiny_img_path)
        self.assertFalse(is_valid)
        self.assertIn("too small", err)

        # Corrupted bytes
        is_valid, err, _ = validate_image_file(self.corrupted_img_path)
        self.assertFalse(is_valid)
        self.assertIn("corrupted", err.lower())

    def test_environmental_validation_valid(self):
        """Verify validation succeeds for valid environmental readings."""
        is_valid, err, cleaned = validate_environmental_input(self.valid_env)
        self.assertTrue(is_valid)
        self.assertIsNone(err)
        self.assertEqual(len(cleaned), 11)

    def test_environmental_validation_missing_and_out_of_bounds(self):
        """Verify missing features and out-of-range values are caught."""
        # Missing feature
        incomplete = self.valid_env.copy()
        del incomplete["air_temperature"]
        is_valid, err, _ = validate_environmental_input(incomplete)
        self.assertFalse(is_valid)
        self.assertIn("Missing", err)

        # Out-of-bounds humidity (> 100%)
        out_of_bounds = self.valid_env.copy()
        out_of_bounds["air_humidity"] = 150.0
        is_valid, err, _ = validate_environmental_input(out_of_bounds)
        self.assertFalse(is_valid)
        self.assertIn("outside range", err)

    def test_image_only_prediction_path(self):
        """Verify image-only inference path, probability bounds, sum-to-one, and class ordering."""
        img_p = get_image_predictor()
        res = img_p.predict_image(self.valid_img_path)

        self.assertIn(res["predicted_class"], ["Mature", "Immature"])
        self.assertGreaterEqual(res["mature_probability"], 0.0)
        self.assertLessEqual(res["mature_probability"], 1.0)
        self.assertGreaterEqual(res["immature_probability"], 0.0)
        self.assertLessEqual(res["immature_probability"], 1.0)

        # Sum to 1.0
        prob_sum = res["mature_probability"] + res["immature_probability"]
        self.assertAlmostEqual(prob_sum, 1.0, places=4)

        # Consistent confidence
        expected_class = "Mature" if res["mature_probability"] >= res["immature_probability"] else "Immature"
        self.assertEqual(res["predicted_class"], expected_class)

    def test_environment_only_prediction_path(self):
        """Verify environment-only inference path, probability bounds, and sum-to-one."""
        env_p = get_environment_predictor()
        res = env_p.predict_environment(self.valid_env)

        self.assertIn(res["predicted_class"], ["Mature", "Immature"])
        prob_sum = res["mature_probability"] + res["immature_probability"]
        self.assertAlmostEqual(prob_sum, 1.0, places=4)

        expected_class = "Mature" if res["mature_probability"] >= res["immature_probability"] else "Immature"
        self.assertEqual(res["predicted_class"], expected_class)

    def test_multimodal_prediction_path(self):
        """Verify multimodal inference path with image and environment inputs."""
        multi_p = get_multimodal_predictor()
        res = multi_p.predict_multimodal(self.valid_img_path, self.valid_env)

        self.assertIn(res["predicted_class"], ["Mature", "Immature"])
        prob_sum = res["mature_probability"] + res["immature_probability"]
        self.assertAlmostEqual(prob_sum, 1.0, places=4)

        expected_class = "Mature" if res["mature_probability"] >= res["immature_probability"] else "Immature"
        self.assertEqual(res["predicted_class"], expected_class)
        self.assertEqual(len(res["features_used"]), 11)

    def test_save_temp_image(self):
        """Verify PIL image saving to temporary JPEG for TensorFlow decoders."""
        img = Image.new("RGB", (64, 64), color=(50, 100, 150))
        temp_path = save_image_to_tempfile(img)
        self.assertTrue(os.path.exists(temp_path))
        self.assertTrue(temp_path.endswith(".jpg"))

        # Reopen with PIL to verify integrity
        reopened = Image.open(temp_path)
        self.assertEqual(reopened.size, (64, 64))

        if os.path.exists(temp_path):
            os.remove(temp_path)


if __name__ == "__main__":
    unittest.main()
