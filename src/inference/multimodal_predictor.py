"""
Inference Module for Multimodal Oyster Mushroom Maturity Prediction.

Performs synchronized visual and microclimatic inference using the trained
Multimodal Classifier (MobileNetV3 + Environmental MLP).
"""

import os
from pathlib import Path
from typing import Dict, Any, List, Union, Optional
import numpy as np
import pandas as pd
import tensorflow as tf
import keras
import joblib

from src.models.environment_dataset import COMMON_ENVIRONMENTAL_FEATURES

DEFAULT_MODEL_PATH = (
    Path(__file__).resolve().parent.parent.parent
    / "models"
    / "multimodal_model"
    / "best_multimodal_model.keras"
)
DEFAULT_PREPROCESSOR_PATH = (
    Path(__file__).resolve().parent.parent.parent
    / "models"
    / "multimodal_model"
    / "env_preprocessor.joblib"
)


class MultimodalMaturityPredictor:
    """Standalone inference engine for multimodal maturity prediction."""

    def __init__(
        self,
        model_path: Optional[Union[str, Path]] = None,
        preprocessor_path: Optional[Union[str, Path]] = None,
    ):
        if model_path is None:
            model_path = DEFAULT_MODEL_PATH
        if preprocessor_path is None:
            preprocessor_path = DEFAULT_PREPROCESSOR_PATH

        self.model_path = Path(model_path)
        self.preprocessor_path = Path(preprocessor_path)

        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Trained multimodal model checkpoint not found at {self.model_path}. "
                f"Please run model training first: python3 -m src.training.train_multimodal"
            )
        if not self.preprocessor_path.exists():
            raise FileNotFoundError(
                f"Environmental preprocessor not found at {self.preprocessor_path}. "
                f"Please run model training first: python3 -m src.training.train_multimodal"
            )

        self.model = keras.models.load_model(str(self.model_path))
        self.preprocessor = joblib.load(str(self.preprocessor_path))
        self.feature_names = list(COMMON_ENVIRONMENTAL_FEATURES)
        self.classes = ["Immature", "Mature"]

    def preprocess_image(self, image_path: Union[str, Path], img_height: int = 224, img_width: int = 224) -> tf.Tensor:
        """Load and preprocess a single mushroom crop image."""
        path_str = str(image_path)
        if not os.path.exists(path_str):
            raise FileNotFoundError(f"Image file does not exist: {path_str}")

        raw = tf.io.read_file(path_str)
        image = tf.io.decode_jpeg(raw, channels=3)
        image = tf.image.resize(image, [img_height, img_width])
        image = tf.cast(image, tf.float32)
        return image

    def preprocess_environment(
        self,
        environment_readings: Union[Dict[str, float], List[float], np.ndarray, pd.Series, pd.DataFrame],
    ) -> np.ndarray:
        """Validate, order, and normalize environmental readings."""
        if isinstance(environment_readings, dict):
            missing = [f for f in self.feature_names if f not in environment_readings]
            if missing:
                raise ValueError(f"Missing required environmental features in input dictionary: {missing}")
            df = pd.DataFrame([{f: environment_readings[f] for f in self.feature_names}])
        elif isinstance(environment_readings, (list, tuple, np.ndarray)):
            arr = np.asarray(environment_readings)
            if arr.ndim == 1:
                if len(arr) != len(self.feature_names):
                    raise ValueError(f"Expected {len(self.feature_names)} features, got {len(arr)}.")
                df = pd.DataFrame([arr], columns=self.feature_names)
            elif arr.ndim == 2:
                df = pd.DataFrame(arr, columns=self.feature_names)
            else:
                raise ValueError(f"Array must be 1D or 2D, got shape {arr.shape}")
        elif isinstance(environment_readings, pd.Series):
            df = pd.DataFrame([environment_readings[self.feature_names].values], columns=self.feature_names)
        elif isinstance(environment_readings, pd.DataFrame):
            df = environment_readings[self.feature_names].copy()
        else:
            raise TypeError(f"Unsupported environment input type: {type(environment_readings)}")

        transformed = self.preprocessor.transform(df).astype(np.float32)
        return transformed

    def predict_multimodal(
        self,
        image_path: Union[str, Path],
        environment_readings: Union[Dict[str, float], List[float], np.ndarray, pd.Series, pd.DataFrame],
    ) -> Dict[str, Any]:
        """
        Predict maturity for a mushroom crop with associated environmental telemetry.

        Args:
            image_path: File path to the mushroom crop image.
            environment_readings: Telemetry readings (dict, list, or DataFrame).

        Returns:
            Dictionary with predicted_class, mature_probability, immature_probability, confidence.
        """
        img_tensor = self.preprocess_image(image_path)
        img_batch = tf.expand_dims(img_tensor, axis=0)

        env_norm = self.preprocess_environment(environment_readings)
        env_batch = tf.convert_to_tensor(env_norm, dtype=tf.float32)

        inputs = {"image_input": img_batch, "environment_input": env_batch}
        probs = self.model(inputs, training=False).numpy()[0]

        immature_prob = float(probs[0])
        mature_prob = float(probs[1])

        predicted_idx = int(np.argmax(probs))
        predicted_class = self.classes[predicted_idx]
        confidence = float(probs[predicted_idx])

        return {
            "predicted_class": predicted_class,
            "mature_probability": mature_prob,
            "immature_probability": immature_prob,
            "confidence": confidence,
            "image_path": str(image_path),
            "features_used": self.feature_names,
        }


def predict_multimodal(
    image_path: Union[str, Path],
    environment_readings: Union[Dict[str, float], List[float], np.ndarray, pd.Series, pd.DataFrame],
    model_path: Optional[Union[str, Path]] = None,
    preprocessor_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Convenience functional interface for multimodal inference."""
    predictor = MultimodalMaturityPredictor(model_path=model_path, preprocessor_path=preprocessor_path)
    return predictor.predict_multimodal(image_path, environment_readings)
