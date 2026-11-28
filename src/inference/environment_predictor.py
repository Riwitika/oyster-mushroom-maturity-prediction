"""
Inference Module for Environment-Only Oyster Mushroom Maturity Prediction.

Performs standalone inference from environmental sensor measurements alone.
Does NOT accept, require, or use images, image paths, bounding boxes,
parent frame IDs, crop IDs, or timestamps.
"""

from pathlib import Path
from typing import Dict, Any, List, Union, Optional
import numpy as np
import pandas as pd
import joblib

from src.models.environment_dataset import (
    COMMON_ENVIRONMENTAL_FEATURES,
    LABEL_MAP,
    INV_LABEL_MAP,
)

DEFAULT_MODEL_PATH = (
    Path(__file__).resolve().parent.parent.parent
    / "models"
    / "environment_model"
    / "best_environment_model.joblib"
)


class EnvironmentMaturityPredictor:
    """Standalone inference engine for environment-only maturity classification."""

    def __init__(self, model_path: Optional[Union[str, Path]] = None):
        if model_path is None:
            model_path = DEFAULT_MODEL_PATH
        self.model_path = Path(model_path)

        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Trained environmental model checkpoint not found at {self.model_path}. "
                f"Please run model training first: python3 -m src.training.train_environment"
            )

        self.model = joblib.load(str(self.model_path))
        self.feature_names = list(COMMON_ENVIRONMENTAL_FEATURES)
        self.classes = ["Immature", "Mature"]

    def _format_input(
        self,
        environment_readings: Union[Dict[str, float], List[float], np.ndarray, pd.DataFrame, pd.Series],
    ) -> pd.DataFrame:
        """Convert input readings into a validated, ordered pandas DataFrame."""
        if isinstance(environment_readings, dict):
            # Check for missing features
            missing = [f for f in self.feature_names if f not in environment_readings]
            if missing:
                raise ValueError(f"Missing required environmental features in input dictionary: {missing}")
            ordered_vals = {f: [environment_readings[f]] for f in self.feature_names}
            return pd.DataFrame(ordered_vals)

        elif isinstance(environment_readings, (list, tuple, np.ndarray)):
            arr = np.asarray(environment_readings)
            if arr.ndim == 1:
                if len(arr) != len(self.feature_names):
                    raise ValueError(
                        f"Expected {len(self.feature_names)} features, got {len(arr)}. "
                        f"Expected order: {self.feature_names}"
                    )
                return pd.DataFrame([arr], columns=self.feature_names)
            elif arr.ndim == 2:
                if arr.shape[1] != len(self.feature_names):
                    raise ValueError(
                        f"Expected {len(self.feature_names)} columns, got {arr.shape[1]}. "
                        f"Expected order: {self.feature_names}"
                    )
                return pd.DataFrame(arr, columns=self.feature_names)
            else:
                raise ValueError(f"Array must be 1D or 2D, got shape {arr.shape}")

        elif isinstance(environment_readings, pd.Series):
            missing = [f for f in self.feature_names if f not in environment_readings.index]
            if missing:
                raise ValueError(f"Missing required environmental features in Series: {missing}")
            return pd.DataFrame([environment_readings[self.feature_names].values], columns=self.feature_names)

        elif isinstance(environment_readings, pd.DataFrame):
            missing = [f for f in self.feature_names if f not in environment_readings.columns]
            if missing:
                raise ValueError(f"Missing required environmental features in DataFrame: {missing}")
            return environment_readings[self.feature_names].copy()

        else:
            raise TypeError(f"Unsupported input type: {type(environment_readings)}")

    def predict_environment(
        self,
        environment_readings: Union[Dict[str, float], List[float], np.ndarray, pd.DataFrame, pd.Series],
    ) -> Dict[str, Any]:
        """
        Predict maturity for a single environmental sensor observation.

        Args:
            environment_readings: Dict, List, Series, or 1-row DataFrame containing the 11 features.

        Returns:
            Dictionary with predicted_class, mature_probability, immature_probability, confidence.
        """
        df = self._format_input(environment_readings)
        probs = self.model.predict_proba(df)[0]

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
            "features_used": self.feature_names,
        }

    def predict_batch(
        self,
        environment_readings: Union[List[Dict[str, float]], np.ndarray, pd.DataFrame],
    ) -> List[Dict[str, Any]]:
        """Run batch predictions across multiple environmental observations."""
        if isinstance(environment_readings, list) and isinstance(environment_readings[0], dict):
            df = pd.DataFrame(environment_readings)[self.feature_names]
        else:
            df = self._format_input(environment_readings)

        all_probs = self.model.predict_proba(df)
        results = []
        for probs in all_probs:
            immature_prob = float(probs[0])
            mature_prob = float(probs[1])
            pred_idx = int(np.argmax(probs))
            results.append({
                "predicted_class": self.classes[pred_idx],
                "mature_probability": mature_prob,
                "immature_probability": immature_prob,
                "confidence": float(probs[pred_idx]),
                "features_used": self.feature_names,
            })
        return results


def predict_environment(
    environment_readings: Union[Dict[str, float], List[float], np.ndarray, pd.DataFrame, pd.Series],
    model_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Convenience functional interface for single-reading prediction."""
    predictor = EnvironmentMaturityPredictor(model_path=model_path)
    return predictor.predict_environment(environment_readings)
