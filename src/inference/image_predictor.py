"""
Inference Module for Oyster Mushroom Maturity Prediction.

Performs standalone inference on mushroom crop images using the trained
MobileNetV3-Small classifier. Does NOT require or accept sensor data,
timestamps, or parent image IDs.
"""

import os
from pathlib import Path
from typing import Dict, Any, List, Union, Optional
import numpy as np
import tensorflow as tf
import keras

DEFAULT_MODEL_PATH = Path(__file__).resolve().parent.parent.parent / "models" / "image_model" / "best_image_model.keras"


class ImageMaturityPredictor:
    """Standalone inference engine for image-only oyster mushroom maturity classification."""

    def __init__(self, model_path: Optional[Union[str, Path]] = None):
        if model_path is None:
            model_path = DEFAULT_MODEL_PATH
        self.model_path = Path(model_path)

        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Trained model checkpoint not found at {self.model_path}. "
                f"Please run model training first: python3 -m src.training.train_image"
            )

        self.model = keras.models.load_model(str(self.model_path))
        self.classes = ["Immature", "Mature"]

    def preprocess_image(self, image_path: Union[str, Path], img_height: int = 224, img_width: int = 224) -> tf.Tensor:
        """Read and preprocess a single image file for inference."""
        path_str = str(image_path)
        if not os.path.exists(path_str):
            raise FileNotFoundError(f"Image file does not exist: {path_str}")

        raw = tf.io.read_file(path_str)
        image = tf.io.decode_jpeg(raw, channels=3)
        image = tf.image.resize(image, [img_height, img_width])
        image = tf.cast(image, tf.float32)
        return image

    def predict_image(self, image_path: Union[str, Path]) -> Dict[str, Any]:
        """
        Predict maturity for a single crop image.

        Args:
            image_path: File path to the mushroom crop image.

        Returns:
            Dictionary containing:
                - predicted_class: 'Mature' or 'Immature'
                - mature_probability: float in [0.0, 1.0]
                - immature_probability: float in [0.0, 1.0]
                - confidence: float in [0.5, 1.0]
                - image_path: original image path
        """
        img_tensor = self.preprocess_image(image_path)
        batch = tf.expand_dims(img_tensor, axis=0)
        probs = self.model(batch, training=False).numpy()[0]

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
        }

    def predict_batch(
        self,
        image_paths: List[Union[str, Path]],
        batch_size: int = 32,
    ) -> List[Dict[str, Any]]:
        """
        Run batch inference across a list of image paths.

        Args:
            image_paths: List of image file paths.
            batch_size: Batch size for batched inference.

        Returns:
            List of result dictionaries.
        """
        results = []
        for i in range(0, len(image_paths), batch_size):
            chunk = image_paths[i : i + batch_size]
            tensors = [self.preprocess_image(p) for p in chunk]
            batch_tensor = tf.stack(tensors, axis=0)
            preds = self.model(batch_tensor, training=False).numpy()

            for path, probs in zip(chunk, preds):
                immature_prob = float(probs[0])
                mature_prob = float(probs[1])
                pred_idx = int(np.argmax(probs))
                results.append({
                    "predicted_class": self.classes[pred_idx],
                    "mature_probability": mature_prob,
                    "immature_probability": immature_prob,
                    "confidence": float(probs[pred_idx]),
                    "image_path": str(path),
                })

        return results


def predict_image(
    image_path: Union[str, Path],
    model_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Convenience function for single-image prediction."""
    predictor = ImageMaturityPredictor(model_path=model_path)
    return predictor.predict_image(image_path)
