"""
Model Loader and Singleton Cache for the Streamlit Web Application.

Loads each trained model checkpoint exactly once per application session using
Streamlit resource caching, preserving model input shapes, fitted preprocessors,
and class probability order: [0: Immature, 1: Mature].
"""

from pathlib import Path
from typing import Dict, Any, Optional
import streamlit as st

from src.inference.image_predictor import ImageMaturityPredictor
from src.inference.environment_predictor import EnvironmentMaturityPredictor
from src.inference.multimodal_predictor import MultimodalMaturityPredictor

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

IMAGE_MODEL_PATH = PROJECT_ROOT / "models" / "image_model" / "best_image_model.keras"
ENV_MODEL_PATH = PROJECT_ROOT / "models" / "environment_model" / "best_environment_model.joblib"
MULTIMODAL_MODEL_PATH = PROJECT_ROOT / "models" / "multimodal_model" / "best_multimodal_model.keras"
MULTIMODAL_PREPROCESSOR_PATH = PROJECT_ROOT / "models" / "multimodal_model" / "env_preprocessor.joblib"


@st.cache_resource(show_spinner="Loading Image-Only Classifier (MobileNetV3-Small)...")
def get_image_predictor() -> ImageMaturityPredictor:
    """
    Cached singleton provider for the Image-Only maturity predictor.
    """
    if not IMAGE_MODEL_PATH.exists():
        raise FileNotFoundError(
            "Trained image model checkpoint is missing. "
            "Please ensure models/image_model/best_image_model.keras exists."
        )
    return ImageMaturityPredictor(model_path=IMAGE_MODEL_PATH)


@st.cache_resource(show_spinner="Loading Environment-Only Classifier (HistGradientBoosting)...")
def get_environment_predictor() -> EnvironmentMaturityPredictor:
    """
    Cached singleton provider for the Environment-Only maturity predictor.
    """
    if not ENV_MODEL_PATH.exists():
        raise FileNotFoundError(
            "Trained environmental model checkpoint is missing. "
            "Please ensure models/environment_model/best_environment_model.joblib exists."
        )
    return EnvironmentMaturityPredictor(model_path=ENV_MODEL_PATH)


@st.cache_resource(show_spinner="Loading Multimodal Classifier (MobileNetV3 + Environmental MLP)...")
def get_multimodal_predictor() -> MultimodalMaturityPredictor:
    """
    Cached singleton provider for the Multimodal fusion maturity predictor.
    """
    if not MULTIMODAL_MODEL_PATH.exists():
        raise FileNotFoundError(
            "Trained multimodal model checkpoint is missing. "
            "Please ensure models/multimodal_model/best_multimodal_model.keras exists."
        )
    if not MULTIMODAL_PREPROCESSOR_PATH.exists():
        raise FileNotFoundError(
            "Environmental preprocessor artifact is missing. "
            "Please ensure models/multimodal_model/env_preprocessor.joblib exists."
        )
    return MultimodalMaturityPredictor(
        model_path=MULTIMODAL_MODEL_PATH,
        preprocessor_path=MULTIMODAL_PREPROCESSOR_PATH,
    )


def verify_models_status() -> Dict[str, Dict[str, Any]]:
    """
    Check availability and metadata for all three model checkpoints without exposing
    absolute filesystem paths.
    """
    return {
        "Image-Only": {
            "name": "MobileNetV3-Small",
            "available": IMAGE_MODEL_PATH.exists(),
            "size_mb": round(IMAGE_MODEL_PATH.stat().st_size / (1024 * 1024), 2) if IMAGE_MODEL_PATH.exists() else 0.0,
            "test_accuracy": 0.8649,
            "test_macro_f1": 0.8610,
        },
        "Environment-Only": {
            "name": "HistGradientBoostingClassifier",
            "available": ENV_MODEL_PATH.exists(),
            "size_mb": round(ENV_MODEL_PATH.stat().st_size / (1024 * 1024), 2) if ENV_MODEL_PATH.exists() else 0.0,
            "test_accuracy": 0.6631,
            "test_macro_f1": 0.6481,
        },
        "Multimodal": {
            "name": "MobileNetV3 + Environmental MLP",
            "available": MULTIMODAL_MODEL_PATH.exists() and MULTIMODAL_PREPROCESSOR_PATH.exists(),
            "size_mb": round(MULTIMODAL_MODEL_PATH.stat().st_size / (1024 * 1024), 2) if MULTIMODAL_MODEL_PATH.exists() else 0.0,
            "test_accuracy": 0.8633,
            "test_macro_f1": 0.8591,
        },
    }
