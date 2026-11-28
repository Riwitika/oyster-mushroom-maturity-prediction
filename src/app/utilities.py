"""
Application Utilities, Input Validation, and Metadata Schema.

Provides image validation, temporary file persistence, feature definitions,
and environmental presets for the Streamlit dashboard.
"""

import os
import tempfile
from pathlib import Path
from typing import Dict, Any, Tuple, Optional, Union
import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

SAMPLE_MATURE_IMAGE = PROJECT_ROOT / "assets" / "samples" / "sample_mature.jpg"
SAMPLE_IMMATURE_IMAGE = PROJECT_ROOT / "assets" / "samples" / "sample_immature.jpg"

# 11 Approved cross-cycle environmental features schema
FEATURE_SCHEMA: Dict[str, Dict[str, Any]] = {
    "air_temperature": {
        "label": "Air Temperature",
        "unit": "°C",
        "description": "Ambient room/chamber air temperature surrounding the mushroom canopy.",
        "min_val": 0.0,
        "max_val": 40.0,
        "default": 13.5,
        "step": 0.1,
        "category": "Ambient Conditions",
    },
    "air_humidity": {
        "label": "Air Humidity",
        "unit": "%",
        "description": "Relative humidity in the mushroom cultivation chamber.",
        "min_val": 30.0,
        "max_val": 100.0,
        "default": 95.0,
        "step": 0.5,
        "category": "Ambient Conditions",
    },
    "substrate_temperature": {
        "label": "Substrate Temperature",
        "unit": "°C",
        "description": "Internal temperature inside the straw/sawdust substrate block.",
        "min_val": 0.0,
        "max_val": 40.0,
        "default": 14.5,
        "step": 0.1,
        "category": "Ambient Conditions",
    },
    "substrate_moisture_resistive": {
        "label": "Substrate Moisture (Resistive)",
        "unit": "index",
        "description": "Raw resistive moisture probe value in the substrate (0 to 1023).",
        "min_val": 0.0,
        "max_val": 1023.0,
        "default": 320.0,
        "step": 5.0,
        "category": "Ambient Conditions",
    },
    "vapor_pressure_deficit_kpa": {
        "label": "Vapor Pressure Deficit (VPD)",
        "unit": "kPa",
        "description": "Deficit between saturated and actual ambient vapor pressure.",
        "min_val": 0.0,
        "max_val": 2.5,
        "default": 0.08,
        "step": 0.01,
        "category": "Ambient Conditions",
    },
    "temp_roll_mean_15m": {
        "label": "Air Temp (15m Rolling Mean)",
        "unit": "°C",
        "description": "15-minute backward rolling average air temperature.",
        "min_val": 0.0,
        "max_val": 40.0,
        "default": 13.3,
        "step": 0.1,
        "category": "15-Minute Dynamics",
    },
    "temp_roll_std_15m": {
        "label": "Air Temp (15m Rolling Std)",
        "unit": "°C",
        "description": "15-minute standard deviation of air temperature (thermal fluctuations).",
        "min_val": 0.0,
        "max_val": 15.0,
        "default": 0.35,
        "step": 0.05,
        "category": "15-Minute Dynamics",
    },
    "hum_roll_mean_15m": {
        "label": "Air Humidity (15m Rolling Mean)",
        "unit": "%",
        "description": "15-minute backward rolling average relative humidity.",
        "min_val": 30.0,
        "max_val": 100.0,
        "default": 94.6,
        "step": 0.5,
        "category": "15-Minute Dynamics",
    },
    "hum_roll_std_15m": {
        "label": "Air Humidity (15m Rolling Std)",
        "unit": "%",
        "description": "15-minute standard deviation of relative humidity.",
        "min_val": 0.0,
        "max_val": 25.0,
        "default": 2.2,
        "step": 0.1,
        "category": "15-Minute Dynamics",
    },
    "temp_roll_mean_60m": {
        "label": "Air Temp (60m Rolling Mean)",
        "unit": "°C",
        "description": "60-minute backward rolling average air temperature.",
        "min_val": 0.0,
        "max_val": 40.0,
        "default": 13.7,
        "step": 0.1,
        "category": "60-Minute Trends",
    },
    "hum_roll_mean_60m": {
        "label": "Air Humidity (60m Rolling Mean)",
        "unit": "%",
        "description": "60-minute backward rolling average relative humidity.",
        "min_val": 30.0,
        "max_val": 100.0,
        "default": 94.5,
        "step": 0.5,
        "category": "60-Minute Trends",
    },
}

# Empirical Presets based on dataset statistics
ENVIRONMENTAL_PRESETS: Dict[str, Dict[str, float]] = {
    "Chamber Benchmark Average": {
        "air_temperature": 13.34,
        "air_humidity": 94.92,
        "substrate_temperature": 14.43,
        "substrate_moisture_resistive": 322.0,
        "vapor_pressure_deficit_kpa": 0.08,
        "temp_roll_mean_15m": 13.31,
        "temp_roll_std_15m": 0.36,
        "hum_roll_mean_15m": 94.59,
        "hum_roll_std_15m": 2.20,
        "temp_roll_mean_60m": 13.69,
        "hum_roll_mean_60m": 94.56,
    },
    "Typical Mature Conditions (Flushing Peak)": {
        "air_temperature": 15.2,
        "air_humidity": 92.5,
        "substrate_temperature": 16.5,
        "substrate_moisture_resistive": 450.0,
        "vapor_pressure_deficit_kpa": 0.15,
        "temp_roll_mean_15m": 15.1,
        "temp_roll_std_15m": 0.25,
        "hum_roll_mean_15m": 92.8,
        "hum_roll_std_15m": 1.80,
        "temp_roll_mean_60m": 15.0,
        "hum_roll_mean_60m": 93.0,
    },
    "Typical Immature Conditions (Pinhead Formation)": {
        "air_temperature": 12.0,
        "air_humidity": 98.5,
        "substrate_temperature": 13.2,
        "substrate_moisture_resistive": 210.0,
        "vapor_pressure_deficit_kpa": 0.02,
        "temp_roll_mean_15m": 12.1,
        "temp_roll_std_15m": 0.15,
        "hum_roll_mean_15m": 98.2,
        "hum_roll_std_15m": 0.80,
        "temp_roll_mean_60m": 12.2,
        "hum_roll_mean_60m": 98.0,
    },
}


def validate_image_file(file_or_path: Any) -> Tuple[bool, Optional[str], Optional[Image.Image]]:
    """
    Validate an uploaded image file or path.

    Checks:
    - Non-empty
    - Readable by PIL
    - Supported format (JPEG, PNG, JPG)
    - Minimum resolution (32x32)
    - Max size (< 15MB)

    Returns:
        (is_valid, error_message, pil_image)
    """
    if file_or_path is None:
        return False, "No image file provided.", None

    try:
        if isinstance(file_or_path, (str, Path)):
            p = Path(file_or_path)
            if not p.exists():
                return False, f"Image file not found: {p.name}", None
            size_bytes = p.stat().st_size
            img = Image.open(str(p))
        else:
            # Streamlit UploadedFile or BytesIO
            if hasattr(file_or_path, "size") and file_or_path.size > 15 * 1024 * 1024:
                return False, "Image file exceeds maximum allowable size (15 MB).", None
            img = Image.open(file_or_path)

        # Verify format
        img_format = (img.format or "").upper()
        if img_format not in ["JPEG", "JPG", "PNG", "WEBP"]:
            return False, f"Unsupported image format: {img_format}. Please upload JPG or PNG.", None

        # Verify dimensions
        width, height = img.size
        if width < 32 or height < 32:
            return False, f"Image resolution too small ({width}x{height}). Minimum required is 32x32.", None

        # Ensure RGB conversion
        if img.mode != "RGB":
            img = img.convert("RGB")

        return True, None, img

    except Exception as e:
        return False, f"Invalid or corrupted image file: {str(e)}", None


def save_image_to_tempfile(pil_img: Image.Image) -> str:
    """
    Save a PIL Image to a temporary JPEG file for consumption by TensorFlow decoders.
    """
    temp_dir = tempfile.gettempdir()
    temp_path = os.path.join(temp_dir, f"mushroom_crop_{os.urandom(8).hex()}.jpg")
    pil_img.save(temp_path, format="JPEG", quality=95)
    return temp_path


def validate_environmental_input(readings: Dict[str, Any]) -> Tuple[bool, Optional[str], Dict[str, float]]:
    """
    Validate environmental telemetry input dictionary.
    Ensures all 11 features are present, numeric, and within physical bounds.
    """
    cleaned: Dict[str, float] = {}
    missing = []
    invalid_vals = []

    for key, spec in FEATURE_SCHEMA.items():
        if key not in readings or readings[key] is None:
            missing.append(spec["label"])
            continue

        try:
            val = float(readings[key])
            if np.isnan(val) or np.isinf(val):
                invalid_vals.append(f"{spec['label']} cannot be NaN or Infinite.")
            elif val < spec["min_val"] or val > spec["max_val"]:
                invalid_vals.append(f"{spec['label']} ({val} {spec['unit']}) outside range [{spec['min_val']}, {spec['max_val']}].")
            else:
                cleaned[key] = val
        except (ValueError, TypeError):
            invalid_vals.append(f"{spec['label']} must be a valid numeric value.")

    if missing:
        return False, f"Missing required telemetry: {', '.join(missing)}", {}
    if invalid_vals:
        return False, " | ".join(invalid_vals), {}

    return True, None, cleaned
