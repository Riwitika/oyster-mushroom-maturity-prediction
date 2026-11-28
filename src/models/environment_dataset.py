"""
Environmental Dataset Loader and Preprocessing Pipeline.

Extracts canonical environmental microclimate telemetry for the common benchmark
dataset split (5,527 train, 894 val, 1,214 test). Strictly excludes visual features,
temporal identifiers, and Cycle II-only sensors (CO2, TVOC).
"""

from pathlib import Path
from typing import Dict, List, Tuple, Optional
import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

# Approved cross-cycle environmental features (11 features available across Cycle I and Cycle II)
COMMON_ENVIRONMENTAL_FEATURES: List[str] = [
    "air_temperature",
    "air_humidity",
    "substrate_temperature",
    "substrate_moisture_resistive",
    "vapor_pressure_deficit_kpa",
    "temp_roll_mean_15m",
    "temp_roll_std_15m",
    "hum_roll_mean_15m",
    "hum_roll_std_15m",
    "temp_roll_mean_60m",
    "hum_roll_mean_60m",
]

EXCLUDED_FEATURES: List[str] = [
    "co2_ppm",                       # 100% missing in Cycle I
    "tvoc_ppb",                      # 100% missing in Cycle I
    "substrate_moisture_capacitive", # 100% missing in Cycle I
    "image_timestamp",               # Metadata/temporal
    "matched_sensor_timestamp",      # Metadata/temporal
    "sensor_time_difference_seconds",# Metadata
    "parent_image_id",               # Identifier
    "crop_id",                       # Identifier
    "cultivation_cycle",             # Identifier
]

LABEL_MAP: Dict[str, int] = {"Immature": 0, "Mature": 1}
INV_LABEL_MAP: Dict[int, str] = {0: "Immature", 1: "Mature"}


def load_environment_splits(
    dataset_csv: str = "data/processed/environment_dataset.csv",
    splits_dir: str = "data/splits",
    project_root: Optional[Path] = None,
) -> Dict[str, pd.DataFrame]:
    """
    Load environmental dataset joined with official benchmark train/val/test splits.
    Preserves individual crop-level maturity targets and grouping identifiers.
    """
    if project_root is None:
        project_root = Path(__file__).resolve().parent.parent.parent

    env_path = project_root / dataset_csv
    if not env_path.exists():
        raise FileNotFoundError(f"Processed environmental dataset not found at {env_path}")

    df_env = pd.read_csv(env_path)

    split_files = {
        "train": project_root / splits_dir / "train_ids.csv",
        "validation": project_root / splits_dir / "validation_ids.csv",
        "test": project_root / splits_dir / "test_ids.csv",
    }

    splits = {}
    for name, s_path in split_files.items():
        if not s_path.exists():
            raise FileNotFoundError(f"Split file not found at {s_path}")

        df_split = pd.read_csv(s_path)
        # Merge on crop_id to preserve the exact common benchmark population
        merged = pd.merge(
            df_split[["crop_id", "maturity_label", "parent_image_id", "cultivation_cycle"]],
            df_env[["crop_id", "is_valid_environmental"] + COMMON_ENVIRONMENTAL_FEATURES],
            on="crop_id",
            how="inner",
        )

        if not merged["is_valid_environmental"].all():
            invalid_count = (~merged["is_valid_environmental"]).sum()
            raise ValueError(f"Found {invalid_count} records without valid environmental readings in {name} split.")

        merged["target"] = merged["maturity_label"].map(LABEL_MAP)
        splits[name] = merged

    return splits


def create_preprocessor(strategy: str = "median", scale: bool = True) -> Pipeline:
    """Create a sklearn pipeline for median imputation and optional standard scaling."""
    steps = [("imputer", SimpleImputer(strategy=strategy))]
    if scale:
        steps.append(("scaler", StandardScaler()))
    return Pipeline(steps)


def compute_frame_balanced_weights(df: pd.DataFrame) -> np.ndarray:
    """
    Compute frame-balanced sample weights:
    w_i = (1 / crops_in_frame_i) normalized so sum(w) = N.
    Prevents camera frames with 30+ crops from dominating over frames with 2-3 crops.
    """
    frame_counts = df["parent_image_id"].value_counts().to_dict()
    weights = df["parent_image_id"].map(lambda pid: 1.0 / frame_counts[pid]).values
    # Normalize weights so sum matches total sample count
    weights = weights * (len(df) / weights.sum())
    return weights
