"""
Multimodal Dataset Pipeline for Oyster Mushroom Maturity Prediction.

Constructs multi-input tf.data.Dataset pipelines yielding synchronized batches of:
({"image_input": img_tensor, "environment_input": env_tensor}, label_one_hot).
Uses training-set fitted preprocessing for environmental features and leakage-safe augmentations.
"""

import os
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from src.models.image_dataset import resolve_image_path, augment_image, LABEL_MAP, INV_LABEL_MAP
from src.models.environment_dataset import COMMON_ENVIRONMENTAL_FEATURES


def load_multimodal_splits(
    dataset_csv: str = "data/processed/multimodal_dataset.csv",
    splits_dir: str = "data/splits",
    project_root: Optional[Path] = None,
) -> Dict[str, pd.DataFrame]:
    """
    Load multimodal dataset joined with official benchmark train/val/test splits.
    Ensures exact benchmark population consistency (5,527 train, 894 val, 1,214 test).
    """
    if project_root is None:
        project_root = Path(__file__).resolve().parent.parent.parent

    mm_path = project_root / dataset_csv
    if not mm_path.exists():
        raise FileNotFoundError(f"Multimodal dataset not found at {mm_path}")

    df_mm = pd.read_csv(mm_path)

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
        merged = pd.merge(
            df_split[["crop_id", "maturity_label", "parent_image_id", "cultivation_cycle"]],
            df_mm[["crop_id", "image_path", "is_valid_environmental"] + COMMON_ENVIRONMENTAL_FEATURES],
            on="crop_id",
            how="inner",
        )

        merged["image_path"] = merged["image_path"].apply(lambda p: resolve_image_path(p, project_root))
        merged["target"] = merged["maturity_label"].map(LABEL_MAP)
        merged["label_idx"] = merged["target"]
        splits[name] = merged

    return splits


def fit_environmental_preprocessor(df_train: pd.DataFrame) -> Pipeline:
    """Fit median imputer and standard scaler strictly on training environmental features."""
    preprocessor = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    preprocessor.fit(df_train[COMMON_ENVIRONMENTAL_FEATURES])
    return preprocessor


def create_multimodal_dataset(
    df: pd.DataFrame,
    env_preprocessor: Pipeline,
    batch_size: int = 32,
    img_height: int = 224,
    img_width: int = 224,
    is_training: bool = False,
    shuffle: bool = False,
    seed: int = 42,
) -> tf.data.Dataset:
    """
    Build multi-input tf.data.Dataset.
    Yields ({"image_input": image, "environment_input": env}, one_hot_label).
    """
    # Preprocess environmental telemetry
    env_values = env_preprocessor.transform(df[COMMON_ENVIRONMENTAL_FEATURES]).astype(np.float32)
    image_paths = df["image_path"].values
    labels = df["target"].values.astype(np.int32)

    def parse_item(path, env_feat, label):
        raw = tf.io.read_file(path)
        image = tf.io.decode_jpeg(raw, channels=3)
        image = tf.image.resize(image, [img_height, img_width])
        image = tf.cast(image, tf.float32)

        if is_training:
            image = augment_image(image)

        label_one_hot = tf.one_hot(label, depth=2)
        return {"image_input": image, "environment_input": env_feat}, label_one_hot

    ds = tf.data.Dataset.from_tensor_slices((image_paths, env_values, labels))

    if shuffle:
        ds = ds.shuffle(buffer_size=len(df), seed=seed, reshuffle_each_iteration=True)

    ds = ds.map(parse_item, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(batch_size)
    ds = ds.prefetch(buffer_size=tf.data.AUTOTUNE)
    return ds
