"""
Image Dataset Pipeline for Oyster Mushroom Maturity Prediction.

Loads crop images and labels from the verified benchmark dataset splits,
applies leakage-safe augmentations, and yields tf.data.Dataset pipelines.
Features are strictly crop images (no environmental or parent metadata).
"""

import os
from pathlib import Path
from typing import Dict, Tuple, Optional
import pandas as pd
import numpy as np
import tensorflow as tf

LABEL_MAP = {"Immature": 0, "Mature": 1}
INV_LABEL_MAP = {0: "Immature", 1: "Mature"}


def resolve_image_path(path_str: str, project_root: Optional[Path] = None) -> str:
    """Resolve image path to ensure existence across different mounting roots."""
    if os.path.exists(path_str):
        return path_str
    
    if project_root is None:
        project_root = Path(__file__).resolve().parent.parent.parent

    # Try resolving relative to project root
    candidate = project_root / path_str
    if candidate.exists():
        return str(candidate)

    # Try resolving via Annotated Oyster Mushroom Images directory
    parts = path_str.split("Annotated Oyster Mushroom Images")
    if len(parts) > 1:
        candidate = project_root / "Annotated Oyster Mushroom Images" / parts[1].lstrip("/")
        if candidate.exists():
            return str(candidate)

    return path_str


def load_split_dataframe(
    split_name: str,
    dataset_csv: str = "data/processed/image_dataset.csv",
    splits_dir: str = "data/splits",
    project_root: Optional[Path] = None,
) -> pd.DataFrame:
    """
    Load crop IDs and maturity labels for a given split (train, validation, test)
    joined with canonical resolved image paths.
    """
    if project_root is None:
        project_root = Path(__file__).resolve().parent.parent.parent

    dataset_path = project_root / dataset_csv
    split_file_map = {
        "train": project_root / splits_dir / "train_ids.csv",
        "val": project_root / splits_dir / "validation_ids.csv",
        "validation": project_root / splits_dir / "validation_ids.csv",
        "test": project_root / splits_dir / "test_ids.csv",
    }

    if split_name not in split_file_map:
        raise ValueError(f"Unknown split name '{split_name}'. Choose from 'train', 'validation', 'test'.")

    df_full = pd.read_csv(dataset_path)
    df_split = pd.read_csv(split_file_map[split_name])

    # Join on crop_id to obtain image_path
    merged = pd.merge(
        df_split[["crop_id", "maturity_label", "parent_image_id", "cultivation_cycle"]],
        df_full[["crop_id", "image_path"]],
        on="crop_id",
        how="inner",
    )

    # Resolve paths
    merged["image_path"] = merged["image_path"].apply(lambda p: resolve_image_path(p, project_root))
    merged["label_idx"] = merged["maturity_label"].map(LABEL_MAP)

    return merged


def compute_class_weights(df: pd.DataFrame) -> Dict[int, float]:
    """
    Compute inverse-frequency class weights for balanced loss.
    weight_c = N_total / (num_classes * N_c)
    """
    counts = df["label_idx"].value_counts().to_dict()
    total = len(df)
    n_classes = len(counts)
    class_weights = {}
    for c, count in counts.items():
        class_weights[int(c)] = float(total / (n_classes * count))
    return class_weights


def augment_image(image: tf.Tensor) -> tf.Tensor:
    """Apply random image augmentations for training."""
    # Random horizontal flip
    image = tf.image.random_flip_left_right(image)
    # Random brightness variation (+/- 10%)
    image = tf.image.random_brightness(image, max_delta=0.1)
    # Random contrast variation (0.9 to 1.1)
    image = tf.image.random_contrast(image, lower=0.9, upper=1.1)
    # Clip values to [0.0, 255.0]
    image = tf.clip_by_value(image, 0.0, 255.0)
    return image


def parse_and_preprocess(
    path: tf.Tensor,
    label: tf.Tensor,
    img_height: int = 224,
    img_width: int = 224,
    is_training: bool = False,
) -> Tuple[tf.Tensor, tf.Tensor]:
    """Load image from disk, decode, resize, and optionally augment."""
    raw = tf.io.read_file(path)
    image = tf.io.decode_jpeg(raw, channels=3)
    image = tf.image.resize(image, [img_height, img_width])
    image = tf.cast(image, tf.float32)

    if is_training:
        image = augment_image(image)

    # One-hot encode label: [Immature, Mature]
    label_one_hot = tf.one_hot(label, depth=2)
    return image, label_one_hot


def create_image_dataset(
    df: pd.DataFrame,
    batch_size: int = 32,
    img_height: int = 224,
    img_width: int = 224,
    is_training: bool = False,
    shuffle: bool = False,
    seed: int = 42,
) -> tf.data.Dataset:
    """
    Build a tf.data.Dataset from a DataFrame containing 'image_path' and 'label_idx'.
    Yields batches of (images, one_hot_labels).
    """
    paths = df["image_path"].values
    labels = df["label_idx"].values.astype(np.int32)

    ds = tf.data.Dataset.from_tensor_slices((paths, labels))

    if shuffle:
        ds = ds.shuffle(buffer_size=len(df), seed=seed, reshuffle_each_iteration=True)

    ds = ds.map(
        lambda p, l: parse_and_preprocess(p, l, img_height, img_width, is_training),
        num_parallel_calls=tf.data.AUTOTUNE,
    )

    ds = ds.batch(batch_size)
    ds = ds.prefetch(buffer_size=tf.data.AUTOTUNE)
    return ds
