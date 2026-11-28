"""
Automated unit and integration validation tests for oyster mushroom data pipeline.
"""

import pytest
import os
import pandas as pd
import numpy as np
from pathlib import Path

from src.data.labels import load_raw_image_catalog, reconcile_maturity_labels, get_default_dataset_path
from src.data.sensors import load_cleaned_cycle_1_sensors, load_cleaned_cycle_2_sensors
from src.data.matching import match_parent_images_to_sensors
from src.data.pipeline import run_pipeline


@pytest.fixture(scope="module")
def processed_data():
    base_path = get_default_dataset_path()
    output_dir = Path("/Users/apple/Downloads/oyster-mushroom-maturity-prediction/data/processed")
    # Ensure pipeline has run
    if not (output_dir / "image_dataset.csv").exists():
        run_pipeline(base_path, output_dir)
        
    df_img = pd.read_csv(output_dir / "image_dataset.csv")
    df_env = pd.read_csv(output_dir / "environment_dataset.csv")
    df_multi = pd.read_csv(output_dir / "multimodal_dataset.csv")
    return df_img, df_env, df_multi


def test_unique_crop_ids(processed_data):
    """Verify that all crop IDs are unique across all datasets."""
    df_img, df_env, df_multi = processed_data
    assert len(df_img) == 8282
    assert len(df_env) == 8282
    assert len(df_multi) == 8282
    
    assert df_img["crop_id"].is_unique, "Duplicate crop_id found in image_dataset"
    assert df_env["crop_id"].is_unique, "Duplicate crop_id found in environment_dataset"
    assert df_multi["crop_id"].is_unique, "Duplicate crop_id found in multimodal_dataset"


def test_image_paths_exist(processed_data):
    """Verify that all image paths exist on the local disk."""
    df_img, _, df_multi = processed_data
    for path_str in df_img["image_path"]:
        assert os.path.isfile(path_str), f"Image path does not exist: {path_str}"
    for path_str in df_multi["image_path"]:
        assert os.path.isfile(path_str), f"Multimodal image path does not exist: {path_str}"


def test_maturity_label_integrity(processed_data):
    """Verify maturity labels are strictly Mature, Immature, or Unresolved for excluded."""
    df_img, df_env, df_multi = processed_data
    valid_classes = {"Mature", "Immature"}
    
    # Usable training records must be strictly Mature or Immature
    usable_img = df_img[df_img["is_usable_for_training"]]
    assert set(usable_img["maturity_label"].unique()).issubset(valid_classes)
    assert len(usable_img) == 8281
    
    usable_env = df_env[df_env["is_usable_for_training"]]
    assert set(usable_env["maturity_label"].unique()).issubset(valid_classes)
    
    usable_multi = df_multi[df_multi["is_usable_for_training"]]
    assert set(usable_multi["maturity_label"].unique()).issubset(valid_classes)
    
    # Check the single excluded crop
    excluded = df_img[~df_img["is_usable_for_training"]]
    assert len(excluded) == 1
    assert excluded.iloc[0]["crop_id"] == "1675118555137_1"
    assert excluded.iloc[0]["maturity_label"] == "Unresolved"


def test_parent_image_mappings(processed_data):
    """Verify all crops map to valid parent images in the raw image catalog."""
    df_img, _, _ = processed_data
    base_path = get_default_dataset_path()
    raw_catalog = load_raw_image_catalog(base_path)
    valid_parents = set(raw_catalog["parent_image_id"])
    
    assert len(valid_parents) == 555
    assert set(df_img["parent_image_id"].astype(str)).issubset(valid_parents)


def test_environment_only_no_visual_features(processed_data):
    """Verify environment-only dataset contains NO visual features, pixels, paths, or boxes."""
    _, df_env, _ = processed_data
    forbidden_terms = ["path", "pixel", "image_path", "xmin", "ymin", "xmax", "ymax", "bbox", "coord", "width", "height"]
    
    for col in df_env.columns:
        # parent_image_id and image_timestamp are permitted strictly for traceability/grouping
        if col in ["parent_image_id", "image_timestamp"]:
            continue
        col_lower = col.lower()
        for term in forbidden_terms:
            assert term not in col_lower, f"Forbidden visual feature '{col}' found in environment_dataset"


def test_causal_matching_constraints(processed_data):
    """Verify that matched sensor readings strictly precede or match the image timestamp (no future lookahead) and delta <= 300s."""
    _, df_env, df_multi = processed_data
    matched = df_env[df_env["matching_status"] == "MATCHED"]
    
    assert len(matched) == 7636
    assert (matched["sensor_time_difference_seconds"] >= 0.0).all(), "Found negative delta (future lookahead) in matched readings!"
    assert (matched["sensor_time_difference_seconds"] <= 300.0).all(), "Found latency > 300s in matched readings!"
    
    # Check unmatched
    unmatched = df_env[df_env["matching_status"] != "MATCHED"]
    assert len(unmatched) == 646
    assert unmatched["is_valid_environmental"].eq(False).all()


def test_environmental_value_ranges(processed_data):
    """Verify that environmental features are within valid physical ranges when present."""
    _, df_env, _ = processed_data
    matched = df_env[df_env["matching_status"] == "MATCHED"]
    
    # Temperature should be within 5°C to 35°C
    temps = matched["air_temperature"].dropna()
    assert (temps >= 5.0).all() and (temps <= 35.0).all(), "Air temperature out of physical bounds!"
    
    # Humidity should be within 30% to 100%
    hums = matched["air_humidity"].dropna()
    assert (hums >= 30.0).all() and (hums <= 100.0).all(), "Air humidity out of physical bounds!"
    
    # Vapor Pressure Deficit >= 0
    vpds = matched["vapor_pressure_deficit_kpa"].dropna()
    assert (vpds >= 0.0).all(), "Vapor pressure deficit negative!"


def test_data_leakage_grouping(processed_data):
    """Verify that crops from the same parent image can be perfectly grouped by parent_image_id."""
    df_img, _, _ = processed_data
    group_sizes = df_img.groupby("parent_image_id").size()
    assert len(group_sizes) == 555
    assert group_sizes.sum() == 8282
    assert group_sizes.min() >= 1
    assert group_sizes.max() <= 40
