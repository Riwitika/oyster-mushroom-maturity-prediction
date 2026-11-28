"""
Automated unit tests for leakage-safe dataset splitting protocol.
"""

import pytest
import pandas as pd
from pathlib import Path
from src.data.splitting import create_leakage_safe_splits


@pytest.fixture(scope="module")
def split_data():
    splits_dir = Path("/Users/apple/Downloads/oyster-mushroom-maturity-prediction/data/splits")
    if not (splits_dir / "train_ids.csv").exists():
        create_leakage_safe_splits()
        
    df_train = pd.read_csv(splits_dir / "train_ids.csv")
    df_val = pd.read_csv(splits_dir / "validation_ids.csv")
    df_test = pd.read_csv(splits_dir / "test_ids.csv")
    return df_train, df_val, df_test


def test_zero_parent_image_leakage(split_data):
    """Verify that NO parent image ID appears in more than one partition."""
    df_train, df_val, df_test = split_data
    
    train_parents = set(df_train["parent_image_id"].astype(str))
    val_parents = set(df_val["parent_image_id"].astype(str))
    test_parents = set(df_test["parent_image_id"].astype(str))
    
    assert train_parents.isdisjoint(val_parents), "Parent image leakage between train and val!"
    assert train_parents.isdisjoint(test_parents), "Parent image leakage between train and test!"
    assert val_parents.isdisjoint(test_parents), "Parent image leakage between val and test!"
    
    total_unique_parents = len(train_parents) + len(val_parents) + len(test_parents)
    assert total_unique_parents == 519, f"Expected 519 matched parent images, got {total_unique_parents}"


def test_zero_crop_id_leakage(split_data):
    """Verify that NO crop ID appears in more than one partition."""
    df_train, df_val, df_test = split_data
    
    train_crops = set(df_train["crop_id"])
    val_crops = set(df_val["crop_id"])
    test_crops = set(df_test["crop_id"])
    
    assert train_crops.isdisjoint(val_crops), "Crop ID leakage between train and val!"
    assert train_crops.isdisjoint(test_crops), "Crop ID leakage between train and test!"
    assert val_crops.isdisjoint(test_crops), "Crop ID leakage between val and test!"
    
    total_crops = len(train_crops) + len(val_crops) + len(test_crops)
    assert total_crops == 7635, f"Expected 7,635 matched primary crops, got {total_crops}"


def test_unresolved_labels_excluded(split_data):
    """Verify that unresolved labels (such as '1675118555137_1') are excluded from all partitions."""
    df_train, df_val, df_test = split_data
    all_crops = pd.concat([df_train, df_val, df_test], ignore_index=True)
    
    assert "1675118555137_1" not in set(all_crops["crop_id"]), "Unresolved crop found in training partitions!"
    assert set(all_crops["maturity_label"].unique()) == {"Mature", "Immature"}


def test_class_balance_per_partition(split_data):
    """Verify that each partition maintains a reasonable Mature/Immature ratio (~38% to ~42% Mature)."""
    df_train, df_val, df_test = split_data
    
    for name, df in [("Train", df_train), ("Val", df_val), ("Test", df_test)]:
        mature_pct = (df["maturity_label"] == "Mature").mean() * 100
        assert 35.0 <= mature_pct <= 45.0, f"{name} mature percentage {mature_pct:.2f}% deviates significantly from population (~40%)!"


def test_cycle_representation_per_partition(split_data):
    """Verify that both Cycle I and Cycle II are represented in all three partitions."""
    df_train, df_val, df_test = split_data
    
    for name, df in [("Train", df_train), ("Val", df_val), ("Test", df_test)]:
        c1_count = (df["cultivation_cycle"] == "Cycle_I").sum()
        c2_count = (df["cultivation_cycle"] == "Cycle_II").sum()
        assert c1_count > 0, f"{name} missing Cycle I crops!"
        assert c2_count > 0, f"{name} missing Cycle II crops!"


def test_split_reproducibility():
    """Verify that splitting produces identical partitions when run with the fixed random seed (42)."""
    splits_1 = create_leakage_safe_splits(random_seed=42)
    splits_2 = create_leakage_safe_splits(random_seed=42)
    
    assert splits_1["splits"]["train"]["crops"] == splits_2["splits"]["train"]["crops"]
    assert splits_1["splits"]["validation"]["crops"] == splits_2["splits"]["validation"]["crops"]
    assert splits_1["splits"]["test"]["crops"] == splits_2["splits"]["test"]["crops"]


def test_loco_splits_integrity():
    """Verify Leave-One-Cycle-Out (LOCO) splits strictly partition by cycle."""
    splits_dir = Path("/Users/apple/Downloads/oyster-mushroom-maturity-prediction/data/splits")
    df_c1 = pd.read_csv(splits_dir / "loco_cycle1_train_ids.csv")
    df_c2 = pd.read_csv(splits_dir / "loco_cycle2_test_ids.csv")
    
    assert (df_c1["cultivation_cycle"] == "Cycle_I").all(), "Found non-Cycle I crops in LOCO Cycle I train!"
    assert (df_c2["cultivation_cycle"] == "Cycle_II").all(), "Found non-Cycle II crops in LOCO Cycle II test!"
    assert len(df_c1) == 3185
    assert len(df_c2) == 4450
    assert len(df_c1) + len(df_c2) == 7635
