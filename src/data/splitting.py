"""
Leakage-safe group-based dataset splitting module.
Implements primary Stratified Group Train/Val/Test split and secondary Leave-One-Cycle-Out protocol.
"""

import json
from pathlib import Path
from typing import Dict, Tuple, Any, Optional
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold


def create_leakage_safe_splits(
    processed_dir: Optional[Path] = None,
    output_dir: Optional[Path] = None,
    random_seed: int = 42
) -> Dict[str, Any]:
    """
    Creates reproducible leakage-safe train/validation/test splits grouped by parent_image_id.
    Primary population: Common resolved, environmentally matched crops (N=7,635).
    """
    if processed_dir is None:
        processed_dir = Path("/Users/apple/Downloads/oyster-mushroom-maturity-prediction/data/processed")
    if output_dir is None:
        output_dir = Path("/Users/apple/Downloads/oyster-mushroom-maturity-prediction/data/splits")
        
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load primary multimodal dataset
    df_multi = pd.read_csv(processed_dir / "multimodal_dataset.csv")
    
    # 1. Primary Three-Model Comparison Population (Common usable, matched crops)
    df_primary = df_multi[
        (df_multi["is_usable_for_training"] == True) & 
        (df_multi["is_valid_environmental"] == True)
    ].copy().reset_index(drop=True)
    
    # Summarize parent images to construct stratifying feature (cycle + mature ratio quantile)
    parent_meta = df_primary.groupby("parent_image_id").agg(
        n_mature=("maturity_label", lambda s: (s == "Mature").sum()),
        n_immature=("maturity_label", lambda s: (s == "Immature").sum()),
        total_crops=("crop_id", "count"),
        cultivation_cycle=("cultivation_cycle", "first")
    ).reset_index()
    
    parent_meta["mature_ratio"] = parent_meta["n_mature"] / parent_meta["total_crops"]
    # Discretize mature ratio into 4 quantiles per cycle for fine stratification
    parent_meta["stratum"] = parent_meta["cultivation_cycle"] + "_" + pd.qcut(
        parent_meta["mature_ratio"], q=4, duplicates="drop"
    ).astype(str)
    
    # 20-fold stratified split of parent images:
    # 14 folds (70%) -> Train, 3 folds (15%) -> Validation, 3 folds (15%) -> Test
    skf = StratifiedKFold(n_splits=20, shuffle=True, random_state=random_seed)
    parent_meta["fold"] = -1
    for fold_idx, (_, val_idx) in enumerate(skf.split(parent_meta, parent_meta["stratum"])):
        parent_meta.loc[val_idx, "fold"] = fold_idx
        
    parent_meta["split"] = "train"
    parent_meta.loc[parent_meta["fold"].isin([14, 15, 16]), "split"] = "validation"
    parent_meta.loc[parent_meta["fold"].isin([17, 18, 19]), "split"] = "test"
    
    # Map split assignment to crop records
    df_primary = df_primary.merge(
        parent_meta[["parent_image_id", "split"]],
        on="parent_image_id",
        how="left"
    )
    
    # Verify zero leakage
    train_parents = set(parent_meta[parent_meta["split"] == "train"]["parent_image_id"])
    val_parents = set(parent_meta[parent_meta["split"] == "validation"]["parent_image_id"])
    test_parents = set(parent_meta[parent_meta["split"] == "test"]["parent_image_id"])
    
    assert train_parents.isdisjoint(val_parents), "Leakage detected between train and val parents!"
    assert train_parents.isdisjoint(test_parents), "Leakage detected between train and test parents!"
    assert val_parents.isdisjoint(test_parents), "Leakage detected between val and test parents!"
    
    # Export primary split ID files
    split_cols = ["crop_id", "parent_image_id", "maturity_label", "cultivation_cycle", "split"]
    
    train_df = df_primary[df_primary["split"] == "train"][split_cols].copy()
    val_df = df_primary[df_primary["split"] == "validation"][split_cols].copy()
    test_df = df_primary[df_primary["split"] == "test"][split_cols].copy()
    
    train_path = output_dir / "train_ids.csv"
    val_path = output_dir / "validation_ids.csv"
    test_path = output_dir / "test_ids.csv"
    
    train_df.to_csv(train_path, index=False)
    val_df.to_csv(val_path, index=False)
    test_df.to_csv(test_path, index=False)
    
    # 2. Secondary Leave-One-Cycle-Out (LOCO) Evaluation Splits
    loco_c1_train = df_primary[df_primary["cultivation_cycle"] == "Cycle_I"][split_cols].copy()
    loco_c1_train["split"] = "loco_train_cycle1"
    
    loco_c2_test = df_primary[df_primary["cultivation_cycle"] == "Cycle_II"][split_cols].copy()
    loco_c2_test["split"] = "loco_test_cycle2"
    
    loco_c1_train_path = output_dir / "loco_cycle1_train_ids.csv"
    loco_c2_test_path = output_dir / "loco_cycle2_test_ids.csv"
    
    loco_c1_train.to_csv(loco_c1_train_path, index=False)
    loco_c2_test.to_csv(loco_c2_test_path, index=False)
    
    # Compile summary report
    summary = {
        "random_seed": random_seed,
        "grouping_variable": "parent_image_id",
        "primary_population": {
            "total_crops": len(df_primary),
            "total_parent_images": parent_meta["parent_image_id"].nunique(),
            "overall_mature_count": int((df_primary["maturity_label"] == "Mature").sum()),
            "overall_immature_count": int((df_primary["maturity_label"] == "Immature").sum()),
            "overall_mature_percentage": round(float((df_primary["maturity_label"] == "Mature").mean() * 100), 2)
        },
        "splits": {
            "train": {
                "crops": len(train_df),
                "crops_pct": round(len(train_df) / len(df_primary) * 100, 2),
                "parent_images": int(train_df["parent_image_id"].nunique()),
                "mature": int((train_df["maturity_label"] == "Mature").sum()),
                "immature": int((train_df["maturity_label"] == "Immature").sum()),
                "mature_pct": round(float((train_df["maturity_label"] == "Mature").mean() * 100), 2),
                "cycle_1_crops": int((train_df["cultivation_cycle"] == "Cycle_I").sum()),
                "cycle_2_crops": int((train_df["cultivation_cycle"] == "Cycle_II").sum())
            },
            "validation": {
                "crops": len(val_df),
                "crops_pct": round(len(val_df) / len(df_primary) * 100, 2),
                "parent_images": int(val_df["parent_image_id"].nunique()),
                "mature": int((val_df["maturity_label"] == "Mature").sum()),
                "immature": int((val_df["maturity_label"] == "Immature").sum()),
                "mature_pct": round(float((val_df["maturity_label"] == "Mature").mean() * 100), 2),
                "cycle_1_crops": int((val_df["cultivation_cycle"] == "Cycle_I").sum()),
                "cycle_2_crops": int((val_df["cultivation_cycle"] == "Cycle_II").sum())
            },
            "test": {
                "crops": len(test_df),
                "crops_pct": round(len(test_df) / len(df_primary) * 100, 2),
                "parent_images": int(test_df["parent_image_id"].nunique()),
                "mature": int((test_df["maturity_label"] == "Mature").sum()),
                "immature": int((test_df["maturity_label"] == "Immature").sum()),
                "mature_pct": round(float((test_df["maturity_label"] == "Mature").mean() * 100), 2),
                "cycle_1_crops": int((test_df["cultivation_cycle"] == "Cycle_I").sum()),
                "cycle_2_crops": int((test_df["cultivation_cycle"] == "Cycle_II").sum())
            }
        },
        "secondary_loco_splits": {
            "cycle1_train_crops": len(loco_c1_train),
            "cycle1_train_parents": int(loco_c1_train["parent_image_id"].nunique()),
            "cycle2_test_crops": len(loco_c2_test),
            "cycle2_test_parents": int(loco_c2_test["parent_image_id"].nunique())
        },
        "exported_files": {
            "train_ids": str(train_path),
            "validation_ids": str(val_path),
            "test_ids": str(test_path),
            "loco_cycle1_train_ids": str(loco_c1_train_path),
            "loco_cycle2_test_ids": str(loco_c2_test_path)
        }
    }
    
    summary_path = output_dir / "split_summary.json"
    with open(summary_path, "w") as fp:
        json.dump(summary, fp, indent=2)
        
    print(f"Splits generated successfully. Summary saved to {summary_path}")
    return summary


if __name__ == "__main__":
    create_leakage_safe_splits()
