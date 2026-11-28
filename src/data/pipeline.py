"""
End-to-end data integration and canonical dataset generation pipeline.
"""

import os
import json
from pathlib import Path
from typing import Dict, Any, Tuple
import pandas as pd

from src.data.labels import load_raw_image_catalog, reconcile_maturity_labels, get_default_dataset_path
from src.data.sensors import load_cleaned_cycle_1_sensors, load_cleaned_cycle_2_sensors
from src.data.matching import match_parent_images_to_sensors


def run_pipeline(
    base_path: Path = None,
    output_dir: Path = None
) -> Dict[str, Any]:
    """
    Executes the complete integration pipeline and saves:
    - data/processed/image_dataset.csv
    - data/processed/environment_dataset.csv
    - data/processed/multimodal_dataset.csv
    - data/processed/adjudication_ledger.csv
    - data/processed/pipeline_summary.json
    """
    if base_path is None:
        base_path = get_default_dataset_path()
        
    if output_dir is None:
        output_dir = Path("/Users/apple/Downloads/oyster-mushroom-maturity-prediction/data/processed")
        
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("[1/5] Loading raw images catalog and reconciling maturity labels...")
    df_raw = load_raw_image_catalog(base_path)
    df_crops, df_ledger = reconcile_maturity_labels(base_path)
    
    print(f"  Total raw images: {len(df_raw)}")
    print(f"  Total physical crops: {len(df_crops)}")
    print(f"  Resolved unanimous: {(df_crops['adjudication_status'] == 'RESOLVED_UNANIMOUS').sum()}")
    print(f"  Resolved adjudicated: {(df_crops['adjudication_status'] == 'RESOLVED_ADJUDICATED').sum()}")
    print(f"  Unresolved excluded: {(df_crops['adjudication_status'] == 'UNRESOLVED_EXCLUDED').sum()}")
    
    print("[2/5] Cleaning and normalizing environmental sensor telemetry...")
    df_s1, stats_c1 = load_cleaned_cycle_1_sensors(base_path)
    df_s2, stats_c2 = load_cleaned_cycle_2_sensors(base_path)
    print(f"  Cycle I sensor rows: {len(df_s1):,}")
    print(f"  Cycle II sensor rows: {len(df_s2):,}")
    
    print("[3/5] Performing strictly causal (past-only) timestamp matching on parent images...")
    df_matched_parents = match_parent_images_to_sensors(df_raw, df_s1, df_s2, max_age_seconds=300.0)
    matched_counts = df_matched_parents["matching_status"].value_counts().to_dict()
    print(f"  Parent image matching status: {matched_counts}")
    
    # Broadcast parent environmental telemetry to crops
    print("[4/5] Merging environmental context to crop-level records...")
    df_crops_merged = df_crops.merge(
        df_matched_parents.drop(columns=["cultivation_cycle"]), # avoid collision
        on="parent_image_id",
        how="left"
    )
    
    # Construct Dataset A: image_dataset.csv
    df_image_dataset = df_crops[[
        "crop_id",
        "parent_image_id",
        "image_path",
        "canonical_maturity_label",
        "cultivation_cycle",
        "adjudication_status",
        "is_usable_for_training"
    ]].rename(columns={"canonical_maturity_label": "maturity_label"})
    
    # Construct Dataset B: environment_dataset.csv
    # STRICT COMPLIANCE: No image paths, visual pixels, bounding box coordinates or visual features!
    env_feature_cols = [
        "air_temperature",
        "air_humidity",
        "substrate_temperature",
        "substrate_moisture_resistive",
        "substrate_moisture_capacitive",
        "co2_ppm",
        "tvoc_ppb",
        "vapor_pressure_deficit_kpa",
        "temp_roll_mean_15m",
        "temp_roll_std_15m",
        "hum_roll_mean_15m",
        "hum_roll_std_15m",
        "temp_roll_mean_60m",
        "hum_roll_mean_60m"
    ]
    
    df_env_dataset = df_crops_merged[[
        "crop_id",
        "parent_image_id",
        "image_timestamp",
        "matched_sensor_timestamp",
        "sensor_time_difference_seconds",
        "matching_status",
        "is_valid_environmental",
        *env_feature_cols,
        "canonical_maturity_label",
        "cultivation_cycle",
        "is_usable_for_training"
    ]].rename(columns={"canonical_maturity_label": "maturity_label"})
    
    # Construct Dataset C: multimodal_dataset.csv
    df_multimodal_dataset = df_crops_merged[[
        "crop_id",
        "parent_image_id",
        "image_path",
        "image_timestamp",
        "matched_sensor_timestamp",
        "sensor_time_difference_seconds",
        "matching_status",
        "is_valid_environmental",
        *env_feature_cols,
        "canonical_maturity_label",
        "cultivation_cycle",
        "adjudication_status",
        "is_usable_for_training"
    ]].rename(columns={"canonical_maturity_label": "maturity_label"})
    
    print("[5/5] Exporting datasets to disk...")
    img_csv_path = output_dir / "image_dataset.csv"
    env_csv_path = output_dir / "environment_dataset.csv"
    multi_csv_path = output_dir / "multimodal_dataset.csv"
    ledger_csv_path = output_dir / "adjudication_ledger.csv"
    
    df_image_dataset.to_csv(img_csv_path, index=False)
    df_env_dataset.to_csv(env_csv_path, index=False)
    df_multimodal_dataset.to_csv(multi_csv_path, index=False)
    df_ledger.to_csv(ledger_csv_path, index=False)
    
    # Coverage metrics
    c1_total_crops = len(df_crops[df_crops["cultivation_cycle"] == "Cycle_I"])
    c1_matched_crops = len(df_crops_merged[(df_crops_merged["cultivation_cycle"] == "Cycle_I") & (df_crops_merged["matching_status"] == "MATCHED")])
    
    c2_total_crops = len(df_crops[df_crops["cultivation_cycle"] == "Cycle_II"])
    c2_matched_crops = len(df_crops_merged[(df_crops_merged["cultivation_cycle"] == "Cycle_II") & (df_crops_merged["matching_status"] == "MATCHED")])
    
    summary = {
        "total_crops": len(df_crops),
        "resolved_training_crops": int(df_crops["is_usable_for_training"].sum()),
        "unresolved_excluded_crops": int((~df_crops["is_usable_for_training"]).sum()),
        "total_raw_images": len(df_raw),
        "parent_images_matched": int((df_matched_parents["matching_status"] == "MATCHED").sum()),
        "parent_images_unmatched": int((df_matched_parents["matching_status"] != "MATCHED").sum()),
        "crops_environmental_matched": int((df_crops_merged["matching_status"] == "MATCHED").sum()),
        "crops_environmental_unmatched": int((df_crops_merged["matching_status"] != "MATCHED").sum()),
        "cycle_1_crops": {
            "total": c1_total_crops,
            "matched": c1_matched_crops,
            "coverage_pct": round(c1_matched_crops / c1_total_crops * 100, 2)
        },
        "cycle_2_crops": {
            "total": c2_total_crops,
            "matched": c2_matched_crops,
            "coverage_pct": round(c2_matched_crops / c2_total_crops * 100, 2)
        },
        "class_distributions": {
            "image_dataset_usable": df_image_dataset[df_image_dataset["is_usable_for_training"]]["maturity_label"].value_counts().to_dict(),
            "environment_dataset_matched_usable": df_env_dataset[(df_env_dataset["is_usable_for_training"]) & (df_env_dataset["is_valid_environmental"])]["maturity_label"].value_counts().to_dict(),
            "multimodal_dataset_matched_usable": df_multimodal_dataset[(df_multimodal_dataset["is_usable_for_training"]) & (df_multimodal_dataset["is_valid_environmental"])]["maturity_label"].value_counts().to_dict()
        },
        "exported_files": {
            "image_dataset": str(img_csv_path),
            "environment_dataset": str(env_csv_path),
            "multimodal_dataset": str(multi_csv_path),
            "adjudication_ledger": str(ledger_csv_path)
        }
    }
    
    summary_path = output_dir / "pipeline_summary.json"
    with open(summary_path, "w") as fp:
        json.dump(summary, fp, indent=2)
        
    print(f"Pipeline executed successfully. Outputs saved in {output_dir}")
    return summary


if __name__ == "__main__":
    run_pipeline()
