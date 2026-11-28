# Data Integration & Verification Report

**Project Title**: Multimodal Machine Learning for Oyster Mushroom Maturity Prediction  
**Dataset**: 2024 Duman et al. *Annotated Oyster Mushroom Images with Environmental Context*  
**Date**: November 28, 2026  
**Pipeline Status**: Completed, Validated & Fully Automated  

---

## 1. Executive Summary & Verification Metrics

The data integration pipeline has unified visual crop annotations and continuous environmental sensor streams across both Cycle I and Cycle II into three canonical datasets.

### Dataset Counts & Availability Summary

| Metric / Dimension | Image-Only Dataset | Environment-Only Dataset | Multimodal Dataset |
| :--- | :--- | :--- | :--- |
| **Target Task** | Individual Crop Maturity | Individual Crop Maturity | Individual Crop Maturity |
| **Target Labels** | `Mature` or `Immature` | `Mature` or `Immature` | `Mature` or `Immature` |
| **Total Physical Crops** | **8,282** | **8,282** | **8,282** |
| **Resolved Usable Crops** | **8,281** | **7,635** (matched & usable) | **7,635** (matched & usable) |
| **Unresolved Excluded Crops** | **1** (`1675118555137_1`) | **1** (`1675118555137_1`) | **1** (`1675118555137_1`) |
| **Sensor Downtime Unmatched** | N/A (Image-only) | **646** crops (explicitly marked) | **646** crops (explicitly marked) |
| **Usable Class Distribution** | Immature: 5,123 (61.86%)<br>Mature: 3,158 (38.13%) | Immature: 4,577 (59.95%)<br>Mature: 3,058 (40.05%) | Immature: 4,577 (59.95%)<br>Mature: 3,058 (40.05%) |

---

## 2. Per-Cycle Sensor Matching Coverage

Strictly causal timestamp matching ($t_{\text{sensor}} \le t_{\text{image}}$, $\Delta t \le 300\text{ seconds}$) yielded the following coverage across cultivation cycles:

```mermaid
xychart-beta
    title "Causal Sensor Matching Coverage by Cultivation Cycle"
    x-axis ["Cycle I", "Cycle II", "Overall Dataset"]
    y-axis "Coverage Percentage (%)" 0 --> 100
    bar [84.58, 98.56, 92.20]
```

| Cultivation Cycle | Parent Images Total | Parent Images Matched | Total Crops | Matched Crops | Coverage (%) | Primary Cause of Unmatched Frames |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Cycle I** | 280 | 248 | 3,767 | **3,186** | **84.58%** | 8 recorded hardware/power dropouts in `Notes & drops.txt` |
| **Cycle II** | 275 | 271 | 4,515 | **4,450** | **98.56%** | Isolated network dropout (only 4 parent frames affected) |
| **Total / Overall** | **555** | **519** | **8,282** | **7,636** | **92.20%** | Latency $> 300$ seconds during hardware outages |

> [!NOTE]
> All 646 sensor-unmatched crops are explicitly retained in `environment_dataset.csv` and `multimodal_dataset.csv` with `matching_status = "UNMATCHED_AGE_EXCEEDED"` and `is_valid_environmental = False`. Zero records were silently discarded.

---

## 3. Strict Compliance Verification: Environment-Only Dataset

To guarantee scientific rigor in benchmarking:
1. **Zero Visual Features**: `data/processed/environment_dataset.csv` contains **no image pixels, image paths, embeddings, bounding-box coordinates, or crop dimensions** as model inputs.
2. **Permitted Identifiers**: `crop_id`, `parent_image_id`, and `image_timestamp` are retained strictly for grouping, joining, and audit traceability.
3. **Automated Assertion**: Validated via `tests/test_data_pipeline.py::test_environment_only_no_visual_features`.

---

## 4. Automated Test Suite Results

Automated validation checks were implemented in `tests/test_data_pipeline.py` using `pytest`:

```
============================= test session starts ==============================
platform darwin -- Python 3.12.5, pytest-9.2.0, pluggy-1.7.0
rootdir: /Users/apple/Downloads/oyster-mushroom-maturity-prediction

tests/test_data_pipeline.py::test_unique_crop_ids PASSED                 [ 12%]
tests/test_data_pipeline.py::test_image_paths_exist PASSED               [ 25%]
tests/test_data_pipeline.py::test_maturity_label_integrity PASSED        [ 37%]
tests/test_data_pipeline.py::test_parent_image_mappings PASSED           [ 50%]
tests/test_data_pipeline.py::test_environment_only_no_visual_features PASSED [ 62%]
tests/test_data_pipeline.py::test_causal_matching_constraints PASSED     [ 75%]
tests/test_data_pipeline.py::test_environmental_value_ranges PASSED      [ 87%]
tests/test_data_pipeline.py::test_data_leakage_grouping PASSED           [100%]

========================= 8 passed, 1 warning in 1.89s =========================
```

---

## 5. Canonical Dataset File Specifications

### 5.1 Dataset A: `data/processed/image_dataset.csv`
- **File Path**: `data/processed/image_dataset.csv`
- **Row Count**: 8,282
- **Columns**: `crop_id`, `parent_image_id`, `image_path`, `maturity_label`, `cultivation_cycle`, `adjudication_status`, `is_usable_for_training`
- **Usable Training Subset**: 8,281 crops (filters `is_usable_for_training == True`).

### 5.2 Dataset B: `data/processed/environment_dataset.csv`
- **File Path**: `data/processed/environment_dataset.csv`
- **Row Count**: 8,282
- **Columns**: `crop_id`, `parent_image_id`, `image_timestamp`, `matched_sensor_timestamp`, `sensor_time_difference_seconds`, `matching_status`, `is_valid_environmental`, `air_temperature`, `air_humidity`, `substrate_temperature`, `substrate_moisture_resistive`, `substrate_moisture_capacitive`, `co2_ppm`, `tvoc_ppb`, `vapor_pressure_deficit_kpa`, `temp_roll_mean_15m`, `temp_roll_std_15m`, `hum_roll_mean_15m`, `hum_roll_std_15m`, `temp_roll_mean_60m`, `hum_roll_mean_60m`, `maturity_label`, `cultivation_cycle`, `is_usable_for_training`
- **Usable Training Subset**: 7,635 crops (filters `is_usable_for_training == True & is_valid_environmental == True`).

### 5.3 Dataset C: `data/processed/multimodal_dataset.csv`
- **File Path**: `data/processed/multimodal_dataset.csv`
- **Row Count**: 8,282
- **Columns**: Combines all visual paths from Dataset A with all environmental features from Dataset B.
- **Usable Training Subset**: 7,635 crops.

---

## 6. Data Leakage & Cross-Validation Architecture

Because **72.79% (404 / 555)** of full camera frames contain both mature and immature mushrooms simultaneously:
1. **Never perform random splits on crops.**
2. **Stratified GroupKFold Protocol**:
   - Grouping variable: `parent_image_id`.
   - All crops from the same camera frame are strictly contained within the same fold.
   - Evaluates intra-cycle generalization without background leakage.
3. **Leave-One-Cycle-Out Protocol**:
   - Train on Cycle I (3,186 matched crops); test on Cycle II (4,450 matched crops).
   - Evaluates cross-batch, cross-seasonal, and cross-hardware generalization.

---
*Report certified by Antigravity Research Engineering.*
