# Multimodal Machine Learning for Oyster Mushroom Maturity Prediction Using Image and Environmental Data

Research codebase for multimodal machine learning models predicting oyster mushroom maturity stages by fusing visual telemetry (camera images) and environmental sensor time-series (temperature, humidity, moisture, and air quality).

## Repository Overview
- **Dataset**: 2024 Duman et al. *Annotated Oyster Mushroom Images with Environmental Context*.
- **Comprehensive Dataset Audit**: Detailed structural, statistical, temporal, and association findings are documented in [`docs/DATASET_AUDIT.md`](docs/DATASET_AUDIT.md).
- **Dataset Inspection & Verification**: Exhaustive schema and cross-format validation findings are detailed in [`docs/DATASET_INSPECTION.md`](docs/DATASET_INSPECTION.md).
- **Formal Schema Specification**: Complete JSON schema definitions across all visual and environmental domains are in [`docs/dataset_schema.json`](docs/dataset_schema.json).
- **Data Quality & Integrity Report**: Anomaly catalog, outlier distributions, and leakage hazards are in [`docs/data_quality_report.md`](docs/data_quality_report.md).
- **Exploratory Data Analysis Report**: Comprehensive analysis with 10 publication figures is in [`reports/EDA_REPORT.md`](reports/EDA_REPORT.md).
- **Leakage-Safe Data Splitting Protocol**: Stratified group splitting and Leave-One-Cycle-Out specifications are in [`docs/DATA_SPLITTING_PROTOCOL.md`](docs/DATA_SPLITTING_PROTOCOL.md).
- **Data Preprocessing & Integration Architecture**: Cleaning rules, strictly causal matching, and feature engineering are documented in [`docs/DATA_PREPROCESSING.md`](docs/DATA_PREPROCESSING.md).
- **Data Integration & Verification Report**: Complete dataset counts, per-cycle coverage, and test results are in [`docs/DATA_INTEGRATION_REPORT.md`](docs/DATA_INTEGRATION_REPORT.md).
- **Annotation Discrepancy & Adjudication Ledger**: Detailed forensic adjudication of cross-format discrepancies is in [`docs/ANNOTATION_ADJUDICATION.md`](docs/ANNOTATION_ADJUDICATION.md).
- **Machine-Readable Dataset Inventory**: High-level dataset metadata and metrics are provided in [`docs/dataset_inventory.json`](docs/dataset_inventory.json).

## Pipeline Execution, EDA & Splitting Workflows

The modular codebase in `src/data/` automates preprocessing, EDA, and splitting:

```bash
# 1. Run the complete data integration pipeline
python3 -m src.data.pipeline

# 2. Generate all 10 publication-quality EDA figures in reports/figures/
python3 -m src.data.eda

# 3. Create reproducible leakage-safe train/validation/test splits in data/splits/
python3 -m src.data.splitting

# 4. Run automated test suite verifying pipeline and zero-leakage guarantees
python3 -m pytest tests/ -v
```

### Dataset & Split Artifacts

Outputs generated in `data/processed/`:
- `image_dataset.csv`: 8,282 crops (8,281 usable: 3,158 Mature, 5,123 Immature).
- `environment_dataset.csv`: 8,282 crops (7,636 matched; strictly zero visual inputs).
- `multimodal_dataset.csv`: 8,282 crops (7,636 matched; visual path + environmental features).
- `pipeline_summary.json`: Summary of causal matching and cleaning statistics.

Outputs generated in `data/splits/` (Parent-image grouped; zero leakage; fixed seed `42`):
- `train_ids.csv`: **5,527 crops** (72.4%, 364 parent frames | Mature: 40.2%, Immature: 59.8%).
- `validation_ids.csv`: **894 crops** (11.7%, 78 parent frames | Mature: 38.1%, Immature: 61.9%).
- `test_ids.csv`: **1,214 crops** (15.9%, 77 parent frames | Mature: 40.7%, Immature: 59.3%).
- `loco_cycle1_train_ids.csv` & `loco_cycle2_test_ids.csv`: Secondary Leave-One-Cycle-Out protocol.

## Dataset Audit Summary

| Component | Metric | Value |
| :--- | :--- | :--- |
| **Raw Images** | Total Count | 555 full-frame images ($1920 \times 1080$, JPEG) |
| **Cultivation Cycles** | Cycle I / Cycle II | Cycle I: 280 images (Jan–Mar 2023)<br>Cycle II: 275 images (Apr 2023) |
| **Maturity Crops** | Total Count | 8,282 crops (3,158 Mature [38.1%], 5,124 Immature [61.9%]) |
| **Annotation Formats** | Available | COCO JSON, Pascal VOC XML, YOLO TXT |
| **Sensor Cadence** | Sampling Frequency | Cycle I: 15.0s nominal (ESP8266)<br>Cycle II: 60.0s nominal (ESP1, ESP2, ESP3) |
| **Causal Sensor Pairing** | Within 300 Seconds ($\le 5$m) | Cycle II: 98.56% (4,450 / 4,515 crops)<br>Cycle I: 84.58% (3,186 / 3,767 crops) |

## Experimental Feasibility

- **Experiment 1 (Image-Only)**: **GO** — 8,282 high-resolution crops; requires GroupKFold on parent image ID to avoid cross-frame leakage.
- **Experiment 2 (Environmental-Only)**: **NO-GO** — Ambient chamber readings cannot resolve individual mushroom maturity within bags containing co-occurring mature and immature clusters (co-occurs in 72.8% of frames).
- **Experiment 3 (Multimodal Image + Environment)**: **GO** — Proven temporal alignment allows fusing visual embeddings with environmental time-series context.

See [`docs/DATASET_AUDIT.md`](docs/DATASET_AUDIT.md) and [`docs/DATA_INTEGRATION_REPORT.md`](docs/DATA_INTEGRATION_REPORT.md) for complete details.

