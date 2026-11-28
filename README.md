# Multimodal Machine Learning for Oyster Mushroom Maturity Prediction Using Image and Environmental Data

Research codebase for multimodal machine learning models predicting oyster mushroom maturity stages by fusing visual telemetry (camera images) and environmental sensor time-series (temperature, humidity, moisture, and air quality).

## Repository Overview
- **Dataset**: 2024 Duman et al. *Annotated Oyster Mushroom Images with Environmental Context*.
- **Comprehensive Dataset Audit**: Detailed structural, statistical, temporal, and association findings are documented in [`docs/DATASET_AUDIT.md`](docs/DATASET_AUDIT.md).
- **Dataset Inspection & Verification**: Exhaustive schema and cross-format validation findings are detailed in [`docs/DATASET_INSPECTION.md`](docs/DATASET_INSPECTION.md).
- **Formal Schema Specification**: Complete JSON schema definitions across all visual and environmental domains are in [`docs/dataset_schema.json`](docs/dataset_schema.json).
- **Data Quality & Integrity Report**: Anomaly catalog, outlier distributions, and leakage hazards are in [`docs/data_quality_report.md`](docs/data_quality_report.md).
- **Machine-Readable Dataset Inventory**: High-level dataset metadata and metrics are provided in [`docs/dataset_inventory.json`](docs/dataset_inventory.json).

## Dataset Audit Summary

| Component | Metric | Value |
| :--- | :--- | :--- |
| **Raw Images** | Total Count | 555 full-frame images ($1920 \times 1080$, JPEG) |
| **Cultivation Cycles** | Cycle I / Cycle II | Cycle I: 280 images (Jan–Mar 2023)<br>Cycle II: 275 images (Apr 2023) |
| **Maturity Crops** | Total Count | 8,282 crops (3,158 Mature [38.1%], 5,124 Immature [61.9%]) |
| **Annotation Formats** | Available | COCO JSON, Pascal VOC XML, YOLO TXT |
| **Sensor Cadence** | Sampling Frequency | Cycle I: $\sim 23$ seconds (ESP8266)<br>Cycle II: $\sim 60$ seconds (ESP1, ESP2, ESP3) |
| **Image-to-Sensor Pairing** | Within 60 Seconds | Cycle II: 97.5% (median $\Delta = 15.9$s)<br>Cycle I: 88.2% (median $\Delta = 5.2$s) |

## Experimental Feasibility

- **Experiment 1 (Image-Only)**: **GO** — 8,282 high-resolution crops; requires GroupKFold on parent image ID to avoid cross-frame leakage.
- **Experiment 2 (Environmental-Only)**: **NO-GO** — Ambient chamber readings cannot resolve individual mushroom maturity within bags containing co-occurring mature and immature clusters (co-occurs in 72.8% of frames).
- **Experiment 3 (Multimodal Image + Environment)**: **GO** — Proven temporal alignment allows fusing visual embeddings with environmental time-series context.

See [`docs/DATASET_AUDIT.md`](docs/DATASET_AUDIT.md) for complete details.
