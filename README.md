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

## Image-Only Maturity Classifier (MobileNetV3-Small)

The first of our three core models is a deep learning computer-vision classifier predicting individual oyster mushroom maturity (`Mature` vs `Immature`) exclusively from RGB crop images.

- **Architecture**: `MobileNetV3-Small` backbone (ImageNet pre-trained) with custom projection and 2-class softmax head (976K total parameters, 9.0 MB checkpoint).
- **Leakage-Safe Feature Isolation**: Evaluates strictly on crop image pixels; uses zero sensor readings, temporal metadata, or parent image IDs.
- **Two-Phase Transfer Learning**: Phase 1 head pre-training ($\eta = 10^{-3}$) followed by Phase 2 backbone top-layer fine-tuning ($\eta = 10^{-4}$) with early stopping on validation loss.
- **Technical Report**: Full empirical documentation and error analysis in [`reports/IMAGE_MODEL_REPORT.md`](reports/IMAGE_MODEL_REPORT.md).

### Benchmark Test Results (Quarantined Test Set, $N = 1,214$ crops)

| Metric | Test Set Score | Description |
| :--- | :---: | :--- |
| **Accuracy** | **86.49%** | 1,050 / 1,214 correct classifications |
| **Balanced Accuracy** | **86.36%** | Arithmetic mean of per-class recalls |
| **Macro F1-Score** | **0.8610** | Unweighted mean of class F1-scores |
| **Weighted F1-Score** | **0.8653** | Support-weighted mean F1-score |
| **ROC-AUC** | **0.9329** | Receiver Operating Characteristic Area |
| **PR-AUC** | **0.8852** | Precision-Recall Area (baseline: 40.69%) |
| **Brier Score** | **0.0990** | Mean squared probability calibration error |
| **Immature (F1 / Rec / Prec)** | **0.8843 / 0.8708 / 0.8983** | Support: 720 crops |
| **Mature (F1 / Rec / Prec)** | **0.8376 / 0.8563 / 0.8198** | Support: 494 crops |

Confusion Matrix: `[[627, 93], [71, 423]]` (627 TN, 93 FP, 71 FN, 423 TP).

### Model Training & Standalone Inference

```bash
# Train the image classifier (Phase 1 pretraining + Phase 2 fine-tuning + single-shot test evaluation)
python3 -m src.training.train_image

# Run the complete test suite (40 automated tests verifying data pipeline, splits, image model, and environment model)
PYTHONPATH="$(pwd)/.local_packages:$PYTHONPATH" pytest tests/ -v
```

```python
# Standalone inference on an individual mushroom crop image
from src.inference.image_predictor import predict_image

result = predict_image("Annotated Oyster Mushroom Images/Maturity Labelled Images and Annotation Files/Mature/1673327431124_6.jpg")
print(result)
# Output:
# {
#   'predicted_class': 'Mature',
#   'mature_probability': 0.9421,
#   'immature_probability': 0.0579,
#   'confidence': 0.9421,
#   'image_path': '...'
# }
```

## Environment-Only Maturity Classifier (HistGradientBoosting)

The second core model is a tabular classifier predicting individual oyster mushroom maturity (`Mature` vs `Immature`) exclusively from microclimate telemetry streams without visual features.

- **Architecture**: `HistGradientBoostingClassifier` trained on 11 cross-cycle environmental variables (air temperature, humidity, substrate temperature, resistive substrate moisture, VPD, and 15m/60m rolling statistics).
- **Leakage Prevention**: Strictly zero visual features, timestamps, parent frame IDs, or crop IDs. CO2 and TVOC are excluded because their availability is restricted to Cycle II.
- **The Mixed-Frame Bottleneck**: 72.8% of camera frames contain co-occurring mature and immature mushrooms on the same bag. Identical sensor inputs map to opposing labels, capping ambient classification at frame majority proportions. On pure frames, the model achieves **92.31% accuracy and 0.9181 ROC-AUC**; on mixed frames, accuracy is **64.52%**.
- **Technical Report**: Full documentation, feature importance, and diagnostic ablations in [`reports/ENVIRONMENT_MODEL_REPORT.md`](reports/ENVIRONMENT_MODEL_REPORT.md).

### Comparative Benchmark Results (Quarantined Test Set, $N = 1,214$ crops)

| Benchmark Model | Input Modality | Test Accuracy | Balanced Acc | Macro F1 | Weighted F1 | ROC-AUC | PR-AUC | Brier Score |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Majority Baseline** | Class Prior (Constant) | 59.31% | 50.00% | 0.3723 | 0.4426 | 0.5000 | 0.4069 | 0.4069 |
| **Logistic Regression** | 11 Environmental Features | 59.72% | 59.72% | 0.5971 | 0.5973 | 0.6359 | 0.4795 | 0.2391 |
| **Environment-Only (Selected)** | **11 Environmental Features** | **66.31%** | **64.70%** | **0.6481** | **0.6616** | **0.6786** | **0.5653** | **0.2260** |
| **Image-Only Classifier** | **RGB Crop Pixels ($224 \times 224 \times 3$)** | **86.49%** | **86.36%** | **0.8610** | **0.8653** | **0.9329** | **0.8852** | **0.0990** |

### Environment Model Training & Standalone Inference

```bash
# Train the environmental classifier and evaluate on the test set
python3 -m src.training.train_environment
```

```python
# Standalone inference from sensor readings alone (no image or metadata needed)
from src.inference.environment_predictor import predict_environment

sensor_readings = {
    "air_temperature": 21.4,
    "air_humidity": 89.2,
    "substrate_temperature": 20.8,
    "substrate_moisture_resistive": 450.0,
    "vapor_pressure_deficit_kpa": 0.28,
    "temp_roll_mean_15m": 21.3,
    "temp_roll_std_15m": 0.12,
    "hum_roll_mean_15m": 89.0,
    "hum_roll_std_15m": 0.45,
    "temp_roll_mean_60m": 21.1,
    "hum_roll_mean_60m": 88.7,
}

result = predict_environment(sensor_readings)
print(result)
# Output:
# {
#   'predicted_class': 'Mature',
#   'mature_probability': 0.6842,
#   'immature_probability': 0.3158,
#   'confidence': 0.6842,
#   'features_used': ['air_temperature', ...]
# }
```

## Experimental Feasibility Summary

- **Experiment 1 (Image-Only)**: **COMPLETED** — **86.49%** test accuracy on quarantined benchmark partition. Provides primary individual crop morphology discrimination.
- **Experiment 2 (Environmental-Only)**: **COMPLETED** — **66.31%** test accuracy (+7.00% lift over majority baseline). Intrinsic ceiling imposed by 72.8% mixed-frame co-occurrence; highly accurate on pure flush frames (92.31% accuracy).
- **Experiment 3 (Multimodal Image + Environment)**: **READY FOR INTEGRATION** — Fusing MobileNetV3 visual features with microclimate telemetry to measure environmental lift over the image-only baseline.

See [`reports/ENVIRONMENT_MODEL_REPORT.md`](reports/ENVIRONMENT_MODEL_REPORT.md), [`reports/IMAGE_MODEL_REPORT.md`](reports/IMAGE_MODEL_REPORT.md), and [`reports/EDA_REPORT.md`](reports/EDA_REPORT.md) for complete details.



