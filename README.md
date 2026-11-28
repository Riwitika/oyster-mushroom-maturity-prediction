<div align="center">

# 🍄 Oyster Mushroom Maturity Prediction

**Multimodal Deep Learning for Crop Maturity Forecasting via Visual & Microclimate Fusion**

A rigorous research and machine learning framework that predicts oyster mushroom growth stages and optimal harvest windows by fusing visual telemetry (canopy image sequences) with asynchronous environmental sensor time-series (temperature, humidity, moisture, and CO2 air quality).

---

[![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Multimodal%20Fusion-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Computer Vision](https://img.shields.io/badge/Computer%20Vision-CNN%20Backbones-00599C?style=flat-square&logo=opencv&logoColor=white)](https://opencv.org/)
[![Time-Series](https://img.shields.io/badge/Time--Series-Temporal%20Sensors-4CAF50?style=flat-square)](https://pandas.pydata.org/)
[![Validation](https://img.shields.io/badge/Evaluation-Leakage--Safe%20LOCO-8A2BE2?style=flat-square)](docs/DATA_SPLITTING_PROTOCOL.md)

</div>

<br />

## 🌟 Overview

Harvesting oyster mushrooms (*Pleurotus ostreatus*) at peak maturity is critical: harvesting too early sacrifices yield, while harvesting late causes spore shedding, cap curling, and rapid post-harvest degradation. 

Traditional image-only classifiers struggle under variable canopy lighting, occlusion, and non-linear growth rates. This framework introduces **multimodal sensory fusion**:
1. **Visual Stream:** Captures morphological maturation (cap diameter curvature, gill development, color gradation).
2. **Environmental Stream:** Ingests localized ambient temperature, relative humidity, substrate moisture, and atmospheric CO2 concentration.
3. **Causal Alignment:** Strictly causal forward-fill and windowed temporal alignment preventing data leakage across flushes.

---

## 🏗️ Multimodal Fusion Architecture

```mermaid
flowchart TD
    subgraph InputStreams["📥 Multimodal Ingestion"]
        Img[Canopy RGB Image<br/>224 x 224 x 3]
        Sensors[Time-Series Telemetry<br/>Temp, Humidity, CO2, Moisture]
    end

    subgraph FeatureEncoders["🧠 Feature Encoders"]
        Img --> ResNet[Vision Backbone<br/>Pretrained CNN / ViT]
        Sensors --> Temporal[Temporal Encoder<br/>1D-CNN / Bi-LSTM / GRU]
        ResNet --> Vf[Visual Embedding Vector]
        Temporal --> Sf[Sensor Embedding Vector]
    end

    subgraph FusionHead["🔀 Multimodal Fusion & Classification"]
        Vf & Sf --> Concat[Cross-Modal Attention / Late Fusion]
        Concat --> Dense[Dense Classification MLP]
        Dense --> Output[Predicted Maturity Stage & Harvest Window]
    end

    style InputStreams fill:#0f172a,stroke:#38bdf8,color:#f8fafc
    style FeatureEncoders fill:#1e1b4b,stroke:#a855f7,color:#f8fafc
    style FusionHead fill:#1c1917,stroke:#10b981,color:#f8fafc
```

---

## 🔬 Rigorous Validation & Methodology

- **Leakage-Safe Protocol:** Strict **Leave-One-Cycle-Out (LOCO)** cross-validation. Flushes/cycles are completely separated into distinct folds to prevent temporal autocorrelation leakage.
- **Strictly Causal Matching:** Sensor telemetry is matched to image timestamps only looking backwards within a fixed causal integration window ($t - \Delta t \le t_{sensor} \le t$).
- **Dataset Audit & Schema:** Complete JSON schema definitions, anomaly cataloging, and outlier distribution adjudication across all modalities.

---

## 📂 Research Documentation Suite

| Document | Focus Area | Key Contributions |
|:---|:---|:---|
| [`docs/DATASET_AUDIT.md`](docs/DATASET_AUDIT.md) | **Audit & Statistics** | Comprehensive structural, temporal, and association findings. |
| [`docs/DATASET_INSPECTION.md`](docs/DATASET_INSPECTION.md) | **Verification** | Exhaustive cross-format schema validation. |
| [`docs/DATA_SPLITTING_PROTOCOL.md`](docs/DATA_SPLITTING_PROTOCOL.md) | **Protocol** | Stratified group and LOCO split mathematical specifications. |
| [`docs/DATA_PREPROCESSING.md`](docs/DATA_PREPROCESSING.md) | **Integration** | Causal alignment rules, missing-value imputation, feature engineering. |
| [`reports/EDA_REPORT.md`](reports/EDA_REPORT.md) | **Exploration** | 10 publication-quality exploratory figures and correlation matrices. |

---

## 💻 Tech Stack

- **Deep Learning:** PyTorch, Torchvision, Scikit-Learn.
- **Data Engineering:** NumPy, Pandas, SciPy, Pillow, OpenCV.
- **Validation & Metrics:** Matplotlib, Seaborn, JSON Schema.

---

## 🚀 Quickstart

### 1. Environment Setup

```bash
git clone https://github.com/Riwitika/oyster-mushroom-maturity-prediction.git
cd oyster-mushroom-maturity-prediction

# Create isolated environment
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

### 2. Verify Data Schemas & Integration

```bash
# Run schema and dataset integrity tests
pytest tests/
```

### 3. Model Training & Evaluation

```bash
# Run baseline multimodal training with LOCO evaluation
python src/train.py --config configs/multimodal_fusion.yaml
```

---

<div align="center">
<sub>Designed & Maintained by <a href="https://github.com/Riwitika">Riwitika</a></sub>
</div>
