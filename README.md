<div align="center">

# Oyster Mushroom Maturity Prediction

**Multimodal Machine Learning for Oyster Mushroom Maturity Prediction Using Image and Environmental Data**

A rigorous, reproducible research and machine learning framework that evaluates individual crop maturity stages (`Mature` vs. `Immature`) using computer vision, environmental telemetry, and multimodal late-fusion deep learning architectures on the 2024 Duman et al. dataset.

---

[![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.18-FF6F00?style=flat-square&logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.6-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Tests](https://img.shields.io/badge/Tests-50%20Passed-brightgreen?style=flat-square)](tests/)
[![Validation](https://img.shields.io/badge/Evaluation-Leakage--Safe%20Group%20Split-8A2BE2?style=flat-square)](docs/DATA_SPLITTING_PROTOCOL.md)

</div>

<br />

## 1. Benchmark Synthesis: Three-Model Comparative Study

All three modeling paradigms were trained, tuned, and evaluated on an identical **common group-split benchmark** ($N = 7,635$ samples: $5,527$ train, $894$ validation, $1,214$ test), strictly grouped by `parent_image_id` to guarantee zero spatial-temporal information leakage. The quarantined test partition ($N = 1,214$) was evaluated strictly once:

| Metric | Majority Baseline | Environment-Only (`HistGB`) | Image-Only (`MobileNetV3`) | Multimodal Fusion (Ours) |
| :--- | :---: | :---: | :---: | :---: |
| **Test Accuracy** | 59.31% | 66.31% | **86.49%** | **86.33%** |
| **Balanced Accuracy** | 50.00% | 64.70% | **86.36%** | **86.12%** |
| **Macro F1-Score** | 0.3723 | 0.6481 | **0.8610** | **0.8591** |
| **Weighted F1-Score** | 0.4426 | 0.6616 | **0.8653** | **0.8636** |
| **ROC-AUC** | 0.5000 | 0.6786 | **0.9329** | **0.9301** |
| **PR-AUC** | 0.4069 | 0.5653 | **0.8852** | **0.8677** |
| **Brier Score** | 0.4069 | 0.2260 | **0.0990** | **0.1004** |
| **Mature F1 / Rec / Prec** | 0.00 / 0.0% / 0.0% | 0.5753 / 56.07% / 59.06% | **0.8376** / **85.63%** / 81.98% | 0.8350 / 85.02% / **82.03%** |
| **Immature F1 / Rec / Prec** | 0.7446 / 100.0% / 59.31% | 0.7208 / 73.33% / 70.87% | **0.8843** / 87.08% / **89.83%** | 0.8833 / **87.22%** / 89.46% |

> [!NOTE]
> **Key Scientific Finding**: While multimodal fusion achieves strong performance (86.33% accuracy, 0.9301 ROC-AUC) and enhances stability on Cycle I (+0.56% accuracy lift over image-only), it does not drastically outperform image-only classification aggregate-wide. 72.8% of frames contain mature and immature mushrooms simultaneously on the same substrate block; ambient chamber telemetry cannot resolve intra-frame morphological divergence between neighboring caps.

---

## 2. Multimodal Fusion Architecture

The multimodal model fuses high-capacity visual embeddings from individual crop images with chamber-level environmental telemetry:

```mermaid
flowchart TD
    subgraph Inputs ["Dual Modality Ingestion"]
        Img["Crop RGB Image (224 x 224 x 3)"]
        Sensors["11 Environmental Features (Z-Score Scaled)"]
    end

    subgraph VisualBranch ["Visual Representation Branch"]
        Aug["Augmentation (Flip, Rotation, Contrast)"]
        Backbone["MobileNetV3-Small Backbone (Pretrained ImageNet)"]
        Pool["GlobalAveragePooling2D"]
        Vf["Dense(64, ReLU) + LayerNorm + Dropout(0.3)"]
        Img --> Aug --> Backbone --> Pool --> Vf
    end

    subgraph EnvBranch ["Environmental MLP Branch"]
        Ef1["Dense(32, ReLU) + BatchNorm + Dropout(0.2)"]
        Ef2["Dense(16, ReLU) + BatchNorm"]
        Sensors --> Ef1 --> Ef2
    end

    subgraph FusionHead ["Multimodal Late Fusion Head"]
        Concat["Concatenation Layer (64 + 16 = 80-dim)"]
        FusedDense["Dense(32, ReLU) + Dropout(0.3)"]
        Output["Dense(2, Softmax) -> [P(Immature), P(Mature)]"]
        Vf --> Concat
        Ef2 --> Concat
        Concat --> FusedDense --> Output
    end
```

### Input Features & Leakage Guarantees
- **Visual Stream**: RGB mushroom crop image scaled to $224 \times 224 \times 3$.
- **Approved Environmental Telemetry (11 Cross-Cycle Features)**:
  - `air_temperature`, `air_humidity`, `substrate_temperature`, `substrate_moisture_resistive`, `vapor_pressure_deficit_kpa`
  - Rolling metrics: `temp_roll_mean_15m`, `temp_roll_std_15m`, `hum_roll_mean_15m`, `hum_roll_std_15m`, `temp_roll_mean_60m`, `hum_roll_mean_60m`
- **Strictly Excluded**: CO2, TVOC, capacitive moisture (unavailable in Cycle I), timestamps, and parent/crop identifiers.

---

## 3. Repository Structure

```
├── app.py                                # Streamlit Web Dashboard entrypoint
├── pages/                                # Multi-page interactive prediction modules
│   ├── 1_Image_Prediction.py             # 📷 Standalone visual crop maturity inference
│   ├── 2_Environment_Prediction.py       # 🌡️ 11-feature microclimate sensor telemetry inference
│   ├── 3_Multimodal_Prediction.py        # 🔬 Synchronized visual + environmental fusion
│   └── 4_Model_Comparison.py             # ⚖️ Head-to-head 3-model comparative evaluation
├── assets/                               # Web application icons and benchmark sample crops
├── configs/
│   ├── image_model.yaml / .json          # Image-only hyperparameters & paths
│   ├── environment_model.yaml / .json    # Environment-only hyperparameters & features
│   └── multimodal_model.yaml / .json     # Multimodal fusion architecture & training configs
├── data/
│   ├── splits/                           # Common benchmark split IDs (train, val, test)
│   └── processed/                        # Canonical dataset Parquet & metadata
├── models/
│   ├── image_model/                      # Best Image-Only checkpoint (.keras)
│   ├── environment_model/                # Best Environment-Only model (.joblib)
│   └── multimodal_model/                 # Best Multimodal checkpoint (.keras) & preprocessor (.joblib)
├── reports/
│   ├── MULTIMODAL_MODEL_REPORT.md        # Definitive Multimodal benchmark report
│   ├── IMAGE_MODEL_REPORT.md             # Image-only baseline report
│   ├── ENVIRONMENT_MODEL_REPORT.md       # Environment-only baseline report
│   ├── EDA_REPORT.md                     # Exploratory Data Analysis report
│   ├── multimodal_training_history.json  # Serialized multimodal training history & metrics
│   └── figures/                          # Publication-ready diagnostic plots
│       └── multimodal/                   # ROC/PR curves, confusion matrices, 3-model bar chart
├── requirements.txt                      # Application and project dependencies
├── src/
│   ├── app/                              # Web application components, utilities & cached loader
│   ├── data/                             # Data pipeline, alignment, and splitting modules
│   ├── models/                           # Model definitions (image, env, multimodal)
│   ├── training/                         # Two-stage training pipelines
│   └── inference/                        # Production predictors & API wrappers
└── tests/                                # 62 comprehensive unit and integration tests
```

---

## 4. Quickstart & Web Application

### 1. Launch the Streamlit Web Dashboard

```bash
# Install dependencies
pip install -r requirements.txt

# Launch interactive web application
streamlit run app.py
```

The application opens locally at `http://localhost:8501` featuring:
- **System Overview**: Interactive benchmark metrics and late-fusion architecture diagrams.
- **📷 Image-Only**: Upload or select benchmark crop samples with morphological diagnosis.
- **🌡️ Environment-Only**: 11-sensor input form with empirical condition presets and theoretical ceiling callouts.
- **🔬 Multimodal Fusion**: Synchronous visual + telemetry prediction with dual-modality probability gauges.
- **⚖️ Model Comparison**: Head-to-head side-by-side comparison across all 3 models with Plotly charts and divergence explanations.

### 2. Run Automated Test Suite

```bash
# Execute all 62 unit and integration tests across data, models, and web application
pytest tests/ -v
```

### 3. Run Multimodal Model Training

```bash
# Execute two-stage multimodal training and quarantined test evaluation
python3 -m src.training.train_multimodal --config configs/multimodal_model.yaml
```

### 3. Python Inference Example

```python
from src.inference.multimodal_predictor import predict_multimodal

# Single sample inference combining image crop and environmental readings
result = predict_multimodal(
    image_path="data/raw/crops/crop_000123.jpg",
    environment_readings={
        "air_temperature": 21.8,
        "air_humidity": 88.5,
        "substrate_temperature": 21.2,
        "substrate_moisture_resistive": 412.0,
        "vapor_pressure_deficit_kpa": 0.31,
        "temp_roll_mean_15m": 21.7,
        "temp_roll_std_15m": 0.08,
        "hum_roll_mean_15m": 88.3,
        "hum_roll_std_15m": 0.25,
        "temp_roll_mean_60m": 21.6,
        "hum_roll_mean_60m": 88.0,
    }
)

print(f"Predicted Stage: {result['predicted_class']}")
print(f"Mature Confidence: {result['mature_confidence']:.2%}")
print(f"Class Probabilities: {result['probabilities']}")
```

---

## 5. Research Documentation Suite

| Document | Focus Area | Description |
| :--- | :--- | :--- |
| [`reports/MULTIMODAL_MODEL_REPORT.md`](reports/MULTIMODAL_MODEL_REPORT.md) | **Multimodal Benchmark** | Three-model synthesis, 6 research questions answered, cycle & frame breakdowns. |
| [`reports/IMAGE_MODEL_REPORT.md`](reports/IMAGE_MODEL_REPORT.md) | **Image-Only Benchmark** | MobileNetV3-Small transfer learning, training dynamics, error analysis. |
| [`reports/ENVIRONMENT_MODEL_REPORT.md`](reports/ENVIRONMENT_MODEL_REPORT.md) | **Environment Benchmark** | HistGB model, feature importance, and mixed-frame theoretical ceiling. |
| [`reports/EDA_REPORT.md`](reports/EDA_REPORT.md) | **Exploratory Analysis** | Class distributions, temporal coverage, correlation analysis, and 10 figures. |
| [`docs/DATA_SPLITTING_PROTOCOL.md`](docs/DATA_SPLITTING_PROTOCOL.md) | **Splitting Protocol** | Mathematical formulation of group-stratified parent image splits. |
| [`docs/DATA_INTEGRATION_REPORT.md`](docs/DATA_INTEGRATION_REPORT.md) | **Data Pipeline** | Bounding box reconciliation, causal environmental matching, and adjudication. |

---

<div align="center">
<sub>Designed & Maintained for Multimodal Agricultural ML Research</sub>
</div>
