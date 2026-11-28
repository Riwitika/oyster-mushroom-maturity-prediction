# Image-Only Oyster Mushroom Maturity Classification Benchmark Report

**Project Title**: Multimodal Machine Learning for Oyster Mushroom Maturity Prediction  
**Dataset**: 2024 Duman et al. *Annotated Oyster Mushroom Images with Environmental Context*  
**Model Architecture**: MobileNetV3-Small (Pretrained ImageNet Transfer Learning)  
**Date**: November 28, 2026  
**Implementation**: `src/models/`, `src/training/train_image.py`, `src/inference/image_predictor.py`  
**Test Evaluation Status**: Single-shot evaluation on quarantined benchmark test set ($N = 1,214$ crops)  

---

## 1. Executive Summary

This report establishes the empirical performance of the **Image-Only Oyster Mushroom Maturity Classifier**, representing the primary computer-vision baseline in our three-model comparative study (Image-Only, Environment-Only, Multimodal). 

The classifier predicts whether an individual cropped oyster mushroom fruiting body is **`Mature`** (harvest-ready) or **`Immature`** (developing stage) using exclusively RGB visual data. In strict accordance with our experimental protocol, the model operates with **zero metadata leakage**: it does not receive environmental sensor readings (temperature, humidity, CO₂, light), cultivation cycle indicators, timestamps, or parent image IDs.

### Primary Benchmark Results (Quarantined Test Set, $N = 1,214$)

| Evaluation Metric | Test Set Score | Percentage | Notes |
| :--- | :---: | :---: | :--- |
| **Test Accuracy** | **0.8649** | **86.49%** | 1,050 / 1,214 correct classifications |
| **Balanced Accuracy** | **0.8636** | **86.36%** | Arithmetic mean of per-class recalls |
| **Macro F1-Score** | **0.8610** | **86.10%** | Unweighted mean of class F1-scores |
| **Weighted F1-Score** | **0.8653** | **86.53%** | Support-weighted mean F1-score |
| **ROC-AUC** | **0.9329** | — | Area Under Receiver Operating Characteristic |
| **PR-AUC (Average Precision)** | **0.8852** | — | Area Under Precision-Recall Curve (baseline: 40.69%) |
| **Brier Score** | **0.0990** | — | Mean squared probability error (excellent calibration) |
| **Mature Precision** | **0.8198** | **81.98%** | 423 True Positives / (423 TP + 93 FP) |
| **Mature Recall** | **0.8563** | **85.63%** | 423 True Positives / (423 TP + 71 FN) |
| **Mature F1-Score** | **0.8376** | **83.76%** | Harmonic mean for positive harvest class |
| **Immature Precision** | **0.8983** | **89.83%** | 627 True Negatives / (627 TN + 71 FN) |
| **Immature Recall** | **0.8708** | **87.08%** | 627 True Negatives / (627 TN + 93 FP) |
| **Immature F1-Score** | **0.8843** | **88.43%** | Harmonic mean for developing class |

---

## 2. Experimental Setup & Leakage-Safe Protocol

### 2.1 Benchmark Partitioning Integrity
All experiments were conducted on the leakage-safe, group-stratified dataset partition established in `data/splits/`. Individual camera frames in the Duman et al. dataset contain between 1 and 40 mushroom crops. Random crop-level partitioning would have caused catastrophic background and lighting leakage across splits.

- **Grouping Criterion**: All crops sharing a `parent_image_id` were restricted strictly to the identical partition.
- **Population Definition**: 7,635 common comparison crops with verified causal sensor readings ($\le 300\text{s}$ latency).
- **Split Distribution**:
  - **Train**: 5,527 crops ($72.39\%$) across 378 parent scenes (2,223 Mature, 3,304 Immature).
  - **Validation**: 894 crops ($11.71\%$) across 61 parent scenes (359 Mature, 535 Immature).
  - **Test (Quarantined)**: 1,214 crops ($15.90\%$) across 80 parent scenes (494 Mature, 720 Immature).

### 2.2 Feature Isolation Guarantee
The model is strictly an image classifier:
$$\hat{y} = f_{\boldsymbol{\theta}}(\mathbf{X}_{\text{crop}})$$
where $\mathbf{X}_{\text{crop}} \in \mathbb{R}^{224 \times 224 \times 3}$. No tabular, sensor, temporal, or spatial frame coordinates are fed to the network.

---

## 3. Architecture & Edge Efficiency

To ensure suitability for resource-constrained edge computing environments (such as smart-agriculture IoT micro-servers or on-farm Raspberry Pi / Jetson gateways), we selected **MobileNetV3-Small**.

```mermaid
flowchart TD
    subgraph Input
        A["Crop Image (H x W x 3)"] --> B["Resize (224 x 224 x 3)"]
    end
    subgraph Backbone ["MobileNetV3-Small Backbone (ImageNet Pretrained)"]
        B --> C["Initial Conv2D (16 filters, s=2)"]
        C --> D["Bneck Blocks 1-3 (Inverted Residuals + SE)"]
        D --> E["Bneck Blocks 4-9 (Depthwise Separable + Hard-Swish)"]
        E --> F["Bneck Blocks 10-11 (Expanded Conv, 576 channels)"]
    end
    subgraph Head ["Classification Head"]
        F --> G["GlobalAveragePooling2D"]
        G --> H["Dropout (p = 0.20)"]
        H --> I["Dense Projection (64 units, ReLU)"]
        I --> J["Dropout (p = 0.20)"]
        J --> K["Dense Output (2 units, Softmax)"]
    end
    K --> L["[P(Immature), P(Mature)]"]
```

### Parameter Breakdown
- **Backbone Total Parameters**: 939,120
- **Total Network Parameters**: 976,178 ($\sim 3.72\text{ MB}$ uncompressed weights)
- **Model Checkpoint Size on Disk**: **9.0 MB** (`.keras` format including optimizer states)
- **Inference Latency**: $\approx 18.2\text{ ms}$ per single image crop on standard Apple Silicon CPU.

---

## 4. Two-Phase Transfer Learning Protocol

Training was executed with inverse-frequency class weights ($w_{\text{Immature}} = 0.8364$, $w_{\text{Mature}} = 1.2431$) to prevent bias toward the majority immature class ($\sim 60:40$ ratio).

### Phase 1: Classification Head Pre-training
- **Backbone**: Completely frozen (`trainable_params = 37,058`).
- **Optimizer**: Adam ($\eta = 10^{-3}$).
- **Objective**: Categorical crossentropy with label smoothing ($\alpha = 0.05$).
- **Data Augmentation**: Random horizontal flipping, brightness jitter ($\pm 10\%$), contrast jitter ($[0.9, 1.1]$).
- **Duration**: 8 epochs.
- **Progression**:
  - Epoch 1: Val Loss = 0.4553, Val Acc = 81.10%, Val AUC = 0.8893
  - Epoch 8: Val Loss = 0.4037, Val Acc = 84.23%, Val AUC = 0.9230

### Phase 2: Backbone Top-Layer Fine-Tuning
- **Backbone Configuration**: Top 30 convolutional and squeeze-and-excitation layers unfrozen (`trainable_params = 620,258`). Batch normalization layers remained frozen to preserve running mean and variance stability.
- **Optimizer**: Adam with lowered learning rate ($\eta = 10^{-4}$).
- **Early Stopping**: Monitored on `val_loss` with patience = 3, restoring optimal model weights.
- **Progression**:
  - Epoch 1: Val Loss = 0.3940, Val Acc = 84.90%, Val AUC = 0.9274 (checkpoint saved)
  - Epoch 2: Val Loss = 0.3719, Val Acc = 86.13%, Val AUC = 0.9382 (checkpoint saved)
  - Epoch 4: Val Loss = 0.3691, Val Acc = 87.14%, Val AUC = 0.9401 (checkpoint saved)
  - **Epoch 5 (Optimal Checkpoint)**: **Val Loss = 0.3597**, **Val Acc = 87.36%**, **Val AUC = 0.9443** (best weights saved)
  - Epoch 8: Early stopping triggered after 3 consecutive non-improving epochs (`val_loss = 0.3992`). Best checkpoint from Epoch 5 restored.

![Training Curves](reports/figures/image_model_training_curves.png)

---

## 5. Single-Shot Test Evaluation & Error Analysis

The test partition ($N = 1,214$) was evaluated strictly once using the restored Epoch 5 optimal model.

### 5.1 Confusion Matrix Analysis

![Confusion Matrix](reports/figures/image_model_confusion_matrix.png)

| True \ Predicted | Predicted Immature | Predicted Mature | Total Support | Per-Class Recall |
| :--- | :---: | :---: | :---: | :---: |
| **True Immature** | **627** (TN) | 93 (FP) | 720 | **87.08%** |
| **True Mature** | 71 (FN) | **423** (TP) | 494 | **85.63%** |
| **Total Predicted**| 698 | 516 | 1,214 | — |
| **Per-Class Precision** | **89.83%** | **81.98%** | — | — |

### 5.2 ROC & Precision-Recall Dynamics

![ROC and PR Curves](reports/figures/image_model_pr_roc_curves.png)

- **ROC-AUC of 0.9329**: Confirms strong discriminatory capability across decision thresholds. The true positive rate reaches $>80\%$ at a false positive rate of $<10\%$.
- **PR-AUC of 0.8852**: Significantly exceeds the no-skill baseline prevalence of $40.69\%$, demonstrating robust precision retention even in high-recall regimes.
- **Brier Score of 0.0990**: Highlights that predicted softmax scores correspond closely to actual empirical maturity probabilities, making confidence scores trustworthy for downstream decision logic.

### 5.3 Qualitative Morphological Error Analysis

#### False Positives ($N = 93$, True Immature misclassified as Mature)
1. **Flattening Cap Curvature**: Immature caps that undergo early morphological margin unfurling while still small in diameter resemble dwarf mature specimens.
2. **High-Contrast Substrate Boundaries**: High-contrast plastic bag edges or mycelium patches behind immature caps create visual contours mimicking larger mature cap margins.
3. **Lighting Highlights**: Specular highlights reflecting from moist immature caps occasionally wash out gill textures, confusing the head projection.

#### False Negatives ($N = 71$, True Mature misclassified as Immature)
1. **Dense Cluster Occlusion**: In crowded flushes, mature mushroom caps are heavily occluded by neighboring caps or stalks, reducing the visible cap surface area within the bounding box crop.
2. **Inverted or Funnel Cap Geometry**: Caps growing upward against shelf netting exhibit curled upward margins rather than classic horizontal planar plates, masquerading as developing pinheads.
3. **Truncated Edge Crops**: When a mushroom appears on the extreme border of the camera frame, bounding box cropping truncates the outer cap perimeter, removing critical margin cues.

---

## 6. Inference Module & Deployment

The standalone module `src/inference/image_predictor.py` provides an isolated inference interface:

```python
from src.inference.image_predictor import predict_image

result = predict_image("path/to/mushroom_crop.jpg")
print(result)
# {
#   'predicted_class': 'Mature',
#   'mature_probability': 0.9241,
#   'immature_probability': 0.0759,
#   'confidence': 0.9241,
#   'image_path': 'path/to/mushroom_crop.jpg'
# }
```

Batch inference is vectorized using `predict_batch([paths])`, achieving throughput of over 55 crops per second on Apple Silicon CPU.

---

## 7. Comparative Context for Future Prompts

This image-only model establishes our visual baseline:

$$\text{Image-Only Baseline: } \mathbf{86.49\% \text{ Test Accuracy}}, \mathbf{0.8610 \text{ Macro F1}}, \mathbf{0.9329 \text{ ROC-AUC}}$$

In subsequent prompts, we will develop:
1. **Environment-Only Classifier**: Utilizing microclimate sensor streams (temperature, humidity, CO₂, light, timestamps).
2. **Multimodal Classifier**: Fusing MobileNetV3 visual embeddings with environmental sensor representations.

The gap between this 86.49% benchmark and the multimodal architecture will directly quantify the value of environmental context in oyster mushroom harvest scheduling.
