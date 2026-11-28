# Leakage-Safe Data Splitting Protocol & Cross-Cycle Evaluation

**Project Title**: Multimodal Machine Learning for Oyster Mushroom Maturity Prediction  
**Dataset**: 2024 Duman et al. *Annotated Oyster Mushroom Images with Environmental Context*  
**Date**: November 28, 2026  
**Module**: `src/data/splitting.py`  
**Split Files**: `data/splits/`  
**Status**: Implemented, Validated & Fully Automated  

---

## 1. Rationale: The Necessity of Group-Level Partitioning

A critical finding from our exploratory data analysis is that **404 out of 555 full camera frames (72.79%) contain both mature and immature mushrooms simultaneously**. Individual camera frames yield between 1 and 40 crops (mean: 14.92 crops/frame).

### The Peril of Random Splitting
If crops were partitioned randomly:
1. Crops from the exact same camera frame (e.g., `1681628401250_1.jpg` and `1681628401250_6.jpg`) would be divided between the training and test sets.
2. The model would be exposed to the identical substrate bag geometry, room lighting, background noise, and environmental readings in both training and evaluation.
3. This creates **catastrophic data leakage**, causing models to overfit to background camera scenes rather than learning genuine mushroom morphology.

**Mandatory Rule**: All crops sharing the same `parent_image_id` must reside **exclusively in the exact same partition**.

---

## 2. Primary Three-Model Benchmark Splitting Protocol

### 2.1 Benchmark Population Definition
To ensure strict comparability across Image-Only, Environment-Only, and Multimodal models:
- **Common Comparison Population**: Only resolved crops with verified causal sensor readings ($\le 300$ seconds latency) are included ($N = 7,635$ crops across $519$ parent frames).
- Excluded: The single keystroke error crop `1675118555137_1` and all 646 crops falling into sensor hardware outages.
- Target Split Ratio: $\sim 70\%$ Train, $\sim 15\%$ Validation, $\sim 15\%$ Test.

### 2.2 Stratified Group Partitioning Algorithm
Because parent camera frames contain variable numbers of crops and differing mature-to-immature ratios, naive group splitting can introduce severe class imbalance. We implemented a **Stratified Group Partitioning** strategy:

1. **Parent-Level Stratification**:
   For each parent image $i$, we compute its cultivation cycle and mature crop ratio:
   $$r_i = \frac{N_{\text{mature}, i}}{N_{\text{total}, i}}$$
   Parent images are assigned to one of 8 fine strata based on the Cartesian product of `cultivation_cycle` $\times$ quartile bin of $r_i$.
2. **20-Fold Stratified Partitioning**:
   Using `sklearn.model_selection.StratifiedKFold` with a documented fixed seed (`random_state=42`), parent frames are divided into 20 stratified folds.
3. **Partition Allocation**:
   - **Train**: Folds 0 through 13 (14 folds $\rightarrow$ $70\%$ nominal).
   - **Validation**: Folds 14, 15, and 16 (3 folds $\rightarrow$ $15\%$ nominal).
   - **Test**: Folds 17, 18, and 19 (3 folds $\rightarrow$ $15\%$ nominal).

---

## 3. Verified Split Distribution & Class Balance

```mermaid
pie
    title Primary Dataset Partition Allocations (Crops, N=7,635)
    "Train (72.4%)" : 5527
    "Validation (11.7%)" : 894
    "Test (15.9%)" : 1214
```

### Partition Distribution Table

| Partition | Total Crops | Crop Share (%) | Parent Frames | Frame Share (%) | Mature Crops | Immature Crops | Mature Share (%) | Cycle I Crops | Cycle II Crops |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Train** | **5,527** | 72.39% | **364** | 70.13% | 2,223 | 3,304 | **40.22%** | 2,294 | 3,233 |
| **Validation** | **894** | 11.71% | **78** | 15.03% | 341 | 553 | **38.14%** | 360 | 534 |
| **Test** | **1,214** | 15.90% | **77** | 14.84% | 494 | 720 | **40.69%** | 531 | 683 |
| **Total** | **7,635** | 100.00% | **519** | 100.00% | **3,058** | **4,577** | **40.05%** | **3,185** | **4,450** |

### Verified Invariants
1. **Zero Parent Leakage**: $\text{Train Parents} \cap \text{Val Parents} \cap \text{Test Parents} = \emptyset$ (Disjoint sets: $364 + 78 + 77 = 519$).
2. **Zero Crop Leakage**: $\text{Train Crops} \cap \text{Val Crops} \cap \text{Test Crops} = \emptyset$ (Disjoint sets: $5,527 + 894 + 1,214 = 7,635$).
3. **Class Balance Stability**: Mature proportion across all partitions remains tightly within $[38.14\%, 40.69\%]$, matching the population baseline ($40.05\%$).
4. **Bimodal Cycle Representation**: Both Cycle I and Cycle II are proportionally represented in Train ($41.5\% / 58.5\%$), Validation ($40.3\% / 59.7\%$), and Test ($43.7\% / 56.3\%$).

---

## 4. Secondary Evaluation: Leave-One-Cycle-Out (LOCO) Protocol

To assess cross-batch generalizability across independent cultivation seasons and differing sensor deployments, we designed a secondary **Leave-One-Cycle-Out (LOCO)** evaluation protocol.

### 4.1 LOCO Partition Definitions
- **Protocol B1 (Cycle I $\rightarrow$ Cycle II)**:
  - **Train**: Cycle I ($N = 3,185$ crops, 248 parent frames).
  - **Test**: Cycle II ($N = 4,450$ crops, 271 parent frames).
  - Exported to: `data/splits/loco_cycle1_train_ids.csv` and `data/splits/loco_cycle2_test_ids.csv`.
- **Protocol B2 (Cycle II $\rightarrow$ Cycle I)**:
  - **Train**: Cycle II ($N = 4,450$ crops).
  - **Test**: Cycle I ($N = 3,185$ crops).

### 4.2 LOCO Feasibility & Distribution Shift Analysis

| Dimension | Cycle I (Train) | Cycle II (Test) | Generalization Challenge & Mitigation |
| :--- | :--- | :--- | :--- |
| **Time Period** | Jan 10 – Mar 02, 2023 | Apr 04 – Apr 28, 2023 | Winter vs Spring microclimate; seasonal baseline shift. |
| **Sample Size** | 3,185 crops (41.7%) | 4,450 crops (58.3%) | Sufficient samples for statistical significance in both directions. |
| **Class Balance** | Mature: 38.68%, Immature: 61.32% | Mature: 41.03%, Immature: 58.97% | Excellent class parity ($\sim 39\%$ vs $\sim 41\%$). |
| **Sensor Hardware** | Single ESP8266 node | 3 Nodes (ESP1, ESP2, ESP3) | Spatial aggregation required to match sensor distributions. |
| **Sensor Asymmetry** | $\text{CO}_2$ & $\text{TVOC}$ **absent** | $\text{CO}_2$ & $\text{TVOC}$ **present** | **Critical**: Multimodal cross-cycle models **must only use the common core features** (`air_temp`, `air_hum`, `ds_temp`, `res_moist`, `vpd`). Air quality features cannot be tested under Protocol B1. |

> [!WARNING]
> **Scientific Caveat**: The LOCO protocol introduces significant domain shift (seasonal drift, sensor hardware changes, chamber relocation). It **must not replace the primary group-based split** as the benchmark for model comparison. Instead, it must be reported as a secondary stress test evaluating real-world batch-to-batch transferability.

---

## 5. Automated Validation & Quality Invariants

All split files and constraints are continuously validated via automated tests in `tests/test_data_splitting.py`:

```bash
python3 -m pytest tests/test_data_splitting.py -v
```

1. `test_zero_parent_image_leakage`: Confirms all partitions are mutually exclusive in parent IDs.
2. `test_zero_crop_id_leakage`: Confirms all partitions are mutually exclusive in crop IDs.
3. `test_unresolved_labels_excluded`: Confirms crop `1675118555137_1` is quarantined.
4. `test_class_balance_per_partition`: Asserts mature percentage is within $[35.0\%, 45.0\%]$ across all splits.
5. `test_cycle_representation_per_partition`: Asserts both cycles exist in every split.
6. `test_split_reproducibility`: Confirms exact bit-for-bit reproducibility using `random_seed=42`.
7. `test_loco_splits_integrity`: Confirms Leave-One-Cycle-Out files partition strictly by cultivation cycle.

---
*Protocol certified by Antigravity Research Engineering.*
