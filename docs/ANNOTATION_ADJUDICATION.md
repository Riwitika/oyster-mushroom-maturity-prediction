# Annotation Discrepancy & Adjudication Ledger

**Project Title**: Multimodal Machine Learning for Oyster Mushroom Maturity Prediction  
**Dataset**: 2024 Duman et al. *Annotated Oyster Mushroom Images with Environmental Context*  
**Date**: November 28, 2026  
**Module**: `src/data/labels.py`  
**Status**: Completed, Verified & Automated  

---

## 1. Executive Summary

A core requirement of Task 1 is establishing a canonical, unambiguous ground truth label for every crop while rigorously investigating, adjudicating, and documenting all discrepancies across COCO JSON, Pascal VOC XML, YOLO TXT, and physical crop directories.

### Summary Statistics
- **Total Physical Crops Evaluated**: **8,282**
- **Unanimously Agreed Crops**: **8,222** (99.28%)
- **Discrepancy Crops Investigated & Adjudicated**: **59** (0.71%)
- **Unresolved Crops Excluded from Training**: **1** (0.01%)
- **Total Usable Resolved Crops for Model Training**: **8,281**
  - **Mature**: **3,158** (38.13%)
  - **Immature**: **5,123** (61.86%)

---

## 2. Canonical Adjudication Protocol

To prevent bias and maintain strict scientific validity:
1. **No Silent Selection**: No single annotation format is arbitrarily chosen as universally correct.
2. **No Blind Majority Voting**: Conflicting labels are forensic-analyzed against physical crop files and coordinate overlaps.
3. **Traceability**: Every crop receives an explicit `adjudication_status`:
   - `RESOLVED_UNANIMOUS`: All formats and folder locations agree.
   - `RESOLVED_ADJUDICATED`: Investigated against the physical image and cross-format evidence, with the resolution rationale logged.
   - `UNRESOLVED_EXCLUDED`: Ambiguous or corrupted labels are isolated and excluded from training sets.

---

## 3. Forensic Investigation of the Four Discrepancy Stems

### 3.1 Case 1: `1675118555137` (Annotator Keystroke Error)
- **Parent Image ID**: `1675118555137` (Cycle I)
- **Observed Counts**:
  - COCO JSON: 6 annotations (`v`: 1, `Immature`: 5)
  - Pascal VOC XML: 6 objects (`v`: 1, `Immature`: 5)
  - YOLO TXT: 6 lines (Class `2`: 1, Class `1`: 5)
  - Physical Folders: 0 in `Mature/`, 6 in `Immature/`
- **Forensic Diagnosis**:
  The annotator made a typographical error on the first bounding box, entering the single letter `'v'` instead of selecting a maturity class. In YOLO, this became class index `2`. The original authors placed the resulting crop (`1675118555137_1.jpg`) into the `Immature/` directory without consensus or label correction.
- **Adjudication Decision**:
  - **Crop `1675118555137_1.jpg`** is marked as `UNRESOLVED_EXCLUDED` (`maturity_label = "Unresolved"`, `is_usable_for_training = False`). It is quarantined from training data.
  - **Crops `1675118555137_2.jpg` through `_6.jpg`** are unanimously verified as `Immature` across all formats and retained.

---

### 3.2 Case 2: `1673426677242` (YOLO Class Index Inversion)
- **Parent Image ID**: `1673426677242` (Cycle I)
- **Observed Counts**:
  - COCO JSON: 13 annotations (`Mature`: 2, `Immature`: 11)
  - Pascal VOC XML: 13 objects (`Mature`: 2, `Immature`: 11)
  - YOLO TXT: 13 lines (**Class `0`: 11, Class `1`: 2**)
  - Physical Folders: **2 in `Mature/`**, **11 in `Immature/`**
- **Forensic Diagnosis**:
  The YOLO text export for this single image inverted class indices: 11 immature boxes were assigned class ID `0` (which `classes.txt` defines as `Mature`), while 2 mature boxes were assigned class ID `1` (which `classes.txt` defines as `Immature`).
  Pascal VOC XML, COCO JSON, and physical crop files unanimously corroborate the exact same 2 mature mushrooms (`1673426677242_3.jpg` and `1673426677242_7.jpg`) and 11 immature mushrooms.
- **Adjudication Decision**:
  - Adjudicated as **2 Mature** and **11 Immature**.
  - All 13 crops marked as `RESOLVED_ADJUDICATED` (`is_usable_for_training = True`). The YOLO inversion is logged in the ledger.

---

### 3.3 Case 3: `1675598424054` (Phantom Box in COCO Format)
- **Parent Image ID**: `1675598424054` (Cycle I)
- **Observed Counts**:
  - COCO JSON: **19 annotations** (`Mature`: 3, `Immature`: 16)
  - Pascal VOC XML: **18 objects** (`Mature`: 3, `Immature`: 15)
  - YOLO TXT: **18 lines** (Class `0`: 3, Class `1`: 15)
  - Physical Folders: **3 in `Mature/`**, **15 in `Immature/`** (Total: 18 crops)
- **Forensic Diagnosis**:
  COCO JSON contains a duplicate/phantom 16th immature annotation that was never exported or sliced into a physical crop file. Pascal VOC XML, YOLO TXT, and the physical filesystem agree on exactly 18 mushrooms (crops `_1` through `_18`). Crop `_19` does not exist on disk.
- **Adjudication Decision**:
  - Adjudicated as **3 Mature** and **15 Immature** (18 crops total).
  - All 18 physical crops marked as `RESOLVED_ADJUDICATED` (`is_usable_for_training = True`). The phantom COCO record is dismissed as an export artifact.

---

### 3.4 Case 4: `1676887204411` (Omitted Box in COCO Format)
- **Parent Image ID**: `1676887204411` (Cycle I)
- **Observed Counts**:
  - COCO JSON: **22 annotations** (`Mature`: 17, `Immature`: 5)
  - Pascal VOC XML: **23 objects** (`Mature`: 18, `Immature`: 5)
  - YOLO TXT: **23 lines** (Class `0`: 18, Class `1`: 5)
  - Physical Folders: **18 in `Mature/`**, **5 in `Immature/`** (Total: 23 crops)
- **Forensic Diagnosis**:
  COCO JSON omitted one mature mushroom annotation on the bottom-right perimeter of the cluster. Pascal VOC XML, YOLO TXT, and the physical filesystem unanimously contain all 23 crops (including `1676887204411_22.jpg` and `_23.jpg`).
- **Adjudication Decision**:
  - Adjudicated as **18 Mature** and **5 Immature** (23 crops total).
  - All 23 physical crops marked as `RESOLVED_ADJUDICATED` (`is_usable_for_training = True`). The omitted COCO entry is restored using VOC/YOLO ground truth.

---

## 4. Exclusion Ledger: Quarantined Records

The following record is permanently quarantined from the clean training set:

| Crop ID | Parent Image ID | Physical File | Raw Label (COCO/VOC/YOLO) | Adjudication Status | Rationale for Exclusion |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `1675118555137_1` | `1675118555137` | `Immature/1675118555137_1.jpg` | `'v'` / `'v'` / `2` | `UNRESOLVED_EXCLUDED` | Typographical error `'v'`. Cannot reliably verify maturity without ground truth re-labeling. Excluded to preserve training integrity. |

---

## 5. Crop-to-Parent Traceability Ledger

All 8,282 crops follow the unique identifier format `<parent_timestamp>_<crop_number>`.
- **100% of crops** map to one of the 555 parent raw images.
- Grouping crops by `parent_image_id` provides guaranteed zero-leakage boundaries for cross-validation splits.

---
*Report certified by Antigravity Research Engineering.*
