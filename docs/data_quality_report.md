# Data Quality and Integrity Report

**Project Title**: Multimodal Machine Learning for Oyster Mushroom Maturity Prediction  
**Dataset**: 2024 Duman et al. *Annotated Oyster Mushroom Images with Environmental Context*  
**Scope**: Comprehensive empirical validation of image files, annotation formats, sensor telemetry streams, missing values, duplicates, outliers, and joinability risks.  
**Report Date**: November 28, 2026  
**Status**: Completed and Verified

---

## 1. Executive Summary of Quality Findings

Every single data record across the visual and environmental domains was profiled using automated validation scripts. The key quality conclusions are:

1. **Zero Missing Records in Raw Images**: All 555 raw images exist, have valid JPEG headers, and share identical Full HD ($1920 \times 1080$) dimensions.
2. **Zero Duplicate Timestamps in Sensor Streams**: Across all 15 Excel workbooks and all multi-device sheets, duplicate timestamp detection yielded exactly **0 duplicates**.
3. **Verified Cross-Format Annotation Discrepancies**: Across 555 annotation files, exactly **3 files** have cross-format count/label discrepancies, and **1 file** has an annotator keystroke error (`'v'`).
4. **Physical Outliers in Sensor Streams**: Dallas DS18B20 sensors contain hardware disconnect codes (`-127.0°C`), DHT sensors contain out-of-range spikes (`-50.0°C`, `149.9°C`), and CCS811 gas sensors exhibit unsigned integer saturation (`65,535`).
5. **Text Encoding Corruption in Cycle I**: Cycle I substrate temperature and moisture workbooks contain literal XML/Excel carriage return strings (`_x000D_\n`), causing pandas to load them as string objects rather than numeric floats.
6. **Data Leakage Hazard**: **72.79% (404 / 555)** of full camera frames contain both mature and immature mushrooms concurrently. Standard random crop splits will compromise experimental validity.

---

## 2. Visual Domain Quality & Annotation Anomalies

### 2.1 Bounding Box Geometric Integrity

All 8,282 bounding boxes across COCO JSON, Pascal VOC XML, and YOLO TXT were verified for geometric validity:
- **Non-positive dimensions ($w \le 0$ or $h \le 0$)**: **0 occurrences** (100% valid).
- **Coordinate inversions ($x_{\max} \le x_{\min}$ or $y_{\max} \le y_{\min}$)**: **0 occurrences** (100% valid).
- **Out-of-bounds coordinates (outside $[0, 1920] \times [0, 1080]$)**: **0 occurrences** (100% valid).
- **Normalized YOLO coordinates outside $[0, 1]$**: **0 occurrences** (100% valid).

### 2.2 Cross-Format Discrepancy Catalog

While the dataset provides COCO, Pascal VOC, and YOLO representations, strict cross-format verification uncovered four specific edge cases:

| Image Stem | COCO Format | Pascal VOC Format | YOLO TXT Format | Verified Physical Crops | Diagnostic Root Cause & Impact |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`1675118555137`** | Immature: 6<br>Mature: 0<br>`v`: 1 | Immature: 6<br>Mature: 0<br>`v`: 1 | Class 1: 6<br>Class 0: 0<br>Class 2: 1 | Immature: 6<br>Mature: 0 | **Typo `'v'`**: The annotator hit `'v'` instead of selecting a label. In YOLO, this became class ID `2`. In physical crops, the box was placed in `Immature/`. |
| **`1673426677242`** | Immature: 11<br>Mature: 2 | Immature: 11<br>Mature: 2 | **Class 1: 2<br>Class 0: 11** | Immature: 11<br>Mature: 2 | **Inverted YOLO Classes**: The annotator inverted class IDs for this single file in YOLO (labeled 11 immature boxes as `0` and 2 mature boxes as `1`). COCO, VOC, and cropped images are correct. |
| **`1675598424054`** | **Immature: 16**<br>Mature: 3 | Immature: 15<br>Mature: 3 | Class 1: 15<br>Class 0: 3 | Immature: 15<br>Mature: 3 | **COCO Duplicate Box**: COCO contains a duplicate/phantom 16th immature annotation. VOC, YOLO, and actual crop files contain exactly 15 immature crops. |
| **`1676887204411`** | **Mature: 17**<br>Immature: 5 | Mature: 18<br>Immature: 5 | Class 0: 18<br>Class 1: 5 | Mature: 18<br>Immature: 5 | **Missing Box in COCO**: COCO omitted 1 mature annotation that exists in VOC, YOLO, and actual crop files (18 mature crops). |

### 2.3 Spurious Files in Visual Folders
1. `Maturity Labelled Images and Annotation Files/YOLO Format/classes.txt`: Contains class labels on two lines (`Mature`, `Immature`). Naive directory parsers matching `*.txt` will fail trying to parse class names as bounding box coordinates.
2. `Mushroom Labelled Images.../YOLO Format/1674807008591.xml`: A rogue XML file placed in the YOLO directory.
3. `desktop.ini`: Windows Explorer hidden desktop configuration files present in multiple annotation folders.

---

## 3. Sensor Domain Quality & Statistical Outliers

### 3.1 Duplicate Records & Cadence Stability

Across all 15 Excel workbooks:
- **Duplicate Timestamps**: Exactly **0 duplicate timestamps** exist in any file or sheet.
- **Cycle I Sampling Cadence**: Nominal median interval of **$15.0$ seconds** ($95^{\text{th}}$ percentile: $31.0$ seconds).
- **Cycle II Sampling Cadence**: Nominal median interval of **$59.0 - 60.0$ seconds** ($95^{\text{th}}$ percentile: $60.0 - 61.0$ seconds).

### 3.2 Sensor Stream Anomaly Catalog

| Sensor File | Sheet / Device | Variable | Observed Range | Anomaly Diagnosis | Impact & Actionable Remediation |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `DS Temp - ESP8266.xlsx` | `ESP8266` | `DS Temp` | $\min = -127.0^\circ\text{C}$<br>$\max = 26.88^\circ\text{C}$ | **1-Wire Disconnect Fault**: `-127.0°C` is the hardware error code returned when DS18B20 digital communication fails. | Replace values $\le 0^\circ\text{C}$ with NaN; interpolate using forward fill. |
| `DS Temp - ESP1-2-3.xlsx` | `ESP3` | `DS Temp` | $\min = -127.0^\circ\text{C}$<br>$\max = 29.88^\circ\text{C}$ | **1-Wire Disconnect Fault**: Intermittent probe disconnect on ESP3 node. | Replace values $\le 0^\circ\text{C}$ with NaN; interpolate using forward fill. |
| `DHT Temp - ESP8266.xlsx` | `ESP8266` | `DHT Temp` | $\min = -50.0^\circ\text{C}$<br>$\max = 149.9^\circ\text{C}$ | **Out-of-Range Spikes**: DHT21/22 checksum error codes. | Clamp to physiological mushroom growth bounds ($[5.0, 35.0]^\circ\text{C}$). |
| `CSS ECO2 - ESP1.xlsx` | `ESP1` | `CSS ECO2` | $\min = 0$<br>$\max = 65,535$ | **Sensor Saturation / Overflow**: CCS811 saturates at $2^{16}-1$ (65,535 ppm). | Clamp values $> 5,000$ ppm or drop saturated readings. |
| `CSS TVOC - ESP1.xlsx` | `ESP1` | `CSS TVOC` | $\min = 0$<br>$\max = 65,535$ | **Sensor Saturation / Overflow**: CCS811 saturates at $2^{16}-1$ (65,535 ppb). | Clamp values $> 2,000$ ppb or drop saturated readings. |
| `Cap Moist - ESP1-3.xlsx` | `ESP1`, `ESP3` | `Cap Moist` | $\max = 4,095$ | **ADC Rail Saturation**: ESP32 12-bit ADC reaches upper rail ($2^{12}-1$). | Valid upper limit; indicates completely dry sensor or open circuit. |
| `Res Moist - ESP8266.xlsx` | `ESP8266` | `Moist ` | $\min = -8.0$ | **Negative Resistance**: Baseline drift in analog circuit. | Clamp values $< 0$ to $0.0$. |
| `DS Temp - ESP8266.xlsx`<br>`Res Moist - ESP8266.xlsx` | `ESP8266` | `DS Temp`<br>`Moist ` | Object / String | **XML Carriage Return Artifacts**: Cells encode literal `_x000D_\n`. | Strip string with `.str.replace('_x000D_', '').str.strip().astype(float)`. |
| `Res Moist - ESP8266.xlsx` | `ESP8266` | Column Name | N/A | **Trailing Whitespace**: Column is named `'Moist '` rather than `'Moist'`. | Strip column names with `df.columns = df.columns.str.strip()`. |

---

## 4. Temporal Alignment & Joining Verification

### 4.1 Timestamp Compatibility
- **Images**: Unix millisecond epoch in UTC (e.g., `1673327431124`).
- **Sensors**: ISO 8601 strings with explicit $+03:00$ timezone offset (TRT).
- **Alignment Law**:
  $$t_{\text{match}} = \min_{t_s} |t_{\text{image}} - t_s|$$

### 4.2 Empirical Pairing Distribution

| Latency Tolerance Window | Cycle I (280 images) | Cycle II (275 images) | Combined (555 images) | Joining Feasibility Verdict |
| :--- | :--- | :--- | :--- | :--- |
| **$\le 30$ seconds** | 246 (87.9%) | 240 (87.3%) | 486 (87.6%) | Real-time sensor synchronization |
| **$\le 60$ seconds** | **247 (88.2%)** | **268 (97.5%)** | **515 (92.8%)** | Standard multimodal pairing threshold |
| **$\le 5$ minutes** | 248 (88.6%) | 271 (98.5%) | 519 (93.5%) | Negligible environmental change |
| **$\le 15$ minutes** | 249 (88.9%) | 273 (99.3%) | 522 (94.1%) | Acceptable thermal stability |
| **$\le 1$ hour** | 252 (90.0%) | 273 (99.3%) | 525 (94.6%) | Usable via linear interpolation |
| **Downtime Gaps ($> 1$ hour)** | 28 (10.0%) | 2 (0.7%) | 30 (5.4%) | Unpaired; must be dropped or imputed |

### 4.3 Root Cause of Cycle I Pairing Gaps
The 28 un-paired images in Cycle I correspond directly to the 8 recorded power and hardware dropouts documented in `Notes & drops.txt`:
- Jan 14 to Jan 17: ESP32 offline
- Jan 22 to Jan 25: ESP32 offline
- Jan 26 to Jan 27: Power outage
- Feb 01 to Feb 03: Internet connectivity loss

In Cycle II, network stability improved dramatically: **99.3% of all images pair within 15 minutes**, with only 2 images experiencing gaps $> 1$ hour.

---

## 5. Data Leakage Risks & Recommendations

### 5.1 The Group-Level Co-occurrence Trap

```
Raw Camera Frame (e.g. 1681628401250.jpg)
├── Crop 1: Mature
├── Crop 2: Mature
├── Crop 3: Immature
├── Crop 4: Immature
...
└── Crop 15: Immature
```

- In **404 out of 555 camera frames (72.8%)**, both mature and immature mushrooms co-occur.
- If crops are split randomly into train and test sets, the model can memorize background bag texture, room illumination, and camera angle rather than learning genuine morphological maturity indicators (such as cap margin curling or spore release).

### 5.2 Mandatory Leakage Mitigation Protocol
1. **Never perform random crop-level train/test splits.**
2. **Stratified GroupKFold**: Group all crops by `parent_timestamp`. Ensure all crops from frame $i$ reside exclusively in either train or test.
3. **Leave-One-Cycle-Out (LOCO)**: Train on Cycle I (280 frames, 4,142 crops) and test on Cycle II (275 frames, 4,140 crops) to prove real-world generalization across independent cultivation batches.

---
*Report certified by Antigravity Research Engineering.*
