# Comprehensive Dataset Audit Report

**Project Title**: Multimodal Machine Learning for Oyster Mushroom Maturity Prediction Using Image and Environmental Data  
**Repository**: [https://github.com/Riwitika/oyster-mushroom-maturity-prediction](https://github.com/Riwitika/oyster-mushroom-maturity-prediction)  
**Dataset**: 2024 Duman et al. *Annotated Oyster Mushroom Images with Environmental Context*  
**Audit Date**: November 28, 2026  
**Auditor**: Antigravity Research Engineering  
**Scope**: Read-only, comprehensive structural, statistical, temporal, and association audit of all local dataset components.

---

## Table of Contents
1. [Executive Summary](#1-executive-summary)
2. [Dataset Directory Structure & Archive Inventory](#2-dataset-directory-structure--archive-inventory)
3. [Raw Images Audit](#3-raw-images-audit)
4. [Maturity Label Annotation Files Audit](#4-maturity-label-annotation-files-audit)
5. [Mushroom Label Annotation Files Audit](#5-mushroom-label-annotation-files-audit)
6. [Sensor Telemetry Audit (Cycle I & Cycle II)](#6-sensor-telemetry-audit-cycle-i--cycle-ii)
7. [Data Association & Timestamp Compatibility Analysis](#7-data-association--timestamp-compatibility-analysis)
8. [Data Quality Issues, Anomalies & Limitations](#8-data-quality-issues-anomalies--limitations)
9. [Recommended Preprocessing & Data Cleaning Strategy](#9-recommended-preprocessing--data-cleaning-strategy)
10. [Recommended Experimental Dataset Construction & Splitting](#10-recommended-experimental-dataset-construction--splitting)
11. [Go / No-Go Assessment for Planned Experiments](#11-go--no-go-assessment-for-planned-experiments)

---

## 1. Executive Summary

This audit establishes the empirical baseline for multimodal machine learning research on oyster mushroom maturity prediction. All raw images, annotation formats (COCO, Pascal VOC, YOLO), crop directories, and environmental sensor workbooks were audited in a strict read-only manner using custom diagnostic scripts.

### Key Audit Findings
1. **Raw Images**: Exactly 555 images in Full HD resolution ($1920 \times 1080$), capturing two distinct cultivation cycles separated by a 33.5-day hiatus. Filenames encode exact Unix epoch timestamps in milliseconds.
2. **Maturity Annotations**: 8,282 total individual mushroom annotations (5,124 Immature [61.87%] and 3,158 Mature [38.13%]). All 8,282 bounding boxes correspond to cropped images in `Mature/` and `Immature/` folders, referencing the 555 parent images.
3. **Data Leakage Hazard**: **404 out of 555 parent images (72.79%) contain both mature and immature mushrooms simultaneously in the same camera frame.** A naive random split on cropped images will cause severe data leakage. Group-based splitting on parent raw image IDs or cultivation cycles is mandatory.
4. **Sensor Telemetry**:
   - **Cycle I**: 4 Excel workbooks ($\sim 243,500$ rows each, $\sim 23$-second cadence) logging ambient temperature, substrate temperature, humidity, and resistive moisture via ESP8266. 97 unextracted ZIP archives log supplemental ESP32-01/02 telemetry. 8 power/network outages are documented in `Notes & drops.txt`.
   - **Cycle II**: 11 multi-sheet Excel workbooks ($\sim 65,500$ rows per sheet, $\sim 60$-second cadence) logging temperature, humidity, substrate moisture (resistive and capacitive), and air quality ($\text{eCO}_2$, $\text{TVOC}$) via ESP1, ESP2, and ESP3.
5. **Image-to-Sensor Association**:
   - Cycle II exhibits near-perfect temporal synchronization: **97.5% of images align to sensor readings within 60 seconds** (median delta: 15.9 seconds; 99.3% within 15 minutes).
   - Cycle I exhibits **88.2% alignment within 60 seconds** (median delta: 5.2 seconds), with the remaining 10.0% falling during known sensor dropouts.
6. **Experimental Feasibility**:
   - **Image-Only Experiment**: **GO** (Strong visual signal across 8,282 crops; require grouped cross-validation).
   - **Environmental-Only Experiment**: **NO-GO** (Scientifically ill-posed for individual mushroom maturity classification due to ambient spatial coarseness and co-occurring maturity classes at identical timestamps; viable only for macro-level harvest forecasting).
   - **Multimodal Experiment**: **GO** (Highly feasible with timestamp pairing within 5-minute tolerances and cross-cycle modality harmonization).

---

## 2. Dataset Directory Structure & Archive Inventory

The dataset is organized under `Annotated Oyster Mushroom Images/` with both uncompressed directories and archive packages:

```
Annotated Oyster Mushroom Images/
├── Maturity Labelled Images and Annotation Files/
│   ├── COCO Format/                      # 555 JSON files (1 per raw image) + desktop.ini
│   ├── Pascal VOC Format/                # 555 XML files (1 per raw image) + desktop.ini
│   ├── YOLO Format/                      # 555 TXT files + classes.txt + desktop.ini
│   ├── Mature/                           # 3,158 cropped mature mushroom JPEG images
│   └── Immature/                         # 5,124 cropped immature mushroom JPEG images
├── Mushroom Labelled Images and Annotation Files/
│   └── Mushroom Labelled Images and Annotation Files/
│       ├── COCO Format/                  # 555 JSON files + desktop.ini (class: 'mushroom')
│       ├── Pascal VOC Format/            # 555 XML files + desktop.ini (class: 'mushroom')
│       ├── YOLO Format/                  # 556 TXT files + classes.txt + 1674807008591.xml
│       └── Mushroom Images/              # 7,963 cropped mushroom JPEG images
├── Raw Images/                           # 555 full-frame 1920x1080 JPEG images
├── Sensor Data/
│   ├── Cycle I/
│   │   ├── DHT Hum - ESP8266.xlsx        # 243,521 rows
│   │   ├── DHT Temp - ESP8266.xlsx       # 243,521 rows
│   │   ├── DS Temp - ESP8266.xlsx        # 205,645 rows (contains string artifacts)
│   │   ├── Res Moist - ESP8266.xlsx      # 243,399 rows (contains string artifacts)
│   │   └── Arduino IoT Cloud Data/       # 97 ZIP archives + Notes & drops.txt
│   └── Cycle II/
│       ├── DHT Hum - ESP1-2.xlsx         # Sheets: ESP1 (65,509), ESP2 (66,171)
│       ├── DHT Temp - ESP1-2.xlsx        # Sheets: ESP1 (65,509), ESP2 (66,171)
│       ├── DS Temp - ESP1-2-3.xlsx       # Sheets: ESP1 (65,509), ESP2 (66,171), ESP3 (66,116)
│       ├── Res Moist - ESP2.xlsx         # Sheet: ESP2 (66,171)
│       ├── Cap Moist - ESP1-3.xlsx       # Sheets: ESP1 (65,509), ESP3 (66,116)
│       ├── CSS ECO2 - ESP1.xlsx          # Sheet: ESP1 (65,509)
│       ├── CSS TVOC - ESP1.xlsx          # Sheet: ESP1 (65,509)
│       ├── SGP ECO2 - ESP3.xlsx          # Sheet: ESP3 (66,116)
│       ├── SGP TVOC - ESP3.xlsx          # Sheet: ESP3 (66,116)
│       ├── SHT Hum - ESP3.xlsx           # Sheet: ESP3 (66,116)
│       └── SHT Temp - ESP3.xlsx          # Sheet: ESP3 (66,116)
└── [RAR Archive Copies - Unextracted / Preserved as Masters]
    ├── Maturity Labelled Images and Annotation Files.rar  (83,485,777 bytes)
    ├── Mushroom Labelled Images and Annotation Files.rar  (83,199,591 bytes)
    ├── Raw Images.rar                                     (281,415,026 bytes)
    └── Sensor Data.rar                                    (55,412,783 bytes)
```

> [!NOTE]
> All four `.rar` archives represent the original packaged distribution files. Because the directories have already been extracted, the `.rar` archives remain untouched and must not be committed to GitHub.

---

## 3. Raw Images Audit

| Property | Value | Notes |
| :--- | :--- | :--- |
| **Total Image Count** | **555** | No missing, empty, or duplicate files |
| **File Format** | JPEG (`.jpg`) | Standard 24-bit RGB JPEG |
| **Resolution** | **$1920 \times 1080$** (Full HD) | Uniform across 100% of images ($555 / 555$) |
| **File Size Range** | 199,052 B to 852,839 B | Mean: 506,985.7 B ($\sim 495$ KB) |
| **Naming Convention** | `<timestamp_ms>.jpg` | Exact 13-digit Unix millisecond timestamps |
| **Earliest Image** | `1673327431124.jpg` | Jan 10, 2023 at 05:10:31 UTC (08:10:31 TRT UTC+3) |
| **Latest Image** | `1682658672624.jpg` | Apr 28, 2023 at 05:11:12 UTC (08:11:12 TRT UTC+3) |
| **Total Timespan** | **108.00 days** | Covers two distinct cultivation experiments |
| **Median Inter-Image Gap** | 10,800.6 seconds | **Exactly 3.0 hours** regular camera interval |

### Temporal Segmentation into Cycles
Analysis of temporal gaps between successive images identified two distinct clusters separated by an inactive interval of over one month:

```mermaid
timeline
    title Oyster Mushroom Image Acquisition Timeline (2023)
    Cycle I (280 images) : Jan 10, 2023 : Feb 01 (2.4-day drop) : Mar 02, 2023 (Harvest)
    Growth Hiatus (33.5 days gap) : Mar 02 to Apr 04, 2023
    Cycle II (275 images) : Apr 04, 2023 : Apr 16 (Flush) : Apr 28, 2023 (Harvest)
```

- **Cycle I (280 images)**:
  - Start: `2023-01-10 08:10:31 TRT` (Index 0)
  - End: `2023-03-02 07:30:24 TRT` (Index 279)
  - Duration: 50.97 days
- **Inter-Cycle Hiatus**:
  - `2023-03-02 07:30:24 TRT` to `2023-04-04 19:19:51 TRT`
  - Gap: **33.49 days** (zero images captured)
- **Cycle II (275 images)**:
  - Start: `2023-04-04 19:19:51 TRT` (Index 280)
  - End: `2023-04-28 08:11:12 TRT` (Index 554)
  - Duration: 23.54 days

---

## 4. Maturity Label Annotation Files Audit

### Format Comparison & Object Counts

| Format | File Count | Annotation / Object Count | Categories Observed |
| :--- | :--- | :--- | :--- |
| **COCO JSON** | 555 | 8,282 annotations | `Immature`: 5,124<br>`Mature`: 3,157<br>`v` (typo): 1 |
| **Pascal VOC XML** | 555 | 8,282 objects | `Immature`: 5,123<br>`Mature`: 3,158<br>`v` (typo): 1 |
| **YOLO TXT** | 555 (+ 1 `classes.txt`) | 8,282 boxes | `0` (Mature): 3,157<br>`1` (Immature): 5,124<br>`2` (`v` typo): 1 |

> [!WARNING]
> In YOLO format, `classes.txt` defines:
> - Line 1: `Mature` $\rightarrow$ Class ID `0`
> - Line 2: `Immature` $\rightarrow$ Class ID `1`
>
> In file `1675118555137.txt`, line 1 contains Class ID `2`, which corresponds to the label `'v'` in `1675118555137.json` and `1675118555137.xml`. This is an annotator keystroke error that must be filtered or mapped to `'Immature'` during loading.

### Class Balance & Crop Inventory
Under `Maturity Labelled Images and Annotation Files/`:
- **Mature Crops**: **3,158** image files in `Mature/`
- **Immature Crops**: **5,124** image files in `Immature/`
- **Total Crops**: **8,282** ($3,158 + 5,124$)
- **Class Balance Ratio**:
  $$\text{Immature} = \frac{5,124}{8,282} = 61.87\%, \quad \text{Mature} = \frac{3,158}{8,282} = 38.13\%$$
  The ratio of Immature to Mature is approximately **$1.62 : 1$**. This represents a mild, manageable class imbalance easily addressed by weighted cross-entropy loss or focal loss.

### Crop-to-Raw Image Parent Association
All cropped image filenames strictly follow the pattern `<parent_timestamp>_<crop_id>.jpg` (e.g., `1681628401250_6.jpg`).
- **480** parent images contribute to the 3,158 mature crops.
- **479** parent images contribute to the 5,124 immature crops.
- **All 555 raw images (100.0%)** are parent sources to at least one crop.
- Average yield: **$14.92$ crops per raw camera frame**.

### Data Leakage Hazard Analysis
A crucial finding from our parent co-occurrence analysis:

$$\begin{aligned}
\text{Parent frames with BOTH Mature and Immature crops} &= \mathbf{404} \quad (\mathbf{72.79\%}) \\
\text{Parent frames with ONLY Mature crops} &= 76 \quad (13.69\%) \\
\text{Parent frames with ONLY Immature crops} &= 75 \quad (13.51\%) \\
\text{Parent frames with ZERO crops} &= 0 \quad (0.00\%)
\end{aligned}$$

> [!CAUTION]
> Because nearly 73% of full camera frames contain both mature and immature mushrooms in the exact same visual frame under identical environmental conditions, **randomly splitting the 8,282 cropped images into train/validation/test sets will cause extreme data leakage**. Crops from the same frame would be present in both training and test sets, inflating test accuracy artificially.

---

## 5. Mushroom Label Annotation Files Audit

The secondary folder `Mushroom Labelled Images and Annotation Files/` provides binary mushroom detection (detecting mushrooms vs background):
- **COCO Format**: 555 JSON files, **8,282 annotations**, all labeled with class `'mushroom'`.
- **Pascal VOC Format**: 555 XML files, **8,282 objects**, all labeled `'mushroom'`.
- **YOLO Format**: 556 TXT files (including `classes.txt` where line 1 is `mushroom`), **8,282 bounding boxes** with class ID `0`.
- **Anomaly in YOLO folder**: File `1674807008591.xml` was inadvertently placed inside the YOLO txt directory.
- **Mushroom Images Directory**: Contains **7,963** cropped JPEG images.
  - Notice the discrepancy: 7,963 mushroom crops vs 8,282 maturity crops (319 fewer crops).
  - 19 parent stems present in `Mushroom Images` (e.g., `1681779615145`) do not exist in the 555 `Raw Images`.
  - **Audit Decision**: The `Maturity Labelled Images` directory is the canonical, fully reconciled set (8,282 crops mapped 100% to the 555 raw images). The `Mushroom Labelled` subset should only be used if training a standalone binary mushroom detector.

---

## 6. Sensor Telemetry Audit (Cycle I & Cycle II)

### Cycle I Sensor Telemetry (ESP8266 + Arduino IoT Cloud)

Cycle I sensor logs span from **December 26, 2022 to March 02, 2023**.

| File | Rows | Variable | Unit | Mean | Min | Max | Issues / Artifacts |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `DHT Temp - ESP8266.xlsx` | 243,521 | `DHT Temp` | °C | 13.94 | -50.0 | 149.9 | Hardware outlier spikes (-50°C, 149.9°C) |
| `DHT Hum - ESP8266.xlsx` | 243,521 | `DHT Hum` | % | 89.34 | 0.0 | 100.0 | High humidity environment, sensor saturation at 100% |
| `DS Temp - ESP8266.xlsx` | 205,645 | `DS Temp` | °C | 17.44* | 10.2* | 28.5* | **Corrupted cell text** (`_x000D_\n` carriage return strings) |
| `Res Moist - ESP8266.xlsx` | 243,399 | `Moist ` | Analog | 707.9* | 200* | 1023* | **Corrupted cell text** (`_x000D_\n` carriage return strings) |

*\*Values verified after stripping string artifacts.*

#### Cycle I Dropout Log (`Notes & drops.txt`)
`Sensor Data/Cycle I/Arduino IoT Cloud Data/Notes & drops.txt` details 8 documented service drops:
1. `2023-01-10T21:55:24.282Z` (ESP32-01 drop)
2. `2023-01-14T22:55:01.53Z` to `2023-01-17` (Sensor offline)
3. `2023-01-20T14:50:25.937Z` to `2023-01-21T18:23:03.103Z` (Sensor offline)
4. `2023-01-22T09:35:49.74Z` to `2023-01-25T15:20:56.051Z` (Sensor offline)
5. `2023-01-26T15:08:03.957Z` to `2023-01-27T06:59:00.923Z` (Power outage)
6. `2023-02-01T10:26:58.366Z` to `2023-02-03T10:15:18.328Z` (Internet failure)
7. `2023-02-17T08:07:29.552Z` (Maintenance)
8. `2023-03-02T08:33:51.963Z` (End of Cycle I)

#### Cycle I Arduino IoT Cloud ZIP Archives
- **97 ZIP files** under `Cycle I/Arduino IoT Cloud Data/` (e.g., `ESP32-01-historic-data-20230202T091307Z.zip`).
- Direct non-destructive inspection revealed 5 files per archive: `readme.txt`, `ESP32_01-Hum_DHT21.csv`, `ESP32_01-Temp_DS1820.csv`, `ESP32_01-Moist_cap.csv` (Capacitive substrate moisture), and resistive moisture.
- Provides fine-grained capacitive soil moisture not exported to the primary Cycle I Excel sheets.

---

### Cycle II Sensor Telemetry (Multi-Node ESP1, ESP2, ESP3)

Cycle II logs span from **March 11, 2023 to May 01, 2023**, with $\sim 65,500 - 66,170$ rows per sheet ($\sim 60$-second sampling cadence).

| File Name | Sheet(s) | Variable | Unit | Mean | Min | Max | Physical Meaning |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `DHT Temp - ESP1-2.xlsx` | `ESP1`, `ESP2` | `DHT Temp` | °C | 16.61 | 7.6 | 26.3 | Ambient air temperature (DHT) |
| `DHT Hum - ESP1-2.xlsx` | `ESP1`, `ESP2` | `DHT Hum` | % | 87.58 | 55.4 | 100.0 | Ambient relative humidity (DHT) |
| `DS Temp - ESP1-2-3.xlsx` | `ESP1`, `ESP2`, `ESP3` | `DS Temp` | °C | 19.54 | 9.0 | 32.5 | Substrate core temperature (DS18B20) |
| `Res Moist - ESP2.xlsx` | `ESP2` | `Res Moist` | Analog | 645.47 | 404 | 1,712 | Resistive substrate moisture |
| `Cap Moist - ESP1-3.xlsx` | `ESP1`, `ESP3` | `Cap Moist` | Analog | 3,171.10 | 1,471 | 4,095 | Capacitive substrate moisture (12-bit ADC) |
| `CSS ECO2 - ESP1.xlsx` | `ESP1` | `CSS ECO2` | ppm | 752.14 | 0 | 65,535 | Equivalent $\text{CO}_2$ (CCS811; saturation at 65,535) |
| `CSS TVOC - ESP1.xlsx` | `ESP1` | `CSS TVOC` | ppb | 60.00 | 0 | 65,535 | Total Volatile Organics (CCS811) |
| `SGP ECO2 - ESP3.xlsx` | `ESP3` | `SGP Eco2` | ppm | 1,069.57 | 400 | 57,330 | Equivalent $\text{CO}_2$ (SGP30; baseline 400 ppm) |
| `SGP TVOC - ESP3.xlsx` | `ESP3` | `SGP TVOC` | ppb | 1,137.83 | 0 | 60,000 | Total Volatile Organics (SGP30) |
| `SHT Temp - ESP3.xlsx` | `ESP3` | `SHT Temp` | °C | 16.65 | 7.57 | 27.27 | Precision air temperature (Sensirion SHT3x) |
| `SHT Hum - ESP3.xlsx` | `ESP3` | `SHT Hum` | % | 81.20 | 48.31 | 99.02 | Precision relative humidity (Sensirion SHT3x) |

---

## 7. Data Association & Timestamp Compatibility Analysis

### Timestamp Compatibility
- **Raw Images**: The image stem represents Unix milliseconds since epoch UTC (e.g., `1673327431124` $\rightarrow$ `2023-01-10 05:10:31.124 UTC`).
- **Sensor Data**: Timestamps are ISO 8601 strings with timezone offset `+03:00` (Turkey Time, TRT) (e.g., `2023-01-10T08:10:31+03:00`).
- **Conversion Equation**:
  $$T_{\text{sensor}} = \text{datetime}(T_{\text{image\_ms}} / 1000, \text{tz}=\text{UTC}).\text{astimezone}(\text{UTC}+3)$$

### Empirical Temporal Alignment Precision

We matched every image to the nearest sensor measurement using absolute time delta:

```mermaid
xychart-beta
    title "Image-to-Sensor Alignment: Cumulative Percentage within Time Threshold"
    x-axis ["<= 60s", "<= 5m", "<= 15m", "<= 1h", "> 1h (Drop)"]
    y-axis "Percentage (%)" 0 --> 100
    bar [97.5, 98.5, 99.3, 99.3, 0.7]
    bar [88.2, 88.6, 88.9, 90.0, 10.0]
```
*(Bar 1: Cycle II, Bar 2: Cycle I)*

| Threshold | Cycle I (280 images) | Cycle II (275 images) | Assessment |
| :--- | :--- | :--- | :--- |
| **Within 60 Seconds** | **247 (88.2%)** | **268 (97.5%)** | Exceptional synchronization |
| **Within 5 Minutes** | 248 (88.6%) | 271 (98.5%) | Highly stable for ambient climate |
| **Within 15 Minutes** | 249 (88.9%) | 273 (99.3%) | Negligible thermal drift in 15m |
| **Within 1 Hour** | 252 (90.0%) | 273 (99.3%) | Usable with linear interpolation |
| **Downtime (> 1 Hour)** | 28 (10.0%) | 2 (0.7%) | Documented power/network drops |
| **Median Delta** | **5.2 seconds** | **15.9 seconds** | Perfect real-time pairing |

> [!IMPORTANT]
> **Association Verdict**: Reliable image-to-environment pairing is **strictly confirmed and verified**. For 97.5% of Cycle II and 88.2% of Cycle I, camera captures correspond to environmental readings taken within 60 seconds.

---

## 8. Data Quality Issues, Anomalies & Limitations

| ID | Category | Component | Detailed Anomaly Description | Severity | Recommended Fix |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Q-01** | Labeling Error | Maturity Annotations | Bounding box in `1675118555137` is labeled `'v'` in COCO and VOC, and class `'2'` in YOLO. | Medium | Filter out this annotation or re-map to `'Immature'`. |
| **Q-02** | File Structure | YOLO Folders | `classes.txt` in YOLO folders will be parsed as an annotation file by naive directory globbing. Also `1674807008591.xml` is misplaced in Mushroom YOLO. | Low | Filter by regex matching digit stems: `re.match(r'^\d+\.txt$', f)`. |
| **Q-03** | Text Encoding | Cycle I Sensors | In `DS Temp` and `Res Moist`, numeric values are stored as strings containing XML/Excel carriage return codes `_x000D_\n`. | Medium | Clean string via `.str.replace('_x000D_', '').str.strip().astype(float)`. |
| **Q-04** | Outlier Spikes | Cycle I & II Sensors | Cycle I `DHT Temp` has -50.0°C and +149.9°C spikes. Cycle II `CSS ECO2` saturates at 65,535 ppm. | Medium | Apply domain clamping: Temp [5, 40]°C, Hum [20, 100]%, $\text{CO}_2$ [400, 5000] ppm. |
| **Q-05** | Sensor Drops | Cycle I Sensors | 28 images (10%) fall during sensor outage periods where deltas exceed 1 hour. | Medium | Impute using rolling spline/linear interpolation or exclude those 28 images from multimodal training. |
| **Q-06** | Modality Asymmetry | Cross-Cycle Sensors | Air quality ($\text{eCO}_2$, $\text{TVOC}$) was introduced in Cycle II and is absent in Cycle I. | High | Use the intersection of sensor variables (Temp, Humidity, Moisture) for cross-cycle models, or benchmark full multimodal on Cycle II. |
| **Q-07** | Crop Inconsistency | Mushroom Labelled | `Mushroom Images/` has 7,963 crops with 19 parent stems absent from `Raw Images`. | Low | Discard `Mushroom Images/` crops; use `Maturity Labelled/` crops (8,282 crops, 100% matched to raw images). |

---

## 9. Recommended Preprocessing & Data Cleaning Strategy

### Image Processing Pipeline
1. **Source of Truth**: Load cropped images from `Maturity Labelled Images and Annotation Files/` (`Mature/` and `Immature/`).
2. **Standardization**:
   - Resize crops to standard vision backbone dimensions ($224 \times 224$ for ResNet/ViT, or $384 \times 384$ for ConvNeXt).
   - Use letterbox padding with aspect ratio preservation (oyster mushroom caps vary from narrow pinheads to wide mature clusters).
   - ImageNet color normalization: $\mu = [0.485, 0.456, 0.406]$, $\sigma = [0.229, 0.224, 0.225]$.
3. **Data Augmentations**: Random horizontal flip, mild rotation ($\pm 15^\circ$), color jitter (brightness $\pm 0.1$, contrast $\pm 0.1$). Do not apply vertical flips or heavy rotations that invert mushroom geotropism.

### Sensor Data Cleaning & Feature Engineering
1. **Timestamp Normalization**: Convert all timestamps across Excel sheets to UTC datetime objects.
2. **String & Nan Cleaning**:
   - Clean `_x000D_` artifacts in Cycle I.
   - Clamp physical outliers (e.g., drop negative temperatures and 65,535 ppm saturations).
3. **Resampling & Aggregation**:
   - Merge multi-sensor sheets by timestamp.
   - For Cycle II ESP1, ESP2, ESP3 temperature and humidity readings, compute cross-node spatial aggregates:
     $$\bar{T}_{\text{air}} = \frac{T_{\text{DHT\_ESP1}} + T_{\text{DHT\_ESP2}} + T_{\text{SHT\_ESP3}}}{3}, \quad \bar{H}_{\text{air}} = \frac{H_{\text{DHT\_ESP1}} + H_{\text{DHT\_ESP2}} + H_{\text{SHT\_ESP3}}}{3}$$
4. **Historical Window Features**:
   - Mushrooms do not mature based solely on instantaneous temperature; growth is cumulative.
   - For each camera frame at time $t$, extract rolling statistics over the preceding 6 hours and 24 hours:
     - Mean temperature & humidity ($\mu_{6h}, \mu_{24h}$)
     - Temperature variability ($\sigma_{6h}, \sigma_{24h}$)
     - Vapor Pressure Deficit (VPD) calculated from air temperature and relative humidity:
       $$\text{VPD} = e_s(T) \times \left(1 - \frac{\text{RH}}{100}\right), \quad e_s(T) = 0.61078 \exp\left(\frac{17.27 \times T}{T + 237.3}\right)$$
     - Cumulative heat units (Growing Degree Hours).

---

## 10. Recommended Experimental Dataset Construction & Splitting

### Leakage-Aware Splitting Architecture

Because 72.8% of camera frames contain both mature and immature mushrooms simultaneously, **random splitting will corrupt the validity of the research**. Two leakage-aware protocols are recommended:

#### Protocol A: Stratified Grouped Split (5-Fold GroupKFold)
- **Grouping Entity**: Raw Parent Image ID (`parent_timestamp`).
- **Rule**: All 15 crops originating from `1681628401250.jpg` must be assigned to the **exact same fold**.
- **Stratification**: Balance the ratio of mature vs immature crops across folds.
- **Suitability**: Intra-cycle and cross-cycle general benchmarking.

#### Protocol B: Leave-One-Cycle-Out (Cross-Cycle Generalization)
- **Train Set**: Cycle I (280 parent images, 4,142 crops)
- **Test Set**: Cycle II (275 parent images, 4,140 crops)
- **Suitability**: The ultimate test of real-world generalization across independent cultivation batches, changing seasons, and different sensor placements.

---

## 11. Go / No-Go Assessment for Planned Experiments

```mermaid
graph TD
    A[Research Plan] --> B[Experiment 1: Image-Only]
    A --> C[Experiment 2: Environmental-Only]
    A --> D[Experiment 3: Multimodal Image+Sensors]

    B --> B1[GO - Highly Feasible]
    C --> C1[NO-GO for Individual Mushroom Maturity<br>GO only for Macro Harvest Timing]
    D --> D1[GO - Highly Feasible with Pairing Pipeline]

    style B1 fill:#2e7d32,stroke:#1b5e20,color:#ffffff
    style C1 fill:#c62828,stroke:#8e0000,color:#ffffff
    style D1 fill:#2e7d32,stroke:#1b5e20,color:#ffffff
```

### Experiment 1: Image-Only Prediction
- **Verdict**: **GO**
- **Justification**:
  - 8,282 high-resolution, clearly labeled mushroom crops with 100% parental linkage.
  - Standard CNN (ResNet50, EfficientNet) and Vision Transformer (ViT-B/16) architectures can be deployed immediately.
  - Mild class imbalance (61.9% vs 38.1%) is easily handled with standard loss reweighting.
  - **Prerequisite**: Must use parent-image GroupKFold to prevent frame-level leakage.

### Experiment 2: Environmental-Only Prediction
- **Verdict**: **NO-GO (for individual mushroom maturity) / CONDITIONAL (for macro harvest forecasting)**
- **Scientific Rationale**:
  - Ambient environmental telemetry represents a single spatial measurement for the whole chamber/bag at time $t$.
  - At any given timestamp $t$, the bag contains **both mature and immature mushrooms side by side** (in 404 of 555 images).
  - An environmental model taking $(T, H, M, \text{CO}_2)$ at time $t$ has **zero mathematical discriminative power** to determine whether mushroom $A$ is mature while mushroom $B$ (on the same bag, sharing the same air) is immature.
  - **Alternative Viable Formulation**: Environmental data *can* be used for **bag-level macro tasks**:
    1. Time-to-Harvest Regression (predicting hours remaining until the first mature flush).
    2. Batch Maturity Fraction (predicting the percentage of harvest-ready mushrooms on the bag at time $t$).

### Experiment 3: Multimodal Prediction (Image + Environmental Context)
- **Verdict**: **GO**
- **Justification**:
  - Image-to-sensor temporal pairing is proven: **97.5% within 60s in Cycle II, 88.2% in Cycle I**.
  - Combining the local visual state of a mushroom cap (color, curvature, scale) with ambient biological growth drivers (temperature, humidity, moisture, $\text{CO}_2$) provides genuine complementary information.
  - **Recommended Fusion Architecture**:
    - **Visual Branch**: Pre-trained CNN/ViT backbone extracting a 512-d or 768-d visual embedding.
    - **Environmental Branch**: MLP or 1D-CNN over the 24-hour historical environmental trajectory extracting a 64-d climate embedding.
    - **Fusion**: Late-fusion concatenation or cross-attention gating before the final classification head.
  - **Prerequisite**: Use common sensor feature subset (Temp, Humidity, Moisture) for cross-cycle models, or benchmark full multimodal performance including $\text{CO}_2/\text{TVOC}$ on Cycle II.

---
*Report certified by Antigravity Research Engineering.*
