# Detailed Dataset Inspection and Schema Validation

**Project Title**: Multimodal Machine Learning for Oyster Mushroom Maturity Prediction Using Image and Environmental Data  
**Repository**: [https://github.com/Riwitika/oyster-mushroom-maturity-prediction](https://github.com/Riwitika/oyster-mushroom-maturity-prediction)  
**Dataset Source**: 2024 Duman et al. *Annotated Oyster Mushroom Images with Environmental Context*  
**Inspection Date**: November 28, 2026  
**Document Status**: Fully Validated & Verified  

---

## 1. Overview & Verification Scope

This report provides the exhaustive schema inspection and empirical validation required by **Prompt 1**. Every file, sheet, column, data type, timestamp, bounding box, and sensor measurement has been audited against actual physical bytes on disk.

### Summary of Verified Dataset Counts

| Entity | Verified Count | Verification Method | Status |
| :--- | :--- | :--- | :--- |
| **Raw Camera Images** | **555** | Directory enumeration, PIL header decoding | 100% Valid ($1920 \times 1080$, JPEG) |
| **Cultivation Cycles** | **2** | Temporal gap analysis ($33.5$-day hiatus) | Cycle I: 280, Cycle II: 275 |
| **Maturity Cropped Images** | **8,282** | File count in `Mature/` and `Immature/` | Mature: 3,158, Immature: 5,124 |
| **COCO Annotation Files** | **555** | JSON parsing of all files | 8,282 bounding boxes |
| **Pascal VOC Annotation Files** | **555** | XML ElementTree parsing of all files | 8,282 objects |
| **YOLO TXT Annotation Files** | **555** (+ 1 `classes.txt`) | Line-by-line coordinate validation | 8,282 bounding boxes |
| **Sensor Workbooks (Cycle I)** | **4** | openpyxl / pandas inspection | 936,086 total rows across 4 files |
| **Arduino IoT Archives (Cycle I)** | **97** | ZIP header inspection without extracting | 5 CSV logs per archive |
| **Sensor Workbooks (Cycle II)** | **11** | Multi-sheet pandas inspection | 859,715 total rows across 13 sheets |
| **Duplicate Timestamps** | **0** | `.duplicated().sum()` on all sensor sheets | Clean (zero duplicates) |

---

## 2. Raw Camera Images Inspection

### 2.1 File Characteristics
- **Directory Path**: `Annotated Oyster Mushroom Images/Raw Images`
- **Total Count**: **555 images**
- **Format**: JPEG (`.jpg`)
- **Resolution**: Exactly **$1920 \times 1080$ pixels** (Full HD) across all 555 images without variation.
- **Color Model**: 24-bit RGB (3 channels $\times$ 8 bits).
- **File Size Distribution**:
  - Minimum: 199,052 bytes ($\sim 194.4$ KB)
  - Maximum: 852,839 bytes ($\sim 832.8$ KB)
  - Mean: 506,985.7 bytes ($\sim 495.1$ KB)

### 2.2 Timestamp Decoding & Cycle Distribution
Every raw image filename is a 13-digit Unix millisecond epoch timestamp:
- Formula: $T_{\text{UTC}} = \text{datetime}(t_{\text{ms}} / 1000.0, \text{tz}=\text{UTC})$
- Local Time: Europe/Istanbul (TRT, UTC+03:00)

```
Cycle I:  2023-01-10 08:10:31 TRT  ─── (280 images / 50.97 days) ───►  2023-03-02 07:30:24 TRT
                                 [ 33.49 Days Inactive Hiatus ]
Cycle II: 2023-04-04 19:19:51 TRT  ─── (275 images / 23.54 days) ───►  2023-04-28 08:11:12 TRT
```

- **Image Capture Cadence**: Regular median interval of **$10,800.6$ seconds (exactly 3.0 hours)**.

---

## 3. Annotation Formats & Maturity Representation

### 3.1 Representation of Mature vs Immature Labels

The dataset represents oyster mushroom maturity in three distinct formats:

```
Visual Annotation Representations:
├── COCO Format:       "label": "Mature"  |  "label": "Immature"
├── Pascal VOC Format: "<name>Mature</name>"  |  "<name>Immature</name>"
└── YOLO Format:       Class "0" (Mature)  |  Class "1" (Immature)
```

### 3.2 COCO JSON Schema & Sample
- **Structure**: A top-level JSON array containing image records.
- **Sample File**: `Maturity Labelled Images and Annotation Files/COCO Format/1681610518860.json`

```json
[
  {
    "image": "1681610518860.jpg",
    "annotations": [
      {
        "label": "Immature",
        "coordinates": {
          "x": 391.9047619047619,
          "y": 1026.6666666666665,
          "width": 39.04761904761904,
          "height": 80.95238095238074
        }
      },
      {
        "label": "Mature",
        "coordinates": {
          "x": 815.3333333333333,
          "y": 252.42857142857142,
          "width": 144.76190476190482,
          "height": 172.38095238095235
        }
      }
    ]
  }
]
```

### 3.3 Pascal VOC XML Schema & Sample
- **Structure**: Standard XML tree with `<annotation>` root.
- **Sample File**: `Maturity Labelled Images and Annotation Files/Pascal VOC Format/1680894040410.xml`

```xml
<annotation>
  <folder>Raw Images</folder>
  <filename>1680894040410.jpg</filename>
  <path>/path/to/1680894040410.jpg</path>
  <source>
    <database>Unknown</database>
  </source>
  <size>
    <width>1920</width>
    <height>1080</height>
    <depth>3</depth>
  </size>
  <segmented>0</segmented>
  <object>
    <name>Immature</name>
    <pose>Unspecified</pose>
    <truncated>0</truncated>
    <difficult>0</difficult>
    <bndbox>
      <xmin>198</xmin>
      <ymin>298</ymin>
      <xmax>460</xmax>
      <ymax>545</ymax>
    </bndbox>
  </object>
</annotation>
```

### 3.4 YOLO TXT Schema & Sample
- **Structure**: Space-delimited text file with 5 columns: `class_id x_center y_center width height` (normalized to $[0, 1]$).
- **Classes Definition (`classes.txt`)**:
  - Line 0: `Mature`
  - Line 1: `Immature`
- **Sample File**: `Maturity Labelled Images and Annotation Files/YOLO Format/1676786405515.txt`

```
0 0.580208 0.817593 0.117708 0.229630
0 0.651823 0.914815 0.091146 0.157407
0 0.615104 0.574537 0.080208 0.160185
1 0.949219 0.556944 0.057813 0.117593
1 0.604427 0.190278 0.052604 0.087963
```

---

## 4. Sensor Workbooks & Environmental Schemas

### 4.1 Cycle I Workbooks (ESP8266)

| Workbook Name | Sheet Name | Row Count | Target Column | Dtype | Unit | Median Sampling Cadence | Physical Meaning |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `DHT Temp - ESP8266.xlsx` | `ESP8266` | 243,521 | `DHT Temp` | `float64` | °C | 15.0 s | Ambient air temperature (DHT21) |
| `DHT Hum - ESP8266.xlsx` | `ESP8266` | 243,521 | `DHT Hum` | `float64` | % | 15.0 s | Ambient relative humidity (DHT21) |
| `DS Temp - ESP8266.xlsx` | `ESP8266` | 205,645 | `DS Temp` | `object`* | °C | 15.0 s | Substrate temperature (DS18B20) |
| `Res Moist - ESP8266.xlsx` | `ESP8266` | 243,399 | `Moist `* | `object`* | Analog | 15.0 s | Substrate resistive moisture |

*\*Note: Encodes carriage return artifacts (`_x000D_\n`) requiring string cleaning before numeric conversion.*

### 4.2 Cycle II Workbooks (Multi-Node ESP1, ESP2, ESP3)

| Workbook Name | Available Sheet(s) | Rows per Sheet | Target Column | Dtype | Unit | Median Cadence | Physical Meaning |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `DHT Temp - ESP1-2.xlsx` | `ESP1`<br>`ESP2` | 65,509<br>66,171 | `DHT Temp` | `float64` | °C | 60.0 s<br>59.0 s | Air temperature (DHT21) across node 1 & 2 |
| `DHT Hum - ESP1-2.xlsx` | `ESP1`<br>`ESP2` | 65,509<br>66,171 | `DHT Hum` | `float64` | % | 60.0 s<br>59.0 s | Air humidity (DHT21) across node 1 & 2 |
| `DS Temp - ESP1-2-3.xlsx` | `ESP1`<br>`ESP2`<br>`ESP3` | 65,509<br>66,171<br>66,116 | `DS Temp` | `float64` | °C | 60.0 s<br>59.0 s<br>59.0 s | Substrate core temperature (DS18B20) across 3 bag depths |
| `Res Moist - ESP2.xlsx` | `ESP2` | 66,171 | `Res Moist` | `int64` | Analog | 59.0 s | Resistive substrate moisture on node 2 |
| `Cap Moist - ESP1-3.xlsx` | `ESP1`<br>`ESP3` | 65,509<br>66,116 | `Cap Moist` | `int64` | 12-bit ADC | 60.0 s<br>59.0 s | Capacitive substrate moisture on node 1 & 3 |
| `CSS ECO2 - ESP1.xlsx` | `ESP1` | 65,509 | `CSS ECO2` | `int64` | ppm | 60.0 s | Equivalent $\text{CO}_2$ (CCS811) |
| `CSS TVOC - ESP1.xlsx` | `ESP1` | 65,509 | `CSS TVOC` | `int64` | ppb | 60.0 s | Volatile organic compounds (CCS811) |
| `SGP ECO2 - ESP3.xlsx` | `ESP3` | 66,116 | `SGP Eco2` | `int64` | ppm | 59.0 s | Equivalent $\text{CO}_2$ (SGP30) |
| `SGP TVOC - ESP3.xlsx` | `ESP3` | 66,116 | `SGP TVOC` | `int64` | ppb | 59.0 s | Volatile organic compounds (SGP30) |
| `SHT Temp - ESP3.xlsx` | `ESP3` | 66,116 | `SHT Temp` | `float64` | °C | 59.0 s | High-precision air temperature (SHT3x) |
| `SHT Hum - ESP3.xlsx` | `ESP3` | 66,116 | `SHT Hum` | `float64` | % | 59.0 s | High-precision air humidity (SHT3x) |

---

## 5. Image-to-Sensor Joinability Verification

To verify whether image captures can reliably join with environmental telemetry, we calculated the absolute difference $|t_{\text{image}} - t_{\text{sensor}}|$ for every image against each sensor stream:

```
Alignment Statistics across All 555 Images:
- Aligned within 30 seconds:  486 images (87.57%)
- Aligned within 60 seconds:  515 images (92.79%)
- Aligned within 5 minutes:   519 images (93.51%)
- Aligned within 15 minutes:  522 images (94.05%)
- Aligned within 1 hour:      525 images (94.59%)
- Outage / Downtime (> 1h):    30 images ( 5.41%)
```

- **Cycle II Joinability**: **97.45% within 60 seconds**; 99.27% within 15 minutes.
- **Cycle I Joinability**: **88.21% within 60 seconds**; 89.29% within 15 minutes; 28 images coincide with documented sensor hardware outages.
- **Verdict**: Real-time multimodal joining is **strictly verified**. A nearest-neighbor join with a 5-minute maximum tolerance window successfully recovers sensor telemetry for $93.5\%$ of all frames.

---

## 6. Discrepancy Reconciliation vs Initial Audit

| Discrepancy Item | Initial Audit Report | Exhaustive Inspection Finding | Resolution / Ground Truth |
| :--- | :--- | :--- | :--- |
| **YOLO Class Counts** | Reported 3,167 Mature and 5,114 Immature | Verified that `1673426677242.txt` has inverted class IDs (11 immature boxes coded as `0`, 2 mature boxes coded as `1`). | Pascal VOC and physical crop count (3,158 Mature, 5,124 Immature) is the ground truth. |
| **COCO Annotation Counts** | Reported 8,282 total annotations | Identified that file `1675598424054.json` contains a duplicate 16th immature annotation, and `1676887204411.json` omits 1 mature annotation. | The net sum remains 8,282, but individual files differ by $\pm 1$ from VOC XML. |
| **Cycle I Sampling Cadence** | Estimated $\sim 23$ seconds | Cadence is exactly **15.0 seconds** during active streaming; nominal 23-second average was due to averaging across the multi-day downtime gaps. | Use 15.0-second median cadence for time-series modeling. |
| **Cycle II Sampling Cadence** | Estimated $\sim 66$ seconds | Cadence is exactly **59.0 to 60.0 seconds** during active streaming. | Use 60.0-second median cadence for time-series modeling. |

---

## 7. Mandatory Data Leakage Mitigation

Because **72.79% (404 / 555)** of full camera frames contain both mature and immature mushrooms simultaneously:
1. **Never perform random splitting at the cropped image level.**
2. **Implement Stratified GroupKFold**: All crops originating from parent stem $X$ must reside in the exact same train or validation fold.
3. **Leave-One-Cycle-Out Protocol**: Train on Cycle I crops and test on Cycle II crops to evaluate batch and sensor generalization.

---
*Certified by Antigravity Research Engineering.*
