# Data Preprocessing & Integration Architecture

**Project Title**: Multimodal Machine Learning for Oyster Mushroom Maturity Prediction  
**Dataset**: 2024 Duman et al. *Annotated Oyster Mushroom Images with Environmental Context*  
**Date**: November 28, 2026  
**Pipeline Code**: `src/data/`  
**Status**: Implemented, Verified & Fully Automated  

---

## 1. Preprocessing Pipeline Architecture

The data integration pipeline transforms raw heterogeneous visual annotations and multi-node sensor streams into three standardized, reproducible datasets:

```mermaid
flowchart TD
    subgraph Visual Domain
        A1[555 Raw Images] --> A2[Raw Catalog Loader]
        B1[8,282 Physical Crops] --> B2[Label Reconciler]
        C1[COCO, VOC, YOLO Formats] --> B2
        B2 --> B3[Adjudication Engine]
        B3 --> D1[Canonical Crop Labels]
    end

    subgraph Sensor Domain
        E1[Cycle I ESP8266 Workbooks] --> F1[Encoding & Outlier Cleaner]
        E2[Cycle II ESP1/2/3 Workbooks] --> F2[Multi-Node Cleaner & Aggregator]
        F1 --> G1[Unified Sensor Streams]
        F2 --> G1
    end

    subgraph Causal Integration Engine
        A2 --> H1[Strictly Causal Matcher<br>t_sensor <= t_img, dt <= 300s]
        G1 --> H1
        H1 --> H2[15m & 60m Rolling Window Features]
        H2 --> H3[Matched Parent Telemetry]
    end

    D1 --> J1[image_dataset.csv]
    D1 & H3 --> J2[environment_dataset.csv<br>Strictly No Visual Inputs]
    D1 & H3 --> J3[multimodal_dataset.csv]
```

---

## 2. Modular Architecture (`src/data/`)

The pipeline is organized as a modular, maintainable Python package:

| Module | Responsibility | Key Functions |
| :--- | :--- | :--- |
| **`src/data/labels.py`** | Extracts crops, parses annotations, resolves discrepancies, and builds the canonical label catalog. | `load_raw_image_catalog()`, `reconcile_maturity_labels()` |
| **`src/data/sensors.py`** | Ingests, normalizes, cleans encoding artifacts, handles hardware faults, and performs multi-node aggregation. | `load_cleaned_cycle_1_sensors()`, `load_cleaned_cycle_2_sensors()` |
| **`src/data/matching.py`** | Implements strictly causal timestamp matching ($t_s \le t_i, \Delta t \le 300\text{s}$) and past-only rolling features. | `match_parent_images_to_sensors()`, `calculate_vpd()` |
| **`src/data/pipeline.py`** | Orchestrates end-to-end execution, verifies constraints, and exports clean CSVs to `data/processed/`. | `run_pipeline()` |

---

## 3. Sensor Cleaning & Normalization Protocols

### 3.1 Text Encoding & Schema Cleanups
- **Carriage Return Artifacts**: In Cycle I `DS Temp - ESP8266.xlsx` and `Res Moist - ESP8266.xlsx`, cell values encode literal `_x000D_\n` XML artifacts. These are stripped via `.str.replace('_x000D_', '').str.strip().astype(float)`.
- **Trailing Column Whitespace**: In Cycle I `Res Moist - ESP8266.xlsx`, the moisture column is named `'Moist '` with a trailing space. Column names are dynamically stripped.
- **Timezone Normalization**: All timestamps are parsed into timezone-aware datetimes standardized to local Turkey Time (TRT, UTC+03:00) to ensure exact synchronization.

### 3.2 Hardware Fault & Outlier Filtering
Raw values are preserved in diagnostic columns, and invalid values are replaced with `np.nan`:

1. **Dallas DS18B20 1-Wire Disconnect Fault (`-127.0°C`)**:
   - Occurs in `DS Temp - ESP8266.xlsx` and `DS Temp - ESP1-2-3.xlsx [ESP3]`.
   - Action: Filtered via $(T_{\text{DS}} \le 0.0) \cup (T_{\text{DS}} > 35.0) \rightarrow \text{NaN}$.
2. **DHT21/22 Checksum Failure Spikes (`-50.0°C`, `149.9°C`)**:
   - Occurs in Cycle I `DHT Temp - ESP8266.xlsx`.
   - Action: Clamped to physiological oyster mushroom bounds $[5.0, 35.0]^\circ\text{C}$. Out-of-bounds values set to `NaN`.
3. **DHT Relative Humidity Outliers**:
   - Clamped to realistic chamber limits $[30.0, 100.0]\%$.
4. **CCS811 16-Bit Saturation (`65,535`)**:
   - Occurs in `CSS ECO2` and `CSS TVOC` on ESP1 when the sensor saturates or enters a warm-up fault state.
   - Action: Values $\ge 65,535$ set to `NaN`. Valid $\text{CO}_2$ bound: $[400, 5000]$ ppm. Valid $\text{TVOC}$ bound: $[0, 2000]$ ppb.
5. **Zero Interpolation Across Downtime**:
   - As mandated, missing sensor observations during hardware/power downtime are **never fabricated or linearly interpolated** across multi-hour gaps. Unpaired images are explicitly flagged.

---

## 4. Strictly Causal Timestamp Matching

### 4.1 Causal Matching Constraints
To prevent temporal data leakage and lookahead bias:
1. **Directional Constraint**:
   $$t_{\text{sensor}} \le t_{\text{image}}$$
   Only sensor readings recorded **at or before** the image capture are eligible. Future readings are strictly prohibited.
2. **Latency Tolerance Constraint**:
   $$\Delta t = (t_{\text{image}} - t_{\text{sensor}}) \le 300.0 \text{ seconds (5 minutes)}$$
   If the latest preceding sensor observation is older than 5 minutes (indicating an active sensor outage), the frame is categorized as `UNMATCHED_AGE_EXCEEDED`.
3. **Traceability**: Every record stores `image_timestamp`, `matched_sensor_timestamp`, `sensor_time_difference_seconds`, and `matching_status`.

---

## 5. Feature Engineering: Past-Only Historical Summaries

### 5.1 Rolling Historical Windows (15m and 60m)
Because mushroom cap development is driven by cumulative microclimate conditions rather than instantaneous readings, past-only rolling features are extracted over the historical trajectories:
- $[t_{\text{img}} - 15\text{m}, t_{\text{img}}]$: `temp_roll_mean_15m`, `temp_roll_std_15m`, `hum_roll_mean_15m`, `hum_roll_std_15m`.
- $[t_{\text{img}} - 60\text{m}, t_{\text{img}}]$: `temp_roll_mean_60m`, `hum_roll_mean_60m`.
- **Validation Guard**: Rolling statistics are computed **only if at least 3 valid observations exist** in the past window; otherwise, they default to `NaN`.

### 5.2 Vapor Pressure Deficit (VPD)
Vapor Pressure Deficit (kPa) quantifies the drying power of the air and is a primary driver of mushroom transpiration and cap cracking:
$$\begin{aligned}
e_s(T) &= 0.61078 \exp\left(\frac{17.27 \times T}{T + 237.3}\right) \\
\text{VPD} &= e_s(T) \times \left(1 - \frac{\text{RH}}{100}\right)
\end{aligned}$$

---

## 6. Multi-Node Spatial Harmonization (Cycle II)

Cycle II utilizes three distinct sensor nodes (ESP1, ESP2, ESP3) placed across different cultivation bags and chamber heights. To maintain feature parity across cycles while preserving spatial information:
- **Spatial Mean Air Temperature**:
  $$\bar{T}_{\text{air}} = \text{mean}(T_{\text{DHT\_ESP1}}, T_{\text{DHT\_ESP2}}, T_{\text{SHT\_ESP3}})$$
- **Spatial Mean Air Humidity**:
  $$\bar{H}_{\text{air}} = \text{mean}(H_{\text{DHT\_ESP1}}, H_{\text{DHT\_ESP2}}, H_{\text{SHT\_ESP3}})$$
- **Spatial Mean Substrate Temperature**:
  $$\bar{T}_{\text{substrate}} = \text{mean}(T_{\text{DS\_ESP1}}, T_{\text{DS\_ESP2}}, T_{\text{DS\_ESP3}})$$
- **Capacitive Substrate Moisture**:
  $$\bar{M}_{\text{capacitive}} = \text{mean}(M_{\text{Cap\_ESP1}}, M_{\text{Cap\_ESP3}})$$
- **Air Quality**:
  $$\overline{\text{CO}}_2 = \text{mean}(\text{CO}_{2\_\text{CCS1}}, \text{CO}_{2\_\text{SGP3}}), \quad \overline{\text{TVOC}} = \text{mean}(\text{TVOC}_{\text{CCS1}}, \text{TVOC}_{\text{SGP3}})$$

---

## 7. Cross-Cycle Feature Compatibility

| Feature Name | Cycle I Availability | Cycle II Availability | Cross-Cycle Strategy |
| :--- | :---: | :---: | :--- |
| `air_temperature` | Yes (DHT21) | Yes (DHT21, SHT3x) | Common core modality |
| `air_humidity` | Yes (DHT21) | Yes (DHT21, SHT3x) | Common core modality |
| `substrate_temperature` | Yes (DS18B20) | Yes (DS18B20) | Common core modality |
| `substrate_moisture_resistive` | Yes (Analog) | Yes (Analog) | Common core modality |
| `vapor_pressure_deficit_kpa` | Yes (Derived) | Yes (Derived) | Common core modality |
| `substrate_moisture_capacitive` | No (in IoT zips only) | Yes (12-bit ADC) | Cycle II specific / Evaluated separately |
| `co2_ppm` | **No** (Sensor absent) | Yes (CCS811, SGP30) | Genuinely absent in Cycle I; never fabricated |
| `tvoc_ppb` | **No** (Sensor absent) | Yes (CCS811, SGP30) | Genuinely absent in Cycle I; never fabricated |

---
*Report certified by Antigravity Research Engineering.*
