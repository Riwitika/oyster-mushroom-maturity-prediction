"""
Sensor telemetry ingestion, cleaning, normalization, and harmonization module.
"""

import os
import openpyxl
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, Tuple, Optional, Any


def get_default_dataset_path() -> Path:
    return Path("/Users/apple/Downloads/oyster-mushroom-maturity-prediction/Annotated Oyster Mushroom Images")


def clean_string_artifacts(series: pd.Series) -> pd.Series:
    """Strips XML/Excel carriage returns '_x000D_\n' and trailing whitespace."""
    if series.dtype == "object":
        return series.astype(str).str.replace("_x000D_", "").str.strip()
    return series


def load_cleaned_cycle_1_sensors(base_path: Optional[Path] = None) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Loads, cleans, and merges all 4 Cycle I sensor workbooks (ESP8266 node).
    Returns the unified sensor DataFrame and cleaning audit statistics.
    """
    if base_path is None:
        base_path = get_default_dataset_path()
        
    c1_dir = base_path / "Sensor Data" / "Cycle I"
    cleaning_stats = {}
    
    # 1. DHT Temperature
    df_temp = pd.read_excel(c1_dir / "DHT Temp - ESP8266.xlsx")
    df_temp["created_at"] = pd.to_datetime(df_temp["created_at"])
    temp_raw = pd.to_numeric(df_temp["DHT Temp"], errors="coerce")
    # Clamp DHT temperature to physiological [5.0, 35.0] °C (filters -50.0 and 149.9 spikes)
    temp_invalid = (temp_raw < 5.0) | (temp_raw > 35.0)
    temp_clean = temp_raw.mask(temp_invalid)
    cleaning_stats["DHT_Temp_outliers_clamped"] = int(temp_invalid.sum())
    
    # 2. DHT Humidity
    df_hum = pd.read_excel(c1_dir / "DHT Hum - ESP8266.xlsx")
    df_hum["created_at"] = pd.to_datetime(df_hum["created_at"])
    hum_raw = pd.to_numeric(df_hum["DHT Hum"], errors="coerce")
    hum_invalid = (hum_raw < 30.0) | (hum_raw > 100.0)
    hum_clean = hum_raw.mask(hum_invalid)
    cleaning_stats["DHT_Hum_outliers_clamped"] = int(hum_invalid.sum())
    
    # 3. DS Temperature (Dallas DS18B20)
    df_ds = pd.read_excel(c1_dir / "DS Temp - ESP8266.xlsx")
    df_ds["created_at"] = pd.to_datetime(df_ds["created_at"])
    ds_str = clean_string_artifacts(df_ds["DS Temp"])
    ds_raw = pd.to_numeric(ds_str, errors="coerce")
    # Filter 1-Wire hardware disconnect error code -127.0°C and physiological bounds
    ds_invalid = (ds_raw <= 0.0) | (ds_raw > 35.0)
    ds_clean = ds_raw.mask(ds_invalid)
    cleaning_stats["DS_Temp_disconnects_and_outliers"] = int(ds_invalid.sum())
    
    # 4. Resistive Moisture
    df_moist = pd.read_excel(c1_dir / "Res Moist - ESP8266.xlsx")
    df_moist["created_at"] = pd.to_datetime(df_moist["created_at"])
    moist_col = [c for c in df_moist.columns if "Moist" in c][0]
    moist_str = clean_string_artifacts(df_moist[moist_col])
    moist_raw = pd.to_numeric(moist_str, errors="coerce")
    moist_invalid = (moist_raw < 0.0) | (moist_raw > 1023.0)
    moist_clean = moist_raw.mask(moist_invalid)
    cleaning_stats["Res_Moist_outliers_clamped"] = int(moist_invalid.sum())
    
    # Merge on timestamp
    df_temp_s = pd.DataFrame({"dt": df_temp["created_at"], "dht_temp_raw": temp_raw, "air_temperature": temp_clean})
    df_hum_s = pd.DataFrame({"dt": df_hum["created_at"], "dht_hum_raw": hum_raw, "air_humidity": hum_clean})
    df_ds_s = pd.DataFrame({"dt": df_ds["created_at"], "ds_temp_raw": ds_raw, "substrate_temperature": ds_clean})
    df_moist_s = pd.DataFrame({"dt": df_moist["created_at"], "res_moist_raw": moist_raw, "substrate_moisture_resistive": moist_clean})
    
    df_c1 = df_temp_s.merge(df_hum_s, on="dt", how="outer") \
                     .merge(df_ds_s, on="dt", how="outer") \
                     .merge(df_moist_s, on="dt", how="outer") \
                     .sort_values("dt").reset_index(drop=True)
                     
    # Add genuinely unavailable variables as explicit NaNs for schema uniformity
    df_c1["substrate_moisture_capacitive"] = np.nan
    df_c1["co2_ppm"] = np.nan
    df_c1["tvoc_ppb"] = np.nan
    df_c1["cultivation_cycle"] = "Cycle_I"
    
    return df_c1, cleaning_stats


def load_cleaned_cycle_2_sensors(base_path: Optional[Path] = None) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Loads, cleans, and merges all 11 Cycle II sensor workbooks across ESP1, ESP2, ESP3 nodes.
    Applies spatial aggregation to construct harmonized cross-cycle climate indicators.
    """
    if base_path is None:
        base_path = get_default_dataset_path()
        
    c2_dir = base_path / "Sensor Data" / "Cycle II"
    cleaning_stats = {}
    
    # 1. DHT Temp (ESP1, ESP2)
    t_esp1 = pd.read_excel(c2_dir / "DHT Temp - ESP1-2.xlsx", sheet_name="ESP1")
    t_esp1["dt"] = pd.to_datetime(t_esp1["created_at"])
    t_esp1["dht_temp_esp1"] = pd.to_numeric(t_esp1["DHT Temp"], errors="coerce")
    t_esp1["dht_temp_esp1"] = t_esp1["dht_temp_esp1"].mask((t_esp1["dht_temp_esp1"] < 5.0) | (t_esp1["dht_temp_esp1"] > 35.0))
    
    t_esp2 = pd.read_excel(c2_dir / "DHT Temp - ESP1-2.xlsx", sheet_name="ESP2")
    t_esp2["dt"] = pd.to_datetime(t_esp2["created_at"])
    t_esp2["dht_temp_esp2"] = pd.to_numeric(t_esp2["DHT Temp"], errors="coerce")
    t_esp2["dht_temp_esp2"] = t_esp2["dht_temp_esp2"].mask((t_esp2["dht_temp_esp2"] < 5.0) | (t_esp2["dht_temp_esp2"] > 35.0))
    
    # 2. DHT Hum (ESP1, ESP2)
    h_esp1 = pd.read_excel(c2_dir / "DHT Hum - ESP1-2.xlsx", sheet_name="ESP1")
    h_esp1["dt"] = pd.to_datetime(h_esp1["created_at"])
    h_esp1["dht_hum_esp1"] = pd.to_numeric(h_esp1["DHT Hum"], errors="coerce")
    h_esp1["dht_hum_esp1"] = h_esp1["dht_hum_esp1"].mask((h_esp1["dht_hum_esp1"] < 30.0) | (h_esp1["dht_hum_esp1"] > 100.0))
    
    h_esp2 = pd.read_excel(c2_dir / "DHT Hum - ESP1-2.xlsx", sheet_name="ESP2")
    h_esp2["dt"] = pd.to_datetime(h_esp2["created_at"])
    h_esp2["dht_hum_esp2"] = pd.to_numeric(h_esp2["DHT Hum"], errors="coerce")
    h_esp2["dht_hum_esp2"] = h_esp2["dht_hum_esp2"].mask((h_esp2["dht_hum_esp2"] < 30.0) | (h_esp2["dht_hum_esp2"] > 100.0))
    
    # 3. DS Temp (ESP1, ESP2, ESP3)
    ds_esp1 = pd.read_excel(c2_dir / "DS Temp - ESP1-2-3.xlsx", sheet_name="ESP1")
    ds_esp1["dt"] = pd.to_datetime(ds_esp1["created_at"])
    ds_esp1["ds_temp_esp1"] = pd.to_numeric(ds_esp1["DS Temp"], errors="coerce")
    ds_esp1["ds_temp_esp1"] = ds_esp1["ds_temp_esp1"].mask((ds_esp1["ds_temp_esp1"] <= 0.0) | (ds_esp1["ds_temp_esp1"] > 35.0))
    
    ds_esp2 = pd.read_excel(c2_dir / "DS Temp - ESP1-2-3.xlsx", sheet_name="ESP2")
    ds_esp2["dt"] = pd.to_datetime(ds_esp2["created_at"])
    ds_esp2["ds_temp_esp2"] = pd.to_numeric(ds_esp2["DS Temp"], errors="coerce")
    ds_esp2["ds_temp_esp2"] = ds_esp2["ds_temp_esp2"].mask((ds_esp2["ds_temp_esp2"] <= 0.0) | (ds_esp2["ds_temp_esp2"] > 35.0))
    
    ds_esp3 = pd.read_excel(c2_dir / "DS Temp - ESP1-2-3.xlsx", sheet_name="ESP3")
    ds_esp3["dt"] = pd.to_datetime(ds_esp3["created_at"])
    ds_esp3["ds_temp_esp3"] = pd.to_numeric(ds_esp3["DS Temp"], errors="coerce")
    # Mask -127.0 disconnect code
    ds3_disc = (ds_esp3["ds_temp_esp3"] <= 0.0) | (ds_esp3["ds_temp_esp3"] > 35.0)
    ds_esp3["ds_temp_esp3"] = ds_esp3["ds_temp_esp3"].mask(ds3_disc)
    cleaning_stats["Cycle2_DS_Temp_ESP3_disconnects"] = int(ds3_disc.sum())
    
    # 4. Moisture
    res_esp2 = pd.read_excel(c2_dir / "Res Moist - ESP2.xlsx", sheet_name="ESP2")
    res_esp2["dt"] = pd.to_datetime(res_esp2["created_at"])
    res_esp2["res_moist_esp2"] = pd.to_numeric(res_esp2["Res Moist"], errors="coerce")
    
    cap_esp1 = pd.read_excel(c2_dir / "Cap Moist - ESP1-3.xlsx", sheet_name="ESP1")
    cap_esp1["dt"] = pd.to_datetime(cap_esp1["created_at"])
    cap_esp1["cap_moist_esp1"] = pd.to_numeric(cap_esp1["Cap Moist"], errors="coerce")
    
    cap_esp3 = pd.read_excel(c2_dir / "Cap Moist - ESP1-3.xlsx", sheet_name="ESP3")
    cap_esp3["dt"] = pd.to_datetime(cap_esp3["created_at"])
    cap_esp3["cap_moist_esp3"] = pd.to_numeric(cap_esp3["Cap Moist"], errors="coerce")
    
    # 5. Air Quality (CCS811 & SGP30)
    css_co2 = pd.read_excel(c2_dir / "CSS ECO2 - ESP1.xlsx", sheet_name="ESP1")
    css_co2["dt"] = pd.to_datetime(css_co2["created_at"])
    css_co2_raw = pd.to_numeric(css_co2["CSS ECO2"], errors="coerce")
    css_co2_sat = (css_co2_raw >= 65535) | (css_co2_raw < 400)
    css_co2["css_eco2"] = css_co2_raw.mask(css_co2_sat)
    cleaning_stats["Cycle2_CCS_CO2_saturation"] = int(css_co2_sat.sum())
    
    css_tvoc = pd.read_excel(c2_dir / "CSS TVOC - ESP1.xlsx", sheet_name="ESP1")
    css_tvoc["dt"] = pd.to_datetime(css_tvoc["created_at"])
    css_tvoc_raw = pd.to_numeric(css_tvoc["CSS TVOC"], errors="coerce")
    css_tvoc_sat = (css_tvoc_raw >= 65535) | (css_tvoc_raw < 0)
    css_tvoc["css_tvoc"] = css_tvoc_raw.mask(css_tvoc_sat)
    cleaning_stats["Cycle2_CCS_TVOC_saturation"] = int(css_tvoc_sat.sum())
    
    sgp_co2 = pd.read_excel(c2_dir / "SGP ECO2 - ESP3.xlsx", sheet_name="ESP3")
    sgp_co2["dt"] = pd.to_datetime(sgp_co2["created_at"])
    sgp_co2["sgp_eco2"] = pd.to_numeric(sgp_co2["SGP Eco2"], errors="coerce")
    sgp_co2["sgp_eco2"] = sgp_co2["sgp_eco2"].mask((sgp_co2["sgp_eco2"] < 400) | (sgp_co2["sgp_eco2"] > 60000))
    
    sgp_tvoc = pd.read_excel(c2_dir / "SGP TVOC - ESP3.xlsx", sheet_name="ESP3")
    sgp_tvoc["dt"] = pd.to_datetime(sgp_tvoc["created_at"])
    sgp_tvoc["sgp_tvoc"] = pd.to_numeric(sgp_tvoc["SGP TVOC"], errors="coerce")
    sgp_tvoc["sgp_tvoc"] = sgp_tvoc["sgp_tvoc"].mask((sgp_tvoc["sgp_tvoc"] < 0) | (sgp_tvoc["sgp_tvoc"] > 60000))
    
    # 6. SHT3x High-Precision Sensors (ESP3)
    sht_temp = pd.read_excel(c2_dir / "SHT Temp - ESP3.xlsx", sheet_name="ESP3")
    sht_temp["dt"] = pd.to_datetime(sht_temp["created_at"])
    sht_temp["sht_temp"] = pd.to_numeric(sht_temp["SHT Temp"], errors="coerce")
    sht_temp["sht_temp"] = sht_temp["sht_temp"].mask((sht_temp["sht_temp"] < 5.0) | (sht_temp["sht_temp"] > 35.0))
    
    sht_hum = pd.read_excel(c2_dir / "SHT Hum - ESP3.xlsx", sheet_name="ESP3")
    sht_hum["dt"] = pd.to_datetime(sht_hum["created_at"])
    sht_hum["sht_hum"] = pd.to_numeric(sht_hum["SHT Hum"], errors="coerce")
    sht_hum["sht_hum"] = sht_hum["sht_hum"].mask((sht_hum["sht_hum"] < 30.0) | (sht_hum["sht_hum"] > 100.0))
    
    # Join on dt
    df_c2 = t_esp1[["dt", "dht_temp_esp1"]].merge(t_esp2[["dt", "dht_temp_esp2"]], on="dt", how="outer") \
                                          .merge(h_esp1[["dt", "dht_hum_esp1"]], on="dt", how="outer") \
                                          .merge(h_esp2[["dt", "dht_hum_esp2"]], on="dt", how="outer") \
                                          .merge(ds_esp1[["dt", "ds_temp_esp1"]], on="dt", how="outer") \
                                          .merge(ds_esp2[["dt", "ds_temp_esp2"]], on="dt", how="outer") \
                                          .merge(ds_esp3[["dt", "ds_temp_esp3"]], on="dt", how="outer") \
                                          .merge(res_esp2[["dt", "res_moist_esp2"]], on="dt", how="outer") \
                                          .merge(cap_esp1[["dt", "cap_moist_esp1"]], on="dt", how="outer") \
                                          .merge(cap_esp3[["dt", "cap_moist_esp3"]], on="dt", how="outer") \
                                          .merge(css_co2[["dt", "css_eco2"]], on="dt", how="outer") \
                                          .merge(css_tvoc[["dt", "css_tvoc"]], on="dt", how="outer") \
                                          .merge(sgp_co2[["dt", "sgp_eco2"]], on="dt", how="outer") \
                                          .merge(sgp_tvoc[["dt", "sgp_tvoc"]], on="dt", how="outer") \
                                          .merge(sht_temp[["dt", "sht_temp"]], on="dt", how="outer") \
                                          .merge(sht_hum[["dt", "sht_hum"]], on="dt", how="outer") \
                                          .sort_values("dt").reset_index(drop=True)
                                          
    # Harmonized Cross-Cycle Aggregations
    # Air Temperature: mean of available valid air temperatures
    df_c2["air_temperature"] = df_c2[["dht_temp_esp1", "dht_temp_esp2", "sht_temp"]].mean(axis=1)
    # Air Humidity: mean of available valid air humidities
    df_c2["air_humidity"] = df_c2[["dht_hum_esp1", "dht_hum_esp2", "sht_hum"]].mean(axis=1)
    # Substrate Temperature: mean of available DS18B20 probes
    df_c2["substrate_temperature"] = df_c2[["ds_temp_esp1", "ds_temp_esp2", "ds_temp_esp3"]].mean(axis=1)
    # Substrate Moisture (Resistive)
    df_c2["substrate_moisture_resistive"] = df_c2["res_moist_esp2"]
    # Substrate Moisture (Capacitive): mean of ESP1 & ESP3
    df_c2["substrate_moisture_capacitive"] = df_c2[["cap_moist_esp1", "cap_moist_esp3"]].mean(axis=1)
    # CO2: mean of valid SGP30 and CCS811
    df_c2["co2_ppm"] = df_c2[["css_eco2", "sgp_eco2"]].mean(axis=1)
    # TVOC: mean of valid SGP30 and CCS811
    df_c2["tvoc_ppb"] = df_c2[["css_tvoc", "sgp_tvoc"]].mean(axis=1)
    df_c2["cultivation_cycle"] = "Cycle_II"
    
    return df_c2, cleaning_stats
