"""
Strictly causal (past-only) timestamp matching and rolling environmental feature extraction.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timezone, timedelta
from typing import Dict, List, Optional, Tuple, Any


def calculate_vpd(temp_c: float, rh_percent: float) -> float:
    """
    Computes Vapor Pressure Deficit (VPD in kPa) from temperature (°C) and relative humidity (%).
    Formula:
        e_s(T) = 0.61078 * exp((17.27 * T) / (T + 237.3))
        VPD = e_s(T) * (1 - RH / 100)
    """
    if pd.isna(temp_c) or pd.isna(rh_percent):
        return np.nan
    es = 0.61078 * np.exp((17.27 * temp_c) / (temp_c + 237.3))
    vpd = es * (1.0 - (rh_percent / 100.0))
    return max(0.0, float(vpd))


def match_parent_images_to_sensors(
    df_images: pd.DataFrame,
    df_sensors_c1: pd.DataFrame,
    df_sensors_c2: pd.DataFrame,
    max_age_seconds: float = 300.0
) -> pd.DataFrame:
    """
    Associates each parent image with environmental readings strictly at or before image capture.
    No future sensor readings are permitted.
    """
    matched_records = []
    
    # Sort sensor DataFrames strictly chronologically
    c1_sorted = df_sensors_c1.sort_values("dt").reset_index(drop=True)
    c2_sorted = df_sensors_c2.sort_values("dt").reset_index(drop=True)
    
    tz_trt = timezone(timedelta(hours=3))
    
    for _, img in df_images.iterrows():
        p_id = img["parent_image_id"]
        cycle = img["cultivation_cycle"]
        ts_ms = img["timestamp_ms"]
        dt_trt = pd.to_datetime(ts_ms, unit="ms", utc=True).tz_convert("Europe/Istanbul")
        
        sensor_df = c1_sorted if cycle == "Cycle_I" else c2_sorted
        
        # STRICT CAUSAL FILTER: sensor readings AT OR BEFORE image timestamp
        past_readings = sensor_df[sensor_df["dt"] <= dt_trt]
        
        if len(past_readings) == 0:
            matched_records.append({
                "parent_image_id": p_id,
                "image_timestamp": dt_trt.isoformat(),
                "cultivation_cycle": cycle,
                "matched_sensor_timestamp": None,
                "sensor_time_difference_seconds": None,
                "matching_status": "UNMATCHED_NO_PAST_DATA",
                "is_valid_environmental": False,
                "air_temperature": np.nan,
                "air_humidity": np.nan,
                "substrate_temperature": np.nan,
                "substrate_moisture_resistive": np.nan,
                "substrate_moisture_capacitive": np.nan,
                "co2_ppm": np.nan,
                "tvoc_ppb": np.nan,
                "vapor_pressure_deficit_kpa": np.nan,
                "temp_roll_mean_15m": np.nan,
                "temp_roll_std_15m": np.nan,
                "hum_roll_mean_15m": np.nan,
                "hum_roll_std_15m": np.nan,
                "temp_roll_mean_60m": np.nan,
                "hum_roll_mean_60m": np.nan
            })
            continue
            
        latest = past_readings.iloc[-1]
        delta_sec = (dt_trt - latest["dt"]).total_seconds()
        
        if delta_sec > max_age_seconds:
            # Latency exceeded 5-minute tolerance (falls in downtime)
            matched_records.append({
                "parent_image_id": p_id,
                "image_timestamp": dt_trt.isoformat(),
                "cultivation_cycle": cycle,
                "matched_sensor_timestamp": latest["dt"].isoformat(),
                "sensor_time_difference_seconds": round(delta_sec, 2),
                "matching_status": "UNMATCHED_AGE_EXCEEDED",
                "is_valid_environmental": False,
                "air_temperature": np.nan,
                "air_humidity": np.nan,
                "substrate_temperature": np.nan,
                "substrate_moisture_resistive": np.nan,
                "substrate_moisture_capacitive": np.nan,
                "co2_ppm": np.nan,
                "tvoc_ppb": np.nan,
                "vapor_pressure_deficit_kpa": np.nan,
                "temp_roll_mean_15m": np.nan,
                "temp_roll_std_15m": np.nan,
                "hum_roll_mean_15m": np.nan,
                "hum_roll_std_15m": np.nan,
                "temp_roll_mean_60m": np.nan,
                "hum_roll_mean_60m": np.nan
            })
            continue
            
        # Valid causal match
        temp = latest.get("air_temperature", np.nan)
        hum = latest.get("air_humidity", np.nan)
        ds_t = latest.get("substrate_temperature", np.nan)
        res_m = latest.get("substrate_moisture_resistive", np.nan)
        cap_m = latest.get("substrate_moisture_capacitive", np.nan)
        co2 = latest.get("co2_ppm", np.nan)
        tvoc = latest.get("tvoc_ppb", np.nan)
        vpd = calculate_vpd(temp, hum)
        
        # Compute past-only rolling features (15 min and 60 min before image capture)
        t_15m_ago = dt_trt - timedelta(minutes=15)
        t_60m_ago = dt_trt - timedelta(minutes=60)
        
        w_15m = past_readings[past_readings["dt"] >= t_15m_ago]
        w_60m = past_readings[past_readings["dt"] >= t_60m_ago]
        
        # Only compute rolling statistics if sufficient past observations exist (min 3)
        temp_15m_mean = float(w_15m["air_temperature"].mean()) if len(w_15m.dropna(subset=["air_temperature"])) >= 3 else np.nan
        temp_15m_std = float(w_15m["air_temperature"].std()) if len(w_15m.dropna(subset=["air_temperature"])) >= 3 else np.nan
        hum_15m_mean = float(w_15m["air_humidity"].mean()) if len(w_15m.dropna(subset=["air_humidity"])) >= 3 else np.nan
        hum_15m_std = float(w_15m["air_humidity"].std()) if len(w_15m.dropna(subset=["air_humidity"])) >= 3 else np.nan
        
        temp_60m_mean = float(w_60m["air_temperature"].mean()) if len(w_60m.dropna(subset=["air_temperature"])) >= 3 else np.nan
        hum_60m_mean = float(w_60m["air_humidity"].mean()) if len(w_60m.dropna(subset=["air_humidity"])) >= 3 else np.nan
        
        matched_records.append({
            "parent_image_id": p_id,
            "image_timestamp": dt_trt.isoformat(),
            "cultivation_cycle": cycle,
            "matched_sensor_timestamp": latest["dt"].isoformat(),
            "sensor_time_difference_seconds": round(delta_sec, 2),
            "matching_status": "MATCHED",
            "is_valid_environmental": True,
            "air_temperature": round(temp, 2) if not pd.isna(temp) else np.nan,
            "air_humidity": round(hum, 2) if not pd.isna(hum) else np.nan,
            "substrate_temperature": round(ds_t, 2) if not pd.isna(ds_t) else np.nan,
            "substrate_moisture_resistive": round(res_m, 2) if not pd.isna(res_m) else np.nan,
            "substrate_moisture_capacitive": round(cap_m, 2) if not pd.isna(cap_m) else np.nan,
            "co2_ppm": round(co2, 2) if not pd.isna(co2) else np.nan,
            "tvoc_ppb": round(tvoc, 2) if not pd.isna(tvoc) else np.nan,
            "vapor_pressure_deficit_kpa": round(vpd, 3) if not pd.isna(vpd) else np.nan,
            "temp_roll_mean_15m": round(temp_15m_mean, 2) if not pd.isna(temp_15m_mean) else np.nan,
            "temp_roll_std_15m": round(temp_15m_std, 3) if not pd.isna(temp_15m_std) else np.nan,
            "hum_roll_mean_15m": round(hum_15m_mean, 2) if not pd.isna(hum_15m_mean) else np.nan,
            "hum_roll_std_15m": round(hum_15m_std, 3) if not pd.isna(hum_15m_std) else np.nan,
            "temp_roll_mean_60m": round(temp_60m_mean, 2) if not pd.isna(temp_60m_mean) else np.nan,
            "hum_roll_mean_60m": round(hum_60m_mean, 2) if not pd.isna(hum_60m_mean) else np.nan
        })
        
    df_matched = pd.DataFrame(matched_records)
    return df_matched
