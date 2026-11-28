"""
Comprehensive Exploratory Data Analysis (EDA) and figure generation module.
"""

import os
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


def generate_all_eda_figures(
    processed_dir: Path = None,
    output_fig_dir: Path = None
) -> dict:
    """
    Generates 10 publication-quality figures for exploratory data analysis.
    Saves all figures to reports/figures/.
    """
    if processed_dir is None:
        processed_dir = Path("/Users/apple/Downloads/oyster-mushroom-maturity-prediction/data/processed")
    if output_fig_dir is None:
        output_fig_dir = Path("/Users/apple/Downloads/oyster-mushroom-maturity-prediction/reports/figures")
        
    output_fig_dir.mkdir(parents=True, exist_ok=True)
    
    # Set global plotting style
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.size"] = 10
    plt.rcParams["axes.titlesize"] = 12
    plt.rcParams["axes.titleweight"] = "bold"
    plt.rcParams["axes.labelsize"] = 11
    plt.rcParams["figure.dpi"] = 300
    
    # Load processed data
    df_img = pd.read_csv(processed_dir / "image_dataset.csv")
    df_env = pd.read_csv(processed_dir / "environment_dataset.csv")
    df_multi = pd.read_csv(processed_dir / "multimodal_dataset.csv")
    
    palette = {"Mature": "#2E7D32", "Immature": "#1565C0", "Unresolved": "#C62828"}
    
    # -------------------------------------------------------------
    # Figure 1: Class Distribution
    # -------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(7, 5))
    usable_counts = df_img[df_img["is_usable_for_training"]]["maturity_label"].value_counts()
    bars = ax.bar(usable_counts.index, usable_counts.values, color=["#1565C0", "#2E7D32"], width=0.5, edgecolor="black", alpha=0.85)
    ax.set_title("Oyster Mushroom Maturity Class Distribution (Usable Crops, N=8,281)")
    ax.set_ylabel("Crop Count")
    ax.set_xlabel("Maturity Class")
    for bar in bars:
        h = bar.get_height()
        pct = h / usable_counts.sum() * 100
        ax.text(bar.get_x() + bar.get_width() / 2, h + 80, f"{h:,}\n({pct:.1f}%)", ha="center", va="bottom", fontweight="bold")
    ax.set_ylim(0, max(usable_counts.values) * 1.15)
    plt.tight_layout()
    fig1_path = output_fig_dir / "class_distribution.png"
    plt.savefig(fig1_path, dpi=300)
    plt.close()

    # -------------------------------------------------------------
    # Figure 2: Crop Counts by Cultivation Cycle
    # -------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8, 5))
    cycle_order = ["Cycle_I", "Cycle_II"]
    sub_df = df_img[df_img["is_usable_for_training"]]
    sns.countplot(data=sub_df, x="cultivation_cycle", hue="maturity_label", palette=palette, order=cycle_order, ax=ax, edgecolor="black", alpha=0.85)
    ax.set_title("Maturity Crop Counts by Cultivation Cycle")
    ax.set_xlabel("Cultivation Cycle")
    ax.set_ylabel("Number of Crops")
    ax.legend(title="Maturity Label", frameon=True)
    for p in ax.patches:
        h = p.get_height()
        if h > 0:
            ax.annotate(f"{int(h):,}", (p.get_x() + p.get_width() / 2., h / 2), ha="center", va="center", color="white", fontweight="bold")
    plt.tight_layout()
    fig2_path = output_fig_dir / "crop_counts_by_cycle.png"
    plt.savefig(fig2_path, dpi=300)
    plt.close()

    # -------------------------------------------------------------
    # Figure 3: Crop Counts per Parent Image
    # -------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8, 5))
    crops_per_parent = df_img.groupby("parent_image_id").size()
    sns.histplot(crops_per_parent, bins=25, kde=True, ax=ax, color="#4527A0", edgecolor="black", alpha=0.7)
    mean_crops = crops_per_parent.mean()
    median_crops = crops_per_parent.median()
    ax.axvline(mean_crops, color="#D32F2F", linestyle="--", linewidth=1.5, label=f"Mean: {mean_crops:.2f}")
    ax.axvline(median_crops, color="#F57C00", linestyle=":", linewidth=1.8, label=f"Median: {median_crops:.1f}")
    ax.set_title("Distribution of Mushroom Crops per Parent Camera Frame (N=555 Images)")
    ax.set_xlabel("Number of Crops Extracted from Frame")
    ax.set_ylabel("Frequency (Frames)")
    ax.legend(frameon=True)
    plt.tight_layout()
    fig3_path = output_fig_dir / "crops_per_parent_image.png"
    plt.savefig(fig3_path, dpi=300)
    plt.close()

    # -------------------------------------------------------------
    # Figure 4: Matching Coverage by Cycle
    # -------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8, 5))
    cycle_summary = df_env.groupby(["cultivation_cycle", "matching_status"]).size().unstack(fill_value=0)
    cycle_summary.plot(kind="bar", stacked=True, ax=ax, color=["#2E7D32", "#C62828"], edgecolor="black", alpha=0.85)
    ax.set_title("Environmental Telemetry Matching Coverage by Cycle (Causal delta <= 300s)")
    ax.set_xlabel("Cultivation Cycle")
    ax.set_ylabel("Total Crops")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
    ax.legend(["Matched (<= 300s)", "Unmatched (Age > 300s)"], title="Matching Status", frameon=True)
    # Add percentage labels
    for idx, (cycle_name, row) in enumerate(cycle_summary.iterrows()):
        total = row.sum()
        matched = row.get("MATCHED", 0)
        pct = matched / total * 100
        ax.text(idx, total + 80, f"{matched:,} / {total:,} ({pct:.1f}%)", ha="center", va="bottom", fontweight="bold")
    ax.set_ylim(0, 5200)
    plt.tight_layout()
    fig4_path = output_fig_dir / "matching_coverage_by_cycle.png"
    plt.savefig(fig4_path, dpi=300)
    plt.close()

    # -------------------------------------------------------------
    # Figure 5: Sensor Matching Time-Difference Distribution
    # -------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8, 5))
    matched_deltas = df_env[df_env["matching_status"] == "MATCHED"]["sensor_time_difference_seconds"]
    sns.histplot(matched_deltas, bins=30, ax=ax, color="#00838F", edgecolor="black", alpha=0.75, kde=True)
    med_delta = matched_deltas.median()
    mean_delta = matched_deltas.mean()
    ax.axvline(med_delta, color="#C62828", linestyle="--", linewidth=1.5, label=f"Median Latency: {med_delta:.1f}s")
    ax.axvline(mean_delta, color="#E65100", linestyle=":", linewidth=1.8, label=f"Mean Latency: {mean_delta:.1f}s")
    ax.axvline(300.0, color="#212121", linestyle="-", linewidth=1.2, label="Max Permitted: 300s (5m)")
    ax.set_title("Causal Sensor Matching Latency Distribution (Matched Samples, N=7,636)")
    ax.set_xlabel("Time Difference: t_image - t_sensor (Seconds)")
    ax.set_ylabel("Number of Crops")
    ax.legend(frameon=True)
    plt.tight_layout()
    fig5_path = output_fig_dir / "sensor_time_difference_distribution.png"
    plt.savefig(fig5_path, dpi=300)
    plt.close()

    # -------------------------------------------------------------
    # Figure 6: Environmental Feature Distributions
    # -------------------------------------------------------------
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    env_matched = df_env[df_env["is_valid_environmental"] == True]
    
    features = [
        ("air_temperature", "Air Temperature (°C)", "#1565C0"),
        ("air_humidity", "Air Humidity (%)", "#00838F"),
        ("substrate_temperature", "Substrate Temperature (°C)", "#2E7D32"),
        ("substrate_moisture_resistive", "Resistive Moisture (Analog)", "#E65100"),
        ("co2_ppm", "CO2 Concentration (ppm, Cycle II)", "#6A1B9A"),
        ("vapor_pressure_deficit_kpa", "Vapor Pressure Deficit (kPa)", "#AD1457")
    ]
    
    for idx, (col, title, color) in enumerate(features):
        ax = axes[idx // 3, idx % 3]
        data = env_matched[col].dropna()
        sns.histplot(data, kde=True, ax=ax, color=color, edgecolor="black", alpha=0.65)
        ax.set_title(title)
        ax.set_xlabel("")
        ax.set_ylabel("Count")
        med = data.median()
        ax.axvline(med, color="black", linestyle="--", linewidth=1, label=f"Med: {med:.1f}")
        ax.legend(loc="upper right", fontsize=9)
        
    plt.suptitle("Distributions of Cleaned Environmental Sensor Telemetry", fontsize=14, fontweight="bold", y=0.98)
    plt.tight_layout()
    fig6_path = output_fig_dir / "environmental_feature_distributions.png"
    plt.savefig(fig6_path, dpi=300)
    plt.close()

    # -------------------------------------------------------------
    # Figure 7: Environmental Feature Correlation Heatmap
    # -------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(9, 7))
    core_env_cols = [
        "air_temperature",
        "air_humidity",
        "substrate_temperature",
        "substrate_moisture_resistive",
        "co2_ppm",
        "tvoc_ppb",
        "vapor_pressure_deficit_kpa",
        "temp_roll_mean_15m",
        "hum_roll_mean_15m"
    ]
    corr_matrix = env_matched[core_env_cols].corr(method="spearman")
    sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="vlag", center=0, ax=ax, cbar_kws={"label": "Spearman Correlation"})
    ax.set_title("Environmental Features Correlation Heatmap (Spearman Rank)")
    plt.tight_layout()
    fig7_path = output_fig_dir / "environmental_correlation_heatmap.png"
    plt.savefig(fig7_path, dpi=300)
    plt.close()

    # -------------------------------------------------------------
    # Figure 8: Missing-Value Analysis by Cycle
    # -------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(10, 5))
    missing_c1 = df_env[df_env["cultivation_cycle"] == "Cycle_I"][core_env_cols].isnull().mean() * 100
    missing_c2 = df_env[df_env["cultivation_cycle"] == "Cycle_II"][core_env_cols].isnull().mean() * 100
    
    missing_df = pd.DataFrame({"Cycle I": missing_c1, "Cycle II": missing_c2})
    missing_df.plot(kind="bar", ax=ax, color=["#1565C0", "#E65100"], edgecolor="black", alpha=0.85)
    ax.set_title("Environmental Feature Missingness / Unavailability by Cultivation Cycle (%)")
    ax.set_ylabel("Missingness (%)")
    ax.set_xlabel("Sensor Telemetry Feature")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=35, ha="right")
    ax.legend(frameon=True)
    ax.set_ylim(0, 110)
    for p in ax.patches:
        h = p.get_height()
        if h > 0:
            ax.annotate(f"{h:.1f}%", (p.get_x() + p.get_width() / 2., h + 2), ha="center", va="bottom", fontsize=8, fontweight="bold")
    plt.tight_layout()
    fig8_path = output_fig_dir / "missing_value_analysis.png"
    plt.savefig(fig8_path, dpi=300)
    plt.close()

    # -------------------------------------------------------------
    # Figure 9: Parent Frame Maturity Proportions (Co-occurrence)
    # -------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(9, 5))
    frame_maturity = df_img[df_img["is_usable_for_training"]].groupby("parent_image_id")["maturity_label"].value_counts(normalize=True).unstack(fill_value=0)
    mature_pcts = frame_maturity.get("Mature", pd.Series(0, index=frame_maturity.index)) * 100
    sns.histplot(mature_pcts, bins=20, ax=ax, color="#2E7D32", edgecolor="black", alpha=0.75, kde=True)
    ax.set_title("Distribution of Mature Mushroom Proportions Across Parent Camera Frames")
    ax.set_xlabel("Percentage of Mature Mushrooms in Camera Frame (%)")
    ax.set_ylabel("Frequency (Camera Frames)")
    
    # Annotate mixed vs pure frames
    mixed_count = ((mature_pcts > 0) & (mature_pcts < 100)).sum()
    pure_imm_count = (mature_pcts == 0).sum()
    pure_mat_count = (mature_pcts == 100).sum()
    total_frames = len(mature_pcts)
    
    ax.text(0.05, 0.90, f"Mixed Frames (Both Classes): {mixed_count} ({mixed_count/total_frames*100:.1f}%)\nPure Immature Frames: {pure_imm_count} ({pure_imm_count/total_frames*100:.1f}%)\nPure Mature Frames: {pure_mat_count} ({pure_mat_count/total_frames*100:.1f}%)",
            transform=ax.transAxes, verticalalignment="top", bbox=dict(boxstyle="round,pad=0.5", facecolor="white", edgecolor="black", alpha=0.9), fontsize=9)
    plt.tight_layout()
    fig9_path = output_fig_dir / "parent_frame_maturity_proportions.png"
    plt.savefig(fig9_path, dpi=300)
    plt.close()

    # -------------------------------------------------------------
    # Figure 10: Environmental Feature Comparison across Maturity
    # -------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    comparison_features = [
        ("air_temperature", "Air Temperature (°C)"),
        ("air_humidity", "Air Humidity (%)"),
        ("substrate_temperature", "Substrate Temperature (°C)")
    ]
    
    usable_env_crops = df_env[(df_env["is_usable_for_training"]) & (df_env["is_valid_environmental"])]
    
    for idx, (col, title) in enumerate(comparison_features):
        ax = axes[idx]
        sns.boxplot(data=usable_env_crops, x="maturity_label", y=col, palette=palette, ax=ax, width=0.4, boxprops=dict(alpha=0.8))
        ax.set_title(f"{title} by Maturity Class")
        ax.set_xlabel("Maturity Label")
        ax.set_ylabel(title)
        
    plt.suptitle("Environmental Feature Distributions Stratified by Crop Maturity Label\n(Demonstrating Near-Identical Microclimates Shared by Co-occurring Crops)", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig10_path = output_fig_dir / "environmental_feature_by_maturity.png"
    plt.savefig(fig10_path, dpi=300)
    plt.close()

    print(f"Generated and saved all 10 EDA figures to {output_fig_dir}")
    return {
        "fig1": str(fig1_path),
        "fig2": str(fig2_path),
        "fig3": str(fig3_path),
        "fig4": str(fig4_path),
        "fig5": str(fig5_path),
        "fig6": str(fig6_path),
        "fig7": str(fig7_path),
        "fig8": str(fig8_path),
        "fig9": str(fig9_path),
        "fig10": str(fig10_path)
    }


if __name__ == "__main__":
    generate_all_eda_figures()
