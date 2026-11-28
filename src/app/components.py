"""
Reusable Streamlit UI and Plotly Visual Components.

Provides headers, probability gauges, comparative bar charts, benchmark metrics cards,
and environmental input widgets.
"""

from pathlib import Path
from typing import Dict, Any, Optional
import streamlit as st
import plotly.graph_objects as go

from src.app.utilities import FEATURE_SCHEMA, ENVIRONMENTAL_PRESETS

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
LOGO_PATH = PROJECT_ROOT / "assets" / "logo.png"


def render_header(
    title: str = "Oyster Mushroom Maturity Prediction System",
    subtitle: str = "Multimodal Machine Learning Using Image and Environmental Data",
):
    """Render consistent header banner with logo and badges."""
    col1, col2 = st.columns([1, 7], vertical_alignment="center")
    with col1:
        if LOGO_PATH.exists():
            st.image(str(LOGO_PATH), width=72)
        else:
            st.markdown("# 🍄")
    with col2:
        st.markdown(f"### {title}")
        st.markdown(f"*{subtitle}*")
    st.divider()


def render_probability_gauge(
    mature_prob: float,
    immature_prob: float,
    predicted_class: str,
    confidence: float,
    model_name: Optional[str] = None,
):
    """
    Render a horizontal probability distribution chart using Plotly.
    """
    is_mature = predicted_class == "Mature"
    status_color = "#10b981" if is_mature else "#0284c7"
    badge_label = "MATURE" if is_mature else "IMMATURE"

    # Metric summary badges
    mcol1, mcol2, mcol3 = st.columns(3)
    with mcol1:
        st.metric(
            label="Predicted Maturity Stage",
            value=badge_label,
            delta="Ready for Harvest" if is_mature else "Continue Growing",
            delta_color="normal" if is_mature else "off",
        )
    with mcol2:
        st.metric(label="Decision Confidence", value=f"{confidence * 100:.2f}%")
    with mcol3:
        st.metric(label="Mature Class Probability", value=f"{mature_prob * 100:.2f}%")

    # Plotly horizontal stacked bar
    fig = go.Figure()

    fig.add_trace(
        go.Bar(
            y=["Probability"],
            x=[immature_prob * 100],
            name="Immature",
            orientation="h",
            marker=dict(color="#38bdf8"),
            hovertemplate="Immature: %{x:.2f}%<extra></extra>",
            text=[f"Immature: {immature_prob * 100:.1f}%"],
            textposition="inside",
            insidetextanchor="middle",
        )
    )

    fig.add_trace(
        go.Bar(
            y=["Probability"],
            x=[mature_prob * 100],
            name="Mature",
            orientation="h",
            marker=dict(color="#10b981"),
            hovertemplate="Mature: %{x:.2f}%<extra></extra>",
            text=[f"Mature: {mature_prob * 100:.1f}%"],
            textposition="inside",
            insidetextanchor="middle",
        )
    )

    # 50% decision threshold line
    fig.add_vline(
        x=50,
        line_width=2,
        line_dash="dash",
        line_color="#475569",
        annotation_text="50% Threshold",
        annotation_position="top",
    )

    fig.update_layout(
        barmode="stack",
        height=140,
        margin=dict(l=10, r=10, t=25, b=10),
        xaxis=dict(range=[0, 100], title="Probability (%)", showgrid=True),
        yaxis=dict(showticklabels=False),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )

    st.plotly_chart(fig, use_container_width=True)


def render_comparison_chart(results: Dict[str, Dict[str, Any]]):
    """
    Render grouped bar chart comparing all models on the same sample.
    """
    models = list(results.keys())
    mature_probs = [results[m]["mature_probability"] * 100 for m in models]
    immature_probs = [results[m]["immature_probability"] * 100 for m in models]

    fig = go.Figure()

    fig.add_trace(
        go.Bar(
            x=models,
            y=immature_probs,
            name="Immature Probability (%)",
            marker=dict(color="#38bdf8"),
            text=[f"{v:.1f}%" for v in immature_probs],
            textposition="auto",
        )
    )

    fig.add_trace(
        go.Bar(
            x=models,
            y=mature_probs,
            name="Mature Probability (%)",
            marker=dict(color="#10b981"),
            text=[f"{v:.1f}%" for v in mature_probs],
            textposition="auto",
        )
    )

    fig.add_hline(
        y=50,
        line_width=1.5,
        line_dash="dot",
        line_color="#94a3b8",
        annotation_text="Decision Boundary (50%)",
    )

    fig.update_layout(
        barmode="group",
        height=320,
        margin=dict(l=10, r=10, t=30, b=10),
        yaxis=dict(range=[0, 105], title="Predicted Class Probability (%)"),
        xaxis=dict(title="Predictive Modality"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )

    st.plotly_chart(fig, use_container_width=True)


def render_benchmark_table():
    """Render verified test set benchmark comparison table."""
    st.markdown(
        """
| Benchmark Modality | Classifier Backbone | Test Accuracy | Balanced Acc | Macro F1 | ROC-AUC | Brier Score |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Image-Only** | MobileNetV3-Small (Transfer Learning) | **86.49%** | **86.36%** | **0.8610** | **0.9329** | **0.0990** |
| **Multimodal** | MobileNetV3 + Environmental MLP | **86.33%** | **86.12%** | **0.8591** | **0.9301** | **0.1004** |
| **Environment-Only** | HistGradientBoostingClassifier | **66.31%** | **64.70%** | **0.6481** | **0.6786** | **0.2260** |
| *Majority Class Baseline* | *Constant Immature Prior* | *59.31%* | *50.00%* | *0.3723* | *0.5000* | *0.4069* |
        """
    )
    st.caption(
        "Evaluated on the official quarantined benchmark test partition (N = 1,214 crops) "
        "strictly grouped by parent image to prevent spatial-temporal leakage."
    )


def render_limitations_callout():
    """Render scientific limitations and research transparency warning."""
    with st.expander("🔬 Research Transparency & Scientific Findings", expanded=True):
        st.markdown(
            """
**1. Benchmark Performance Parity (Image-Only vs. Multimodal)**  
In our research study, the **Multimodal model (86.33%) did not outperform the Image-Only model (86.49%)** aggregate-wide. 
Visual features carry decisive morphological evidence (cap curvature, margin inrolling, gill development) that dominates prediction.

**2. The Co-Occurrence Bottleneck (72.8% Mixed Frames)**  
In commercial cultivation, **72.8% of parent camera frames capture both mature and immature mushrooms simultaneously** on the same substrate block. 
Because ambient environmental telemetry is uniform across the entire block at any timestamp $t$, ambient sensors cannot resolve millimeter-scale intra-cluster developmental differences.

**3. Cross-Cycle Environmental Generalization**  
The dataset is drawn from two distinct seasonal cultivation cycles. The multimodal model demonstrated performance stabilization on Cycle I (89.45% vs 88.89% image-only), but ambient thermal shifts in Cycle II introduced slight noise. Benchmark accuracy may vary when applied to uncalibrated external cultivation environments.
            """
        )


def render_environmental_input_form(
    prefix: str = "env",
    default_preset: str = "Chamber Benchmark Average",
) -> Dict[str, float]:
    """
    Render 11 validated numeric inputs grouped by category with preset selection.
    """
    preset_choice = st.selectbox(
        "Load Empirical Condition Preset",
        options=list(ENVIRONMENTAL_PRESETS.keys()),
        index=list(ENVIRONMENTAL_PRESETS.keys()).index(default_preset)
        if default_preset in ENVIRONMENTAL_PRESETS
        else 0,
        key=f"{prefix}_preset_select",
    )
    current_preset = ENVIRONMENTAL_PRESETS[preset_choice]

    readings: Dict[str, float] = {}

    # Category 1: Ambient Conditions
    with st.expander("🌡️ Ambient Microclimate Telemetry", expanded=True):
        col1, col2 = st.columns(2)
        ambient_keys = [
            "air_temperature",
            "air_humidity",
            "substrate_temperature",
            "substrate_moisture_resistive",
            "vapor_pressure_deficit_kpa",
        ]
        for idx, key in enumerate(ambient_keys):
            target_col = col1 if idx % 2 == 0 else col2
            spec = FEATURE_SCHEMA[key]
            with target_col:
                readings[key] = st.number_input(
                    label=f"{spec['label']} ({spec['unit']})",
                    min_value=float(spec["min_val"]),
                    max_value=float(spec["max_val"]),
                    value=float(current_preset.get(key, spec["default"])),
                    step=float(spec["step"]),
                    help=spec["description"],
                    key=f"{prefix}_{key}",
                )

    # Category 2: 15-Minute Short-Term Dynamics
    with st.expander("⏱️ 15-Minute Rolling Dynamics", expanded=False):
        col1, col2 = st.columns(2)
        roll15_keys = [
            "temp_roll_mean_15m",
            "temp_roll_std_15m",
            "hum_roll_mean_15m",
            "hum_roll_std_15m",
        ]
        for idx, key in enumerate(roll15_keys):
            target_col = col1 if idx % 2 == 0 else col2
            spec = FEATURE_SCHEMA[key]
            with target_col:
                readings[key] = st.number_input(
                    label=f"{spec['label']} ({spec['unit']})",
                    min_value=float(spec["min_val"]),
                    max_value=float(spec["max_val"]),
                    value=float(current_preset.get(key, spec["default"])),
                    step=float(spec["step"]),
                    help=spec["description"],
                    key=f"{prefix}_{key}",
                )

    # Category 3: 60-Minute Trends
    with st.expander("⏳ 60-Minute Rolling Trends", expanded=False):
        col1, col2 = st.columns(2)
        roll60_keys = [
            "temp_roll_mean_60m",
            "hum_roll_mean_60m",
        ]
        for idx, key in enumerate(roll60_keys):
            target_col = col1 if idx % 2 == 0 else col2
            spec = FEATURE_SCHEMA[key]
            with target_col:
                readings[key] = st.number_input(
                    label=f"{spec['label']} ({spec['unit']})",
                    min_value=float(spec["min_val"]),
                    max_value=float(spec["max_val"]),
                    value=float(current_preset.get(key, spec["default"])),
                    step=float(spec["step"]),
                    help=spec["description"],
                    key=f"{prefix}_{key}",
                )

    return readings
