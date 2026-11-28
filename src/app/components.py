"""
Reusable Streamlit UI and Plotly Visual Components.

Provides clean, academic dashboard components: headers, probability charts,
comparative bar charts, benchmark metrics tables, and environmental input forms.
All visual elements adhere to a restrained, professional research presentation.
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
    """Render restrained academic header banner with optional logo."""
    if LOGO_PATH.exists():
        col1, col2 = st.columns([1, 11], vertical_alignment="center")
        with col1:
            st.image(str(LOGO_PATH), width=56)
        with col2:
            st.markdown(
                f"<h2 style='margin: 0; color: #0f172a; font-weight: 700;'>{title}</h2>"
                f"<p style='margin: 4px 0 0 0; color: #475569; font-size: 1.05rem;'>{subtitle}</p>",
                unsafe_allow_html=True,
            )
    else:
        st.markdown(
            f"<h2 style='margin: 0; color: #0f172a; font-weight: 700;'>{title}</h2>"
            f"<p style='margin: 4px 0 0 0; color: #475569; font-size: 1.05rem;'>{subtitle}</p>",
            unsafe_allow_html=True,
        )
    st.divider()


def render_probability_gauge(
    mature_prob: float,
    immature_prob: float,
    predicted_class: str,
    confidence: float,
    model_name: Optional[str] = None,
):
    """
    Render clean, compact prediction summary cards and horizontal probability chart.
    """
    is_mature = predicted_class == "Mature"
    stage_color = "#16a34a" if is_mature else "#2563eb"
    stage_bg = "#f0fdf4" if is_mature else "#eff6ff"
    stage_border = "#bbf7d0" if is_mature else "#bfdbfe"

    # Compact metric cards
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(
            f"""
            <div style="background-color: {stage_bg}; border: 1px solid {stage_border}; border-radius: 6px; padding: 10px 14px; text-align: center;">
                <span style="font-size: 0.8rem; font-weight: 600; color: #475569; text-transform: uppercase;">Predicted Stage</span>
                <div style="font-size: 1.35rem; font-weight: 700; color: {stage_color}; margin-top: 2px;">{predicted_class.upper()}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(
            f"""
            <div style="background-color: #f8fafc; border: 1px solid #e2e8f0; border-radius: 6px; padding: 10px 14px; text-align: center;">
                <span style="font-size: 0.8rem; font-weight: 600; color: #475569; text-transform: uppercase;">Model Confidence</span>
                <div style="font-size: 1.35rem; font-weight: 700; color: #0f172a; margin-top: 2px;">{confidence * 100:.1f}%</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col3:
        st.markdown(
            f"""
            <div style="background-color: #f8fafc; border: 1px solid #e2e8f0; border-radius: 6px; padding: 10px 14px; text-align: center;">
                <span style="font-size: 0.8rem; font-weight: 600; color: #475569; text-transform: uppercase;">Mature Probability</span>
                <div style="font-size: 1.35rem; font-weight: 700; color: #16a34a; margin-top: 2px;">{mature_prob * 100:.1f}%</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col4:
        st.markdown(
            f"""
            <div style="background-color: #f8fafc; border: 1px solid #e2e8f0; border-radius: 6px; padding: 10px 14px; text-align: center;">
                <span style="font-size: 0.8rem; font-weight: 600; color: #475569; text-transform: uppercase;">Immature Probability</span>
                <div style="font-size: 1.35rem; font-weight: 700; color: #2563eb; margin-top: 2px;">{immature_prob * 100:.1f}%</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.write("")

    # Clean horizontal stacked probability bar
    fig = go.Figure()

    fig.add_trace(
        go.Bar(
            y=["Target Class"],
            x=[immature_prob * 100],
            name="Immature",
            orientation="h",
            marker=dict(color="#3b82f6"),
            hovertemplate="Immature: %{x:.2f}%<extra></extra>",
            text=[f"Immature: {immature_prob * 100:.1f}%"],
            textposition="inside",
            insidetextanchor="middle",
            textfont=dict(color="#ffffff", size=12),
        )
    )

    fig.add_trace(
        go.Bar(
            y=["Target Class"],
            x=[mature_prob * 100],
            name="Mature",
            orientation="h",
            marker=dict(color="#16a34a"),
            hovertemplate="Mature: %{x:.2f}%<extra></extra>",
            text=[f"Mature: {mature_prob * 100:.1f}%"],
            textposition="inside",
            insidetextanchor="middle",
            textfont=dict(color="#ffffff", size=12),
        )
    )

    fig.add_vline(
        x=50,
        line_width=1.5,
        line_dash="dash",
        line_color="#334155",
        annotation_text="50% Decision Threshold",
        annotation_position="top",
        annotation_font=dict(size=11, color="#334155"),
    )

    fig.update_layout(
        barmode="stack",
        height=110,
        margin=dict(l=10, r=10, t=25, b=10),
        xaxis=dict(
            range=[0, 100],
            title="Class Probability (%)",
            title_font=dict(size=12, color="#334155"),
            tickfont=dict(size=11, color="#334155"),
            showgrid=True,
            gridcolor="#e2e8f0",
        ),
        yaxis=dict(showticklabels=False),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            font=dict(size=11, color="#334155"),
        ),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )

    st.plotly_chart(fig, use_container_width=True)


def render_comparison_chart(results: Dict[str, Dict[str, Any]]):
    """
    Render clean grouped bar chart comparing all three models on the same sample.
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
            marker=dict(color="#3b82f6"),
            text=[f"{v:.1f}%" for v in immature_probs],
            textposition="auto",
            textfont=dict(size=11),
        )
    )

    fig.add_trace(
        go.Bar(
            x=models,
            y=mature_probs,
            name="Mature Probability (%)",
            marker=dict(color="#16a34a"),
            text=[f"{v:.1f}%" for v in mature_probs],
            textposition="auto",
            textfont=dict(size=11),
        )
    )

    fig.add_hline(
        y=50,
        line_width=1.5,
        line_dash="dot",
        line_color="#64748b",
        annotation_text="50% Decision Boundary",
        annotation_font=dict(size=11, color="#64748b"),
    )

    fig.update_layout(
        barmode="group",
        height=300,
        margin=dict(l=10, r=10, t=30, b=10),
        yaxis=dict(
            range=[0, 105],
            title="Predicted Probability (%)",
            title_font=dict(size=12, color="#334155"),
            tickfont=dict(size=11, color="#334155"),
            showgrid=True,
            gridcolor="#e2e8f0",
        ),
        xaxis=dict(
            title="",
            tickfont=dict(size=11, color="#334155"),
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            font=dict(size=11, color="#334155"),
        ),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )

    st.plotly_chart(fig, use_container_width=True)


def render_benchmark_table():
    """Render verified test set benchmark comparison table."""
    st.markdown(
        """
| Predictive Modality | Model Architecture | Test Accuracy | Balanced Accuracy | Macro F1 | ROC-AUC | Brier Score |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Image-Only** | MobileNetV3-Small (Fine-Tuned) | **86.49%** | **86.36%** | **0.8610** | **0.9329** | **0.0990** |
| **Multimodal** | MobileNetV3 + Environmental MLP | **86.33%** | **86.12%** | **0.8591** | **0.9301** | **0.1004** |
| **Environment-Only** | HistGradientBoostingClassifier | **66.31%** | **64.70%** | **0.6481** | **0.6786** | **0.2260** |
| *Majority Class Baseline* | *Constant Immature Prior* | *59.31%* | *50.00%* | *0.3723* | *0.5000* | *0.4069* |
        """
    )
    st.caption(
        "Evaluated on the quarantined benchmark test partition (N = 1,214 crops) "
        "strictly grouped by parent image to prevent spatial and temporal data leakage."
    )


def render_limitations_callout():
    """Render scientific limitations and research context."""
    with st.expander("Research Context and Evaluation Limitations", expanded=True):
        st.markdown(
            """
**1. Benchmark Modality Comparison**  
In empirical evaluation on the common benchmark test set, the **multimodal model (86.33% accuracy) achieved comparable performance to the image-only model (86.49% accuracy)**. 
Visual features carry the primary discriminative signal for individual crop maturity stages. Adding macroclimate environmental telemetry provides stability in certain conditions (such as Cycle I) but does not yield a substantial aggregate gain.

**2. Spatial Resolution and Mixed-Maturity Frames**  
In commercial oyster mushroom cultivation, approximately **72.8% of camera frames depict both mature and immature mushrooms simultaneously** on the same substrate bag. 
Because environmental telemetry reflects chamber-wide conditions, all individual mushrooms on a given block share identical sensor values at any timestamp. 
Ambient sensors cannot distinguish intra-cluster maturity differences among neighboring caps.

**3. Generalization Across Cultivation Cycles**  
The dataset comprises two distinct seasonal cultivation cycles with differing baseline temperature and humidity ranges. 
While models were validated using leakage-safe group partitions, performance on novel growing facilities with different sensor calibrations or ambient control regimes may deviate from benchmark results.
            """
        )


def render_environmental_input_form(
    prefix: str = "env",
    default_preset: str = "Chamber Benchmark Average",
) -> Dict[str, float]:
    """
    Render 11 validated numeric inputs grouped by category with preset selection.
    Clean academic styling without decorative emojis.
    """
    preset_choice = st.selectbox(
        "Condition Preset",
        options=list(ENVIRONMENTAL_PRESETS.keys()),
        index=list(ENVIRONMENTAL_PRESETS.keys()).index(default_preset)
        if default_preset in ENVIRONMENTAL_PRESETS
        else 0,
        key=f"{prefix}_preset_select",
    )
    current_preset = ENVIRONMENTAL_PRESETS[preset_choice]

    readings: Dict[str, float] = {}

    # Category 1: Ambient Conditions
    with st.expander("Ambient Microclimate Measurements", expanded=True):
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
    with st.expander("Short-Term Dynamics (15-Minute Rolling Statistics)", expanded=False):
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
    with st.expander("Long-Term Trends (60-Minute Rolling Statistics)", expanded=False):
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
