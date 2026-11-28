"""
Oyster Mushroom Maturity Prediction Web Application.
Main Dashboard with Multi-Tab Interactive Prediction System.
"""

import os
from pathlib import Path
from PIL import Image
import pandas as pd
import streamlit as st

# Must be the very first Streamlit call
st.set_page_config(
    page_title="Oyster Mushroom Maturity Prediction System",
    page_icon="🍄",
    layout="wide",
    initial_sidebar_state="expanded",
)

from src.app.components import (
    render_header,
    render_benchmark_table,
    render_limitations_callout,
    render_probability_gauge,
    render_comparison_chart,
    render_environmental_input_form,
)
from src.app.model_loader import (
    get_image_predictor,
    get_environment_predictor,
    get_multimodal_predictor,
    verify_models_status,
)
from src.app.utilities import (
    validate_image_file,
    validate_environmental_input,
    save_image_to_tempfile,
    SAMPLE_MATURE_IMAGE,
    SAMPLE_IMMATURE_IMAGE,
)


def render_overview_tab():
    """Render the executive overview and benchmark synthesis tab."""
    st.markdown(
        """
        Welcome to the **Oyster Mushroom Maturity Prediction System**, an empirical research and operational ML platform
        developed on the 2024 Duman et al. *Annotated Oyster Mushroom Images with Environmental Context* dataset.
        
        This platform integrates three trained machine learning architectures to predict individual mushroom crop maturity 
        (**`Mature`** vs. **`Immature`**) to optimize harvest timing, prevent spore degradation, and maximize commercial yield.
        """
    )

    st.subheader("1. System Status & Model Availability")
    model_status = verify_models_status()
    scol1, scol2, scol3 = st.columns(3)

    with scol1:
        s = model_status["Image-Only"]
        st.markdown(
            f"""
            <div style="border: 1px solid #cbd5e1; border-radius: 8px; padding: 16px; background-color: #f8fafc; color: #0f172a;">
                <h4 style="margin-top:0; color: #0f172a;">📷 Image-Only Model</h4>
                <p style="margin: 4px 0; color: #334155;"><b>Backbone:</b> {s['name']}</p>
                <p style="margin: 4px 0; color: #334155;"><b>Status:</b> {'🟢 Loaded' if s['available'] else '🔴 Missing'}</p>
                <p style="margin: 4px 0; color: #334155;"><b>Test Accuracy:</b> {s['test_accuracy']*100:.2f}% | <b>Macro F1:</b> {s['test_macro_f1']:.4f}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with scol2:
        s = model_status["Environment-Only"]
        st.markdown(
            f"""
            <div style="border: 1px solid #cbd5e1; border-radius: 8px; padding: 16px; background-color: #f8fafc; color: #0f172a;">
                <h4 style="margin-top:0; color: #0f172a;">🌡️ Environment-Only Model</h4>
                <p style="margin: 4px 0; color: #334155;"><b>Classifier:</b> {s['name']}</p>
                <p style="margin: 4px 0; color: #334155;"><b>Status:</b> {'🟢 Loaded' if s['available'] else '🔴 Missing'}</p>
                <p style="margin: 4px 0; color: #334155;"><b>Test Accuracy:</b> {s['test_accuracy']*100:.2f}% | <b>Macro F1:</b> {s['test_macro_f1']:.4f}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with scol3:
        s = model_status["Multimodal"]
        st.markdown(
            f"""
            <div style="border: 1px solid #cbd5e1; border-radius: 8px; padding: 16px; background-color: #f8fafc; color: #0f172a;">
                <h4 style="margin-top:0; color: #0f172a;">🔬 Multimodal Fusion Model</h4>
                <p style="margin: 4px 0; color: #334155;"><b>Fusion Head:</b> {s['name']}</p>
                <p style="margin: 4px 0; color: #334155;"><b>Status:</b> {'🟢 Loaded' if s['available'] else '🔴 Missing'}</p>
                <p style="margin: 4px 0; color: #334155;"><b>Test Accuracy:</b> {s['test_accuracy']*100:.2f}% | <b>Macro F1:</b> {s['test_macro_f1']:.4f}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.divider()

    st.subheader("2. Quarantined Benchmark Synthesis (N = 1,214 Crops)")
    render_benchmark_table()

    st.divider()

    st.subheader("3. How to Use This Dashboard")
    st.info(
        """
        👉 **Switch to any tab above** to use the interactive prediction tools:
        - **📷 Image-Only**: Upload a mushroom crop image or choose a benchmark sample.
        - **🌡️ Environment-Only**: Test 11 chamber sensor readings with condition presets.
        - **🔬 Multimodal**: Synchronously fuse an image and 11 sensor readings.
        - **⚖️ Model Comparison**: Run all three models side-by-side on the same sample.
        """
    )


def render_image_prediction_tab():
    """Render interactive Image-Only prediction interface."""
    st.subheader("📷 Image-Only Crop Maturity Prediction")
    st.write("Upload an individual mushroom crop image or select a benchmark sample to diagnose pileus curvature and maturity stage.")

    col1, col2 = st.columns([1, 1], gap="large")
    selected_image: Image.Image = None
    image_label = ""

    with col1:
        st.markdown("##### 1. Select Crop Image")
        mode = st.radio(
            "Image Source",
            options=["Benchmark Sample Preset", "Upload Custom Image"],
            horizontal=True,
            key="tab_img_mode",
        )
        if mode == "Benchmark Sample Preset":
            choice = st.selectbox(
                "Benchmark Crop Preset",
                options=["Sample Mature Crop (Harvest Ready)", "Sample Immature Crop (Pinhead / Button)"],
                key="tab_img_sample_select",
            )
            sample_path = SAMPLE_MATURE_IMAGE if "Mature" in choice else SAMPLE_IMMATURE_IMAGE
            if sample_path.exists():
                is_valid, err, selected_image = validate_image_file(sample_path)
                image_label = f"Benchmark Sample: {sample_path.name}"
            else:
                st.warning("Sample image not found in assets.")
        else:
            up_file = st.file_uploader(
                "Upload Image (JPG, PNG, JPEG)",
                type=["jpg", "jpeg", "png", "webp"],
                key="tab_img_uploader",
            )
            if up_file:
                is_valid, err, img = validate_image_file(up_file)
                if is_valid:
                    selected_image = img
                    image_label = f"Uploaded: {up_file.name}"
                else:
                    st.error(f"Image Error: {err}")

        if selected_image is not None:
            st.image(
                selected_image,
                caption=f"{image_label} ({selected_image.width} × {selected_image.height} px)",
                use_container_width=True,
            )

    with col2:
        st.markdown("##### 2. Inference Results")
        if selected_image is None:
            st.info("👈 Please select or upload a crop image on the left.")
        else:
            if st.button("🔍 Run Image-Only Prediction", type="primary", key="btn_run_img_tab"):
                try:
                    predictor = get_image_predictor()
                    temp_path = save_image_to_tempfile(selected_image)

                    with st.spinner("Analyzing mushroom morphology..."):
                        pred = predictor.predict_image(temp_path)

                    if os.path.exists(temp_path):
                        os.remove(temp_path)

                    render_probability_gauge(
                        mature_prob=pred["mature_probability"],
                        immature_prob=pred["immature_probability"],
                        predicted_class=pred["predicted_class"],
                        confidence=pred["confidence"],
                        model_name="MobileNetV3-Small",
                    )

                    if pred["predicted_class"] == "Mature":
                        st.success("✅ **Mature**: Pileus expanded, edges flattened or upturned. Harvest recommended.")
                    else:
                        st.info("🌱 **Immature**: Downward curled pileus, button/pinhead stage. Continue incubation.")

                except Exception as e:
                    st.error(f"Inference Error: {str(e)}")


def render_environment_prediction_tab():
    """Render interactive Environment-Only prediction interface."""
    st.subheader("🌡️ Environment-Only Crop Maturity Prediction")
    st.write("Predict maturity using 11 chamber sensor telemetry readings without any camera imagery.")

    col1, col2 = st.columns([1, 1], gap="large")

    with col1:
        st.markdown("##### 1. Sensor Telemetry Inputs")
        raw_env = render_environmental_input_form(prefix="tab_env")
        is_valid, err_msg, cleaned_env = validate_environmental_input(raw_env)
        if not is_valid:
            st.error(f"Validation Error: {err_msg}")

    with col2:
        st.markdown("##### 2. Inference Results")
        if not is_valid:
            st.warning("⚠️ Please provide valid sensor readings on the left.")
        else:
            if st.button("🌡️ Run Environment-Only Prediction", type="primary", key="btn_run_env_tab"):
                try:
                    predictor = get_environment_predictor()
                    with st.spinner("Evaluating microclimate telemetry..."):
                        pred = predictor.predict_environment(cleaned_env)

                    render_probability_gauge(
                        mature_prob=pred["mature_probability"],
                        immature_prob=pred["immature_probability"],
                        predicted_class=pred["predicted_class"],
                        confidence=pred["confidence"],
                        model_name="HistGradientBoosting",
                    )

                    with st.expander("⚠️ Information-Theoretic Ceiling", expanded=True):
                        st.caption(
                            "Note: 72.8% of frames contain mature and immature mushrooms simultaneously on the same bag. "
                            "Ambient chamber sensors provide macroclimate priors (66.31% benchmark accuracy) but cannot resolve neighboring individual caps."
                        )

                except Exception as e:
                    st.error(f"Inference Error: {str(e)}")


def render_multimodal_tab():
    """Render interactive Multimodal prediction interface."""
    st.subheader("🔬 Multimodal Fusion Maturity Prediction")
    st.write("Synchronously evaluates visual crop morphology and chamber environmental telemetry via late fusion.")

    col1, col2 = st.columns([1, 1], gap="large")
    selected_image: Image.Image = None
    image_label = ""

    with col1:
        st.markdown("##### 1. Dual-Stream Inputs")
        sub_tab_img, sub_tab_env = st.tabs(["📷 Image Input", "🌡️ Environmental Telemetry"])

        with sub_tab_img:
            m_mode = st.radio("Image Source", ["Benchmark Sample", "Upload Custom"], horizontal=True, key="tab_multi_img_mode")
            if m_mode == "Benchmark Sample":
                m_pick = st.selectbox("Benchmark Sample", ["Sample Mature Crop", "Sample Immature Crop"], key="tab_multi_pick")
                p = SAMPLE_MATURE_IMAGE if "Mature" in m_pick else SAMPLE_IMMATURE_IMAGE
                if p.exists():
                    is_valid, err, selected_image = validate_image_file(p)
                    image_label = p.name
            else:
                up_f = st.file_uploader("Upload Crop Image", type=["jpg", "jpeg", "png", "webp"], key="tab_multi_up")
                if up_f:
                    is_valid, err, img = validate_image_file(up_f)
                    if is_valid:
                        selected_image = img
                        image_label = up_f.name
                    else:
                        st.error(err)

            if selected_image:
                st.image(selected_image, caption=f"Selected: {image_label}", use_container_width=True)

        with sub_tab_env:
            raw_env = render_environmental_input_form(prefix="tab_multi")
            is_env_ok, env_err, cleaned_env = validate_environmental_input(raw_env)
            if not is_env_ok:
                st.error(env_err)

    with col2:
        st.markdown("##### 2. Multimodal Fusion Results")
        if selected_image is None:
            st.info("👈 Please select or upload a crop image in the 'Image Input' tab.")
        elif not is_env_ok:
            st.warning("⚠️ Please provide valid environmental readings in the 'Environmental Telemetry' tab.")
        else:
            if st.button("🔬 Run Multimodal Prediction", type="primary", key="btn_run_multi_tab"):
                try:
                    predictor = get_multimodal_predictor()
                    temp_p = save_image_to_tempfile(selected_image)

                    with st.spinner("Executing multimodal late fusion forward pass..."):
                        pred = predictor.predict_multimodal(
                            image_path=temp_p,
                            environment_readings=cleaned_env,
                        )

                    if os.path.exists(temp_p):
                        os.remove(temp_p)

                    render_probability_gauge(
                        mature_prob=pred["mature_probability"],
                        immature_prob=pred["immature_probability"],
                        predicted_class=pred["predicted_class"],
                        confidence=pred["confidence"],
                        model_name="Multimodal Fusion",
                    )

                    st.markdown("#### Fused Representation Summary")
                    sc1, sc2 = st.columns(2)
                    with sc1:
                        st.write("• **Visual Encoder:** MobileNetV3-Small (64-dim embedding)")
                        st.write("• **Input Resolution:** 224 × 224 × 3 RGB")
                    with sc2:
                        st.write("• **Environmental Encoder:** MLP (16-dim embedding)")
                        st.write(f"• **Telemetry Inputs:** 11 features (Z-Score scaled)")

                except Exception as e:
                    st.error(f"Multimodal Inference Error: {str(e)}")


def render_comparison_tab():
    """Render 3-way comparative evaluation tab."""
    st.subheader("⚖️ Three-Model Comparative Evaluation")
    st.write("Run Image-Only, Environment-Only, and Multimodal models side-by-side on the exact same sample.")

    col1, col2 = st.columns([1, 1], gap="large")
    selected_image: Image.Image = None
    image_label = ""

    with col1:
        st.markdown("##### 1. Sample Inputs")
        c_mode = st.radio("Image Source", ["Benchmark Sample Preset", "Upload Custom"], horizontal=True, key="tab_comp_img_mode")
        if c_mode == "Benchmark Sample Preset":
            c_pick = st.selectbox("Preset", ["Sample Mature Crop", "Sample Immature Crop"], key="tab_comp_pick")
            cp = SAMPLE_MATURE_IMAGE if "Mature" in c_pick else SAMPLE_IMMATURE_IMAGE
            if cp.exists():
                is_valid, err, selected_image = validate_image_file(cp)
                image_label = cp.name
        else:
            c_up = st.file_uploader("Upload Crop Image", type=["jpg", "jpeg", "png", "webp"], key="tab_comp_up")
            if c_up:
                is_valid, err, img = validate_image_file(c_up)
                if is_valid:
                    selected_image = img
                    image_label = c_up.name
                else:
                    st.error(err)

        if selected_image:
            st.image(selected_image, caption=f"Selected: {image_label}", use_container_width=True)

        raw_env = render_environmental_input_form(prefix="tab_comp")
        is_env_ok, env_err, cleaned_env = validate_environmental_input(raw_env)
        if not is_env_ok:
            st.error(env_err)

    with col2:
        st.markdown("##### 2. Comparative Outputs")
        if selected_image is None or not is_env_ok:
            st.info("👈 Please ensure both a crop image and valid environmental telemetry are configured.")
        else:
            if st.button("⚖️ Run Head-to-Head Comparison", type="primary", key="btn_run_comp_tab"):
                try:
                    temp_p = save_image_to_tempfile(selected_image)

                    with st.spinner("Executing all three models..."):
                        img_pred = get_image_predictor().predict_image(temp_p)
                        env_pred = get_environment_predictor().predict_environment(cleaned_env)
                        multi_pred = get_multimodal_predictor().predict_multimodal(
                            image_path=temp_p,
                            environment_readings=cleaned_env,
                        )

                    if os.path.exists(temp_p):
                        os.remove(temp_p)

                    comp_results = {
                        "Image-Only (MobileNetV3)": img_pred,
                        "Environment-Only (HistGB)": env_pred,
                        "Multimodal Fusion": multi_pred,
                    }

                    # Side-by-side cards
                    c_col1, c_col2, c_col3 = st.columns(3)
                    for (name, res), target_col in zip(comp_results.items(), [c_col1, c_col2, c_col3]):
                        with target_col:
                            is_mat = res["predicted_class"] == "Mature"
                            bg = "#f0fdf4" if is_mat else "#f0f9ff"
                            border = "#86efac" if is_mat else "#bae6fd"
                            badge_color = "#16a34a" if is_mat else "#0284c7"
                            st.markdown(
                                f"""
                                <div style="background-color: {bg}; border: 1.5px solid {border}; border-radius: 8px; padding: 12px; margin-bottom: 8px; color: #0f172a;">
                                    <h4 style="margin: 0; font-size: 1rem; color: #0f172a;">{name}</h4>
                                    <p style="font-size: 1.3rem; font-weight: 700; color: {badge_color}; margin: 4px 0;">
                                        {res['predicted_class'].upper()}
                                    </p>
                                    <p style="margin: 2px 0; color: #334155;"><b>Confidence:</b> {res['confidence']*100:.1f}%</p>
                                    <p style="margin: 2px 0; color: #334155;"><b>Mature:</b> {res['mature_probability']*100:.1f}%</p>
                                    <p style="margin: 2px 0; color: #334155;"><b>Immature:</b> {res['immature_probability']*100:.1f}%</p>
                                </div>
                                """,
                                unsafe_allow_html=True,
                            )

                    render_comparison_chart(comp_results)

                    # Summary table
                    t_rows = []
                    for name, res in comp_results.items():
                        t_rows.append(
                            {
                                "Model": name,
                                "Predicted Class": res["predicted_class"],
                                "Confidence": f"{res['confidence']*100:.2f}%",
                                "Mature Prob": f"{res['mature_probability']*100:.2f}%",
                                "Immature Prob": f"{res['immature_probability']*100:.2f}%",
                            }
                        )
                    st.table(pd.DataFrame(t_rows))

                except Exception as e:
                    st.error(f"Comparison Error: {str(e)}")


def render_architecture_tab():
    """Render architecture diagrams and research transparency tab."""
    st.subheader("🔬 Architecture & Research Transparency")
    st.markdown(
        """
        ```mermaid
        flowchart LR
            subgraph VisualStream ["Visual Processing (MobileNetV3-Small)"]
                Img["Crop RGB Image (224x224x3)"] --> Backbone["Backbone + Global Pooling"]
                Backbone --> DenseV["Dense(64, ReLU) + LayerNorm + Dropout(0.3)"]
            end
            subgraph EnvStream ["Environmental Processing (MLP)"]
                Env["11 Sensor Features (Z-Score)"] --> DenseE1["Dense(32, ReLU) + BatchNorm"]
                DenseE1 --> DenseE2["Dense(16, ReLU) + BatchNorm"]
            end
            subgraph LateFusion ["Late Fusion Head"]
                DenseV --> Concat["Concatenation Layer (80-dim)"]
                DenseE2 --> Concat
                Concat --> FusedDense["Dense(32, ReLU) + Dropout(0.3)"]
                FusedDense --> Softmax["Softmax Output: [P(Immature), P(Mature)]"]
            end
        ```
        """
    )
    st.divider()
    render_limitations_callout()


def main():
    render_header()

    tab_overview, tab_img, tab_env, tab_multi, tab_comp, tab_arch = st.tabs(
        [
            "🍄 Overview & Benchmark",
            "📷 Image-Only Predictor",
            "🌡️ Environment-Only Predictor",
            "🔬 Multimodal Predictor",
            "⚖️ Model Comparison",
            "🔬 Architecture & Details",
        ]
    )

    with tab_overview:
        render_overview_tab()

    with tab_img:
        render_image_prediction_tab()

    with tab_env:
        render_environment_prediction_tab()

    with tab_multi:
        render_multimodal_tab()

    with tab_comp:
        render_comparison_tab()

    with tab_arch:
        render_architecture_tab()

    st.divider()
    st.caption("Multimodal Machine Learning for Oyster Mushroom Maturity Prediction • GitHub: Riwitika/oyster-mushroom-maturity-prediction")


if __name__ == "__main__":
    main()
