"""
Oyster Mushroom Maturity Prediction System.
Research Dashboard and Comparative Machine Learning Evaluation Platform.
"""

import os
from pathlib import Path
from PIL import Image
import pandas as pd
import streamlit as st

# Application configuration - restrained academic theme, sidebar collapsed
st.set_page_config(
    page_title="Oyster Mushroom Maturity Prediction System",
    layout="wide",
    initial_sidebar_state="collapsed",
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
    """Render project overview and benchmark summary tab."""
    st.markdown(
        """
        The **Oyster Mushroom Maturity Prediction System** is a research framework developed on the 2024 Duman et al. 
        dataset (*Annotated Oyster Mushroom Images with Environmental Context*). It evaluates three distinct machine learning 
        formulations for individual crop maturity classification (**Mature** vs. **Immature**) to support precision harvesting.
        """
    )

    st.subheader("Model Status and Validation Summary")
    model_status = verify_models_status()
    scol1, scol2, scol3 = st.columns(3)

    with scol1:
        s = model_status["Image-Only"]
        st.markdown(
            f"""
            <div style="border: 1px solid #cbd5e1; border-radius: 6px; padding: 14px; background-color: #f8fafc; color: #0f172a;">
                <h4 style="margin: 0 0 6px 0; color: #0f172a; font-size: 1.05rem;">Image-Only Classifier</h4>
                <p style="margin: 3px 0; color: #334155; font-size: 0.9rem;"><b>Backbone:</b> {s['name']}</p>
                <p style="margin: 3px 0; color: #334155; font-size: 0.9rem;"><b>Status:</b> {'Active' if s['available'] else 'Unavailable'}</p>
                <p style="margin: 3px 0; color: #334155; font-size: 0.9rem;"><b>Test Accuracy:</b> {s['test_accuracy']*100:.2f}% | <b>Macro F1:</b> {s['test_macro_f1']:.4f}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with scol2:
        s = model_status["Environment-Only"]
        st.markdown(
            f"""
            <div style="border: 1px solid #cbd5e1; border-radius: 6px; padding: 14px; background-color: #f8fafc; color: #0f172a;">
                <h4 style="margin: 0 0 6px 0; color: #0f172a; font-size: 1.05rem;">Environment-Only Classifier</h4>
                <p style="margin: 3px 0; color: #334155; font-size: 0.9rem;"><b>Model:</b> {s['name']}</p>
                <p style="margin: 3px 0; color: #334155; font-size: 0.9rem;"><b>Status:</b> {'Active' if s['available'] else 'Unavailable'}</p>
                <p style="margin: 3px 0; color: #334155; font-size: 0.9rem;"><b>Test Accuracy:</b> {s['test_accuracy']*100:.2f}% | <b>Macro F1:</b> {s['test_macro_f1']:.4f}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with scol3:
        s = model_status["Multimodal"]
        st.markdown(
            f"""
            <div style="border: 1px solid #cbd5e1; border-radius: 6px; padding: 14px; background-color: #f8fafc; color: #0f172a;">
                <h4 style="margin: 0 0 6px 0; color: #0f172a; font-size: 1.05rem;">Multimodal Fusion Classifier</h4>
                <p style="margin: 3px 0; color: #334155; font-size: 0.9rem;"><b>Fusion Head:</b> {s['name']}</p>
                <p style="margin: 3px 0; color: #334155; font-size: 0.9rem;"><b>Status:</b> {'Active' if s['available'] else 'Unavailable'}</p>
                <p style="margin: 3px 0; color: #334155; font-size: 0.9rem;"><b>Test Accuracy:</b> {s['test_accuracy']*100:.2f}% | <b>Macro F1:</b> {s['test_macro_f1']:.4f}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.write("")
    st.subheader("Benchmark Test Set Performance (N = 1,214 Crops)")
    render_benchmark_table()

    st.write("")
    st.info(
        "Use the tabs above to test individual models on benchmark samples or custom inputs, "
        "or navigate to Model Comparison for side-by-side evaluation."
    )


def render_image_prediction_tab():
    """Render Image-Only prediction interface."""
    st.subheader("Image-Only Crop Maturity Prediction")
    st.markdown("Evaluates individual mushroom crop maturity from RGB image data using a fine-tuned MobileNetV3-Small classifier.")

    col1, col2 = st.columns([1, 1], gap="large")
    selected_image: Image.Image = None
    image_label = ""

    with col1:
        st.markdown("##### Input Image Selection")
        mode = st.radio(
            "Source",
            options=["Benchmark Sample", "Upload Image"],
            horizontal=True,
            key="img_src_mode",
        )
        if mode == "Benchmark Sample":
            choice = st.selectbox(
                "Sample Crop",
                options=["Sample Mature Crop (Harvest Stage)", "Sample Immature Crop (Button Stage)"],
                key="img_preset_select",
            )
            sample_path = SAMPLE_MATURE_IMAGE if "Mature" in choice else SAMPLE_IMMATURE_IMAGE
            if sample_path.exists():
                is_valid, err, selected_image = validate_image_file(sample_path)
                image_label = f"Benchmark Sample: {sample_path.name}"
            else:
                st.warning("Sample asset not found.")
        else:
            up_file = st.file_uploader(
                "Upload Crop Image (JPG, PNG)",
                type=["jpg", "jpeg", "png", "webp"],
                key="img_custom_uploader",
                help="Supported formats: JPEG, PNG. Minimum resolution: 32x32 pixels.",
            )
            if up_file:
                is_valid, err, img = validate_image_file(up_file)
                if is_valid:
                    selected_image = img
                    image_label = f"Uploaded File: {up_file.name}"
                else:
                    st.error(f"Image validation failed: {err}")

        if selected_image is not None:
            st.image(
                selected_image,
                caption=f"{image_label} ({selected_image.width} × {selected_image.height} px)",
                width=280,
            )

    with col2:
        st.markdown("##### Prediction Results")
        if selected_image is None:
            st.info("Select a benchmark sample or upload a custom image to generate predictions.")
        else:
            if st.button("Run Image-Only Prediction", type="primary", key="btn_run_image_pred"):
                try:
                    predictor = get_image_predictor()
                    temp_path = save_image_to_tempfile(selected_image)

                    with st.spinner("Processing image..."):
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

                    st.caption(
                        "Classification is generated by the fine-tuned MobileNetV3-Small convolutional network based on "
                        "global image features. Outputs represent calibrated class probabilities on the target crop."
                    )

                except Exception as e:
                    st.error(f"Inference error: {str(e)}")


def render_environment_prediction_tab():
    """Render Environment-Only prediction interface."""
    st.subheader("Environment-Only Crop Maturity Prediction")
    st.markdown("Evaluates mushroom maturity stage from 11 environmental sensor measurements using a Histogram-Based Gradient Boosting Classifier.")

    col1, col2 = st.columns([1, 1], gap="large")

    with col1:
        st.markdown("##### Environmental Telemetry Inputs")
        raw_env = render_environmental_input_form(prefix="env_only")
        is_valid, err_msg, cleaned_env = validate_environmental_input(raw_env)
        if not is_valid:
            st.error(f"Validation error: {err_msg}")

    with col2:
        st.markdown("##### Prediction Results")
        if not is_valid:
            st.warning("Please configure valid environmental readings.")
        else:
            if st.button("Run Environment-Only Prediction", type="primary", key="btn_run_env_pred"):
                try:
                    predictor = get_environment_predictor()
                    with st.spinner("Evaluating telemetry features..."):
                        pred = predictor.predict_environment(cleaned_env)

                    render_probability_gauge(
                        mature_prob=pred["mature_probability"],
                        immature_prob=pred["immature_probability"],
                        predicted_class=pred["predicted_class"],
                        confidence=pred["confidence"],
                        model_name="HistGradientBoosting",
                    )

                    st.markdown("##### Telemetry Feature Summary")
                    scol1, scol2 = st.columns(2)
                    with scol1:
                        st.markdown(f"- Air Temperature: **{cleaned_env['air_temperature']:.1f} °C**")
                        st.markdown(f"- Air Humidity: **{cleaned_env['air_humidity']:.1f} %**")
                        st.markdown(f"- Substrate Temperature: **{cleaned_env['substrate_temperature']:.1f} °C**")
                    with scol2:
                        st.markdown(f"- Substrate Moisture: **{cleaned_env['substrate_moisture_resistive']:.0f}**")
                        st.markdown(f"- Vapor Pressure Deficit: **{cleaned_env['vapor_pressure_deficit_kpa']:.2f} kPa**")
                        st.markdown("- Total Features Evaluated: **11 common features**")

                    with st.expander("Spatial Granularity Limitation", expanded=True):
                        st.markdown(
                            "In commercial cultivation, approximately 72.8% of camera frames contain mature and immature "
                            "mushrooms concurrently on the same substrate block. Because environmental sensors record chamber-wide "
                            "telemetry, neighboring mushrooms share identical environmental vectors. This limits the ability of "
                            "ambient sensor data alone to resolve individual crop maturity differences."
                        )

                except Exception as e:
                    st.error(f"Inference error: {str(e)}")


def render_multimodal_tab():
    """Render Multimodal prediction interface."""
    st.subheader("Multimodal Fusion Maturity Prediction")
    st.markdown("Fuses visual crop morphology and chamber environmental telemetry through a joint late-fusion deep neural network.")

    col1, col2 = st.columns([1, 1], gap="large")
    selected_image: Image.Image = None
    image_label = ""

    with col1:
        st.markdown("##### Input Configuration")
        sub_tab_img, sub_tab_env = st.tabs(["Image Stream", "Environmental Stream"])

        with sub_tab_img:
            m_mode = st.radio("Image Source", ["Benchmark Sample", "Upload Image"], horizontal=True, key="multi_img_src")
            if m_mode == "Benchmark Sample":
                m_pick = st.selectbox("Sample Crop", ["Sample Mature Crop", "Sample Immature Crop"], key="multi_img_pick")
                p = SAMPLE_MATURE_IMAGE if "Mature" in m_pick else SAMPLE_IMMATURE_IMAGE
                if p.exists():
                    is_valid, err, selected_image = validate_image_file(p)
                    image_label = p.name
            else:
                up_f = st.file_uploader("Upload Crop Image", type=["jpg", "jpeg", "png", "webp"], key="multi_img_uploader")
                if up_f:
                    is_valid, err, img = validate_image_file(up_f)
                    if is_valid:
                        selected_image = img
                        image_label = up_f.name
                    else:
                        st.error(err)

            if selected_image:
                st.image(selected_image, caption=f"Selected: {image_label}", width=260)

        with sub_tab_env:
            raw_env = render_environmental_input_form(prefix="multi_stream")
            is_env_ok, env_err, cleaned_env = validate_environmental_input(raw_env)
            if not is_env_ok:
                st.error(env_err)

    with col2:
        st.markdown("##### Prediction Results")
        if selected_image is None:
            st.info("Select or upload an image in the Image Stream tab.")
        elif not is_env_ok:
            st.warning("Please configure valid environmental telemetry in the Environmental Stream tab.")
        else:
            if st.button("Run Multimodal Prediction", type="primary", key="btn_run_multi_pred"):
                try:
                    predictor = get_multimodal_predictor()
                    temp_p = save_image_to_tempfile(selected_image)

                    with st.spinner("Executing multimodal forward pass..."):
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

                    st.markdown(
                        f"""
                        <div style="background-color: #f8fafc; border: 1px solid #e2e8f0; border-radius: 6px; padding: 12px; margin-top: 12px; font-size: 0.9rem; color: #334155;">
                            <b>Modality Inputs Confirmed:</b><br/>
                            • Visual Input: Resized to 224 × 224 × 3 RGB tensor<br/>
                            • Environmental Input: 11 standardized telemetry features (Air Temp: {cleaned_env['air_temperature']:.1f} °C, Humidity: {cleaned_env['air_humidity']:.1f} %)
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                except Exception as e:
                    st.error(f"Multimodal inference error: {str(e)}")


def render_comparison_tab():
    """Render 3-way comparative evaluation tab."""
    st.subheader("Comparative Multi-Model Evaluation")
    st.markdown("Evaluates Image-Only, Environment-Only, and Multimodal models concurrently on the same sample.")

    col1, col2 = st.columns([1, 1], gap="large")
    selected_image: Image.Image = None
    image_label = ""

    with col1:
        st.markdown("##### Input Configuration")
        c_mode = st.radio("Image Source", ["Benchmark Sample", "Upload Image"], horizontal=True, key="comp_img_src")
        if c_mode == "Benchmark Sample":
            c_pick = st.selectbox("Sample Crop", ["Sample Mature Crop", "Sample Immature Crop"], key="comp_img_pick")
            cp = SAMPLE_MATURE_IMAGE if "Mature" in c_pick else SAMPLE_IMMATURE_IMAGE
            if cp.exists():
                is_valid, err, selected_image = validate_image_file(cp)
                image_label = cp.name
        else:
            c_up = st.file_uploader("Upload Crop Image", type=["jpg", "jpeg", "png", "webp"], key="comp_img_uploader")
            if c_up:
                is_valid, err, img = validate_image_file(c_up)
                if is_valid:
                    selected_image = img
                    image_label = c_up.name
                else:
                    st.error(err)

        if selected_image:
            st.image(selected_image, caption=f"Selected: {image_label}", width=240)

        raw_env = render_environmental_input_form(prefix="comp_stream")
        is_env_ok, env_err, cleaned_env = validate_environmental_input(raw_env)
        if not is_env_ok:
            st.error(env_err)

    with col2:
        st.markdown("##### Comparative Evaluation Results")
        if selected_image is None or not is_env_ok:
            st.info("Configure both an input image and environmental telemetry on the left.")
        else:
            if st.button("Run Model Comparison", type="primary", key="btn_run_comp_eval"):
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

                    # Compact aligned cards
                    c_col1, c_col2, c_col3 = st.columns(3)
                    for (name, res), target_col in zip(comp_results.items(), [c_col1, c_col2, c_col3]):
                        with target_col:
                            is_mat = res["predicted_class"] == "Mature"
                            bg = "#f0fdf4" if is_mat else "#eff6ff"
                            border = "#bbf7d0" if is_mat else "#bfdbfe"
                            badge_color = "#16a34a" if is_mat else "#2563eb"
                            st.markdown(
                                f"""
                                <div style="background-color: {bg}; border: 1px solid {border}; border-radius: 6px; padding: 12px; margin-bottom: 8px; color: #0f172a;">
                                    <div style="font-size: 0.85rem; font-weight: 600; color: #475569;">{name}</div>
                                    <div style="font-size: 1.25rem; font-weight: 700; color: {badge_color}; margin: 4px 0;">
                                        {res['predicted_class'].upper()}
                                    </div>
                                    <div style="font-size: 0.85rem; color: #334155; margin: 2px 0;">Confidence: <b>{res['confidence']*100:.1f}%</b></div>
                                    <div style="font-size: 0.85rem; color: #334155; margin: 2px 0;">Mature: <b>{res['mature_probability']*100:.1f}%</b></div>
                                    <div style="font-size: 0.85rem; color: #334155; margin: 2px 0;">Immature: <b>{res['immature_probability']*100:.1f}%</b></div>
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
                                "Mature Probability": f"{res['mature_probability']*100:.2f}%",
                                "Immature Probability": f"{res['immature_probability']*100:.2f}%",
                            }
                        )
                    st.table(pd.DataFrame(t_rows))

                    st.markdown(
                        """
                        <div style="background-color: #f8fafc; border: 1px solid #e2e8f0; border-radius: 6px; padding: 12px; font-size: 0.9rem; color: #334155;">
                            <b>Modality Comparison Context:</b> Different models evaluate distinct feature representations. 
                            The image-only model inspects localized visual morphology; the environment-only model captures macroclimate conditions; 
                            the multimodal network integrates both representations. In empirical testing on the common quarantined benchmark test set (N = 1,214), 
                            image-only (86.49%) and multimodal (86.33%) models achieved comparable performance, while environment-only achieved 66.31%.
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                except Exception as e:
                    st.error(f"Comparison error: {str(e)}")


def render_architecture_tab():
    """Render architecture diagrams and methodology summary tab."""
    st.subheader("System Architecture and Research Methodology")
    st.markdown(
        """
        The multimodal classifier fuses visual and environmental feature streams through a late-fusion architecture:
        
        ```mermaid
        flowchart LR
            subgraph VisualStream ["Visual Processing Branch"]
                Img["Crop RGB Image (224x224x3)"] --> Backbone["MobileNetV3-Small Backbone"]
                Backbone --> Pool["Global Average Pooling"]
                Pool --> DenseV["Dense(64, ReLU) + LayerNorm + Dropout(0.3)"]
            end
            subgraph EnvStream ["Environmental Processing Branch"]
                Env["11 Standardized Features"] --> DenseE1["Dense(32, ReLU) + BatchNorm"]
                DenseE1 --> DenseE2["Dense(16, ReLU) + BatchNorm"]
            end
            subgraph LateFusion ["Late Fusion Head"]
                DenseV --> Concat["Concatenation (80-dim)"]
                DenseE2 --> Concat
                Concat --> FusedDense["Dense(32, ReLU) + Dropout(0.3)"]
                FusedDense --> Softmax["Dense(2, Softmax) -> [P(Immature), P(Mature)]"]
            end
        ```
        """
    )

    st.write("")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown(
            """
            ##### Model Pipeline Specifications
            - **Visual Encoder:** MobileNetV3-Small pre-trained on ImageNet, fine-tuned in two stages (warmup + top-30 layer joint optimization).
            - **Environmental Encoder:** Multi-layer perceptron processing 11 z-score normalized cross-cycle telemetry variables.
            - **Fusion Head:** 80-dimensional concatenated latent representation projected through a regularized classification layer.
            - **Class Indexing:** Strict invariant mapping `0: Immature, 1: Mature`.
            """
        )
    with col2:
        st.markdown(
            """
            ##### Dataset and Splitting Protocol
            - **Dataset:** 2024 Duman et al. Annotated Oyster Mushroom Images with Environmental Context (two cultivation cycles).
            - **Common Benchmark Population:** Exactly 7,635 matched samples (5,527 train, 894 validation, 1,214 test).
            - **Group Partitioning:** Strictly partitioned by `parent_image_id` to guarantee zero spatial-temporal data leakage across splits.
            - **Quarantined Test Set:** Single-shot evaluation on 1,214 held-out crops.
            """
        )

    st.divider()
    render_limitations_callout()


def main():
    render_header()

    tab_overview, tab_img, tab_env, tab_multi, tab_comp, tab_arch = st.tabs(
        [
            "Overview & Benchmark",
            "Image-Only Prediction",
            "Environment-Only Prediction",
            "Multimodal Prediction",
            "Model Comparison",
            "Architecture & Details",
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
    st.caption("Multimodal Machine Learning for Oyster Mushroom Maturity Prediction | Riwitika/oyster-mushroom-maturity-prediction")


if __name__ == "__main__":
    main()
