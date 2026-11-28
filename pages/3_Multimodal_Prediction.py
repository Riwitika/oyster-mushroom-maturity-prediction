"""
Multimodal Oyster Mushroom Maturity Prediction Page.
"""

import os
from pathlib import Path
from PIL import Image
import streamlit as st

st.set_page_config(
    page_title="Multimodal Prediction | Oyster Mushroom Maturity",
    page_icon="🔬",
    layout="wide",
)

from src.app.components import (
    render_header,
    render_probability_gauge,
    render_environmental_input_form,
)
from src.app.model_loader import get_multimodal_predictor
from src.app.utilities import (
    validate_image_file,
    validate_environmental_input,
    save_image_to_tempfile,
    SAMPLE_MATURE_IMAGE,
    SAMPLE_IMMATURE_IMAGE,
)


def main():
    render_header(
        title="Multimodal Oyster Mushroom Maturity Prediction",
        subtitle="Deep Late Fusion of Visual Embeddings and Environmental Telemetry",
    )

    st.markdown(
        """
        Synchronously fuses visual crop morphology ($224 \\times 224 \\times 3$) and 11 chamber environmental 
        telemetry measurements through a joint late-fusion deep neural network (MobileNetV3-Small + Environmental MLP).
        """
    )

    col1, col2 = st.columns([1, 1], gap="large")

    selected_image: Image.Image = None
    image_label = ""

    with col1:
        st.subheader("1. Dual-Stream Inputs")

        tab_img, tab_env = st.tabs(["📷 Image Input", "🌡️ Environmental Telemetry"])

        with tab_img:
            img_choice_mode = st.radio(
                "Image Selection Mode",
                options=["Empirical Benchmark Sample", "Upload Image"],
                horizontal=True,
                key="multi_img_mode",
            )

            if img_choice_mode == "Empirical Benchmark Sample":
                sample_select = st.selectbox(
                    "Benchmark Sample",
                    options=["Sample Mature Crop", "Sample Immature Crop"],
                    key="multi_sample_select",
                )
                sample_path = SAMPLE_MATURE_IMAGE if "Mature" in sample_select else SAMPLE_IMMATURE_IMAGE
                if sample_path.exists():
                    is_valid, err, selected_image = validate_image_file(sample_path)
                    image_label = f"Benchmark Sample: {sample_path.name}"
            else:
                uploaded_file = st.file_uploader(
                    "Upload Mushroom Crop Image",
                    type=["jpg", "jpeg", "png", "webp"],
                    key="multi_uploader",
                )
                if uploaded_file is not None:
                    is_valid, err, img = validate_image_file(uploaded_file)
                    if is_valid and img is not None:
                        selected_image = img
                        image_label = f"Uploaded File: {uploaded_file.name}"
                    else:
                        st.error(f"Image Error: {err}")

            if selected_image is not None:
                st.image(
                    selected_image,
                    caption=f"{image_label} ({selected_image.width} × {selected_image.height} px)",
                    use_container_width=True,
                )

        with tab_env:
            raw_readings = render_environmental_input_form(prefix="multi_page")
            is_env_valid, env_err, cleaned_readings = validate_environmental_input(raw_readings)
            if not is_env_valid:
                st.error(f"Environmental Error: {env_err}")

    with col2:
        st.subheader("2. Multimodal Model Inference")

        if selected_image is None:
            st.info("👈 Please select or upload an image in the 'Image Input' tab to proceed.")
        elif not is_env_valid:
            st.warning("⚠️ Please resolve environmental telemetry validation errors in the 'Environmental Telemetry' tab.")
        else:
            run_btn = st.button("🔬 Execute Multimodal Prediction", type="primary", use_container_width=True)

            if run_btn or (selected_image is not None and is_env_valid):
                try:
                    predictor = get_multimodal_predictor()

                    temp_path = save_image_to_tempfile(selected_image)

                    with st.spinner("Executing multimodal late fusion forward pass..."):
                        prediction = predictor.predict_multimodal(
                            image_path=temp_path,
                            environment_readings=cleaned_readings,
                        )

                    if os.path.exists(temp_path):
                        os.remove(temp_path)

                    render_probability_gauge(
                        mature_prob=prediction["mature_probability"],
                        immature_prob=prediction["immature_probability"],
                        predicted_class=prediction["predicted_class"],
                        confidence=prediction["confidence"],
                        model_name="Multimodal Fusion",
                    )

                    st.markdown("#### Multimodal Synchronized Inputs")
                    col_m1, col_m2 = st.columns(2)
                    with col_m1:
                        st.markdown(
                            f"""
                            **Visual Modality:**
                            - Input: RGB Crop ($224 \\times 224 \\times 3$)
                            - Latent Vector: 64-dim Dense embedding
                            - Primary Features: Margin curvature, cap surface, gills
                            """
                        )
                    with col_m2:
                        st.markdown(
                            f"""
                            **Environmental Modality:**
                            - Features: 11 Z-score scaled telemetry inputs
                            - Latent Vector: 16-dim Dense MLP embedding
                            - Chamber Temp: {cleaned_readings['air_temperature']:.1f}°C, Hum: {cleaned_readings['air_humidity']:.1f}%
                            """
                        )

                except Exception as e:
                    st.error(f"Multimodal Prediction Failure: {str(e)}")

    st.divider()
    st.caption("Multimodal Benchmark: 86.33% Test Accuracy • 0.8591 Macro F1 • 0.9301 ROC-AUC")


if __name__ == "__main__":
    main()
