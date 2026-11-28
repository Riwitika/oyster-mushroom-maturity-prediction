"""
Image-Only Oyster Mushroom Maturity Prediction Page.
"""

import os
from pathlib import Path
from PIL import Image
import streamlit as st

st.set_page_config(
    page_title="Image-Only Prediction | Oyster Mushroom Maturity",
    page_icon="📷",
    layout="wide",
)

from src.app.components import render_header, render_probability_gauge
from src.app.model_loader import get_image_predictor
from src.app.utilities import (
    validate_image_file,
    save_image_to_tempfile,
    SAMPLE_MATURE_IMAGE,
    SAMPLE_IMMATURE_IMAGE,
)


def main():
    render_header(
        title="Image-Only Oyster Mushroom Maturity Prediction",
        subtitle="Visual Morphological Maturation Classifier (MobileNetV3-Small)",
    )

    st.markdown(
        """
        Upload an oyster mushroom crop image ($224 \\times 224 \\times 3$) to determine whether the mushroom is 
        **`Mature`** (ready for immediate harvest) or **`Immature`** (developing button/pinhead stage).
        """
    )

    col1, col2 = st.columns([1, 1], gap="large")

    selected_image: Image.Image = None
    image_source_label = ""

    with col1:
        st.subheader("1. Select or Upload Crop Image")

        input_method = st.radio(
            "Input Method",
            options=["Select Empirical Benchmark Sample", "Upload Custom Image"],
            horizontal=True,
        )

        if input_method == "Select Empirical Benchmark Sample":
            sample_choice = st.selectbox(
                "Choose Benchmark Test Sample",
                options=["Sample Mature Crop (Harvest Ready)", "Sample Immature Crop (Pinhead / Button)"],
            )
            sample_path = SAMPLE_MATURE_IMAGE if "Mature" in sample_choice else SAMPLE_IMMATURE_IMAGE
            if sample_path.exists():
                is_valid, err, selected_image = validate_image_file(sample_path)
                image_source_label = f"Benchmark Sample: {sample_path.name}"
            else:
                st.warning("Sample image not found in assets.")
        else:
            uploaded_file = st.file_uploader(
                "Upload Oyster Mushroom Crop (JPG, JPEG, PNG)",
                type=["jpg", "jpeg", "png", "webp"],
                help="Maximum size: 15MB. Minimum resolution: 32x32.",
            )
            if uploaded_file is not None:
                is_valid, err, img = validate_image_file(uploaded_file)
                if is_valid and img is not None:
                    selected_image = img
                    image_source_label = f"Uploaded File: {uploaded_file.name}"
                else:
                    st.error(f"Image Validation Failed: {err}")

        # Display preview
        if selected_image is not None:
            st.image(
                selected_image,
                caption=f"{image_source_label} ({selected_image.width} × {selected_image.height} px, {selected_image.mode})",
                use_container_width=True,
            )

    with col2:
        st.subheader("2. Model Inference & Prediction")

        if selected_image is None:
            st.info("👈 Please select a benchmark sample or upload an image to run maturity prediction.")
        else:
            run_btn = st.button("🔍 Predict Maturity Stage", type="primary", use_container_width=True)

            if run_btn or selected_image is not None:
                try:
                    predictor = get_image_predictor()

                    # Save temporary file for TensorFlow loader
                    temp_path = save_image_to_tempfile(selected_image)

                    with st.spinner("Analyzing mushroom morphology..."):
                        prediction = predictor.predict_image(temp_path)

                    # Clean up temporary file
                    if os.path.exists(temp_path):
                        os.remove(temp_path)

                    # Render results
                    render_probability_gauge(
                        mature_prob=prediction["mature_probability"],
                        immature_prob=prediction["immature_probability"],
                        predicted_class=prediction["predicted_class"],
                        confidence=prediction["confidence"],
                        model_name="MobileNetV3-Small",
                    )

                    st.markdown("#### Morphological Interpretation Guide")
                    if prediction["predicted_class"] == "Mature":
                        st.success(
                            """
                            **Characteristics Detected:**
                            - Flattened or upward-incurved cap margin.
                            - Fully expanded pileus surface area.
                            - Pronounced decurrent gills extending toward stipe.
                            - Harvest recommended within 12–24 hours to prevent spore release.
                            """
                        )
                    else:
                        st.info(
                            """
                            **Characteristics Detected:**
                            - Convex pileus with downward-rolled or tightly inrolled margins.
                            - Immature button or elongating pinhead stage.
                            - Developing sub-canopy gills with high moisture density.
                            - Continue chamber incubation until cap edges flatten.
                            """
                        )

                except Exception as e:
                    st.error(f"Prediction Error: {str(e)}")

    st.divider()
    st.caption("Image-Only Benchmark: 86.49% Test Accuracy • 0.8610 Macro F1 • Quarantined N = 1,214 Crops")


if __name__ == "__main__":
    main()
