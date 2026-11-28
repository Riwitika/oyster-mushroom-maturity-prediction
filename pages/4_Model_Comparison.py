"""
Head-to-Head Three-Model Comparison Page.
"""

import os
from pathlib import Path
from PIL import Image
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Model Comparison | Oyster Mushroom Maturity",
    page_icon="⚖️",
    layout="wide",
)

from src.app.components import (
    render_header,
    render_comparison_chart,
    render_environmental_input_form,
)
from src.app.model_loader import (
    get_image_predictor,
    get_environment_predictor,
    get_multimodal_predictor,
)
from src.app.utilities import (
    validate_image_file,
    validate_environmental_input,
    save_image_to_tempfile,
    SAMPLE_MATURE_IMAGE,
    SAMPLE_IMMATURE_IMAGE,
)


def main():
    render_header(
        title="Comparative Multi-Model Evaluation",
        subtitle="Side-by-Side Analysis Across Image-Only, Environment-Only, and Multimodal Modalities",
    )

    st.markdown(
        """
        Evaluate and compare predictions from all three trained models on the exact same mushroom sample.
        Inspect how different modalities converge or diverge, and why vision dominates macroclimate signals.
        """
    )

    # Inputs layout
    col_in1, col_in2 = st.columns([1, 1], gap="large")

    selected_image: Image.Image = None
    image_label = ""

    with col_in1:
        st.subheader("1. Sample Crop Image")
        img_mode = st.radio(
            "Image Input Mode",
            options=["Benchmark Sample Preset", "Upload Custom Image"],
            horizontal=True,
            key="comp_img_mode",
        )
        if img_mode == "Benchmark Sample Preset":
            sample_pick = st.selectbox(
                "Preset Image",
                options=["Sample Mature Crop", "Sample Immature Crop"],
                key="comp_preset_pick",
            )
            sample_file = SAMPLE_MATURE_IMAGE if "Mature" in sample_pick else SAMPLE_IMMATURE_IMAGE
            if sample_file.exists():
                is_valid, err, selected_image = validate_image_file(sample_file)
                image_label = sample_file.name
        else:
            up_file = st.file_uploader(
                "Upload Mushroom Image",
                type=["jpg", "jpeg", "png", "webp"],
                key="comp_file_uploader",
            )
            if up_file:
                is_valid, err, img = validate_image_file(up_file)
                if is_valid:
                    selected_image = img
                    image_label = up_file.name
                else:
                    st.error(err)

        if selected_image:
            st.image(selected_image, caption=f"Selected: {image_label}", use_container_width=True)

    with col_in2:
        st.subheader("2. Sample Environmental Telemetry")
        raw_env = render_environmental_input_form(prefix="comp_env")
        is_env_ok, env_err, cleaned_env = validate_environmental_input(raw_env)
        if not is_env_ok:
            st.error(f"Environmental Error: {env_err}")

    st.divider()

    # Comparison Execution
    st.subheader("3. Comparative Head-to-Head Results")

    if selected_image is None:
        st.info("👈 Please select or upload a crop image to enable comparative inference.")
    elif not is_env_ok:
        st.warning("⚠️ Please resolve environmental telemetry inputs to run comparison.")
    else:
        run_comp = st.button("⚖️ Run Comparative Inference (All 3 Models)", type="primary", use_container_width=True)

        if run_comp or (selected_image is not None and is_env_ok):
            try:
                temp_img_path = save_image_to_tempfile(selected_image)

                with st.spinner("Executing Image-Only, Environment-Only, and Multimodal inference..."):
                    # 1. Image-only
                    img_pred = get_image_predictor().predict_image(temp_img_path)

                    # 2. Environment-only
                    env_pred = get_environment_predictor().predict_environment(cleaned_env)

                    # 3. Multimodal
                    multi_pred = get_multimodal_predictor().predict_multimodal(
                        image_path=temp_img_path,
                        environment_readings=cleaned_env,
                    )

                if os.path.exists(temp_img_path):
                    os.remove(temp_img_path)

                comparison_data = {
                    "Image-Only (MobileNetV3)": img_pred,
                    "Environment-Only (HistGB)": env_pred,
                    "Multimodal Fusion": multi_pred,
                }

                # Three side-by-side metric cards
                rcol1, rcol2, rcol3 = st.columns(3)

                for (name, res), target_col in zip(comparison_data.items(), [rcol1, rcol2, rcol3]):
                    with target_col:
                        is_mat = res["predicted_class"] == "Mature"
                        card_bg = "#f0fdf4" if is_mat else "#f0f9ff"
                        card_border = "#86efac" if is_mat else "#bae6fd"
                        badge_color = "#16a34a" if is_mat else "#0284c7"
                        st.markdown(
                            f"""
                            <div style="background-color: {card_bg}; border: 1.5px solid {card_border}; border-radius: 8px; padding: 14px; margin-bottom: 12px; color: #0f172a;">
                                <h4 style="margin: 0; color: #0f172a;">{name}</h4>
                                <p style="font-size: 1.4rem; font-weight: 700; color: {badge_color}; margin: 6px 0;">
                                    {res['predicted_class'].upper()}
                                </p>
                                <p style="margin: 2px 0; color: #334155;"><b>Confidence:</b> {res['confidence']*100:.1f}%</p>
                                <p style="margin: 2px 0; color: #334155;"><b>Mature Prob:</b> {res['mature_probability']*100:.1f}%</p>
                                <p style="margin: 2px 0; color: #334155;"><b>Immature Prob:</b> {res['immature_probability']*100:.1f}%</p>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )

                # Plotly Comparison Bar Chart
                st.markdown("#### Probability Distribution Comparison")
                render_comparison_chart(comparison_data)

                # Summary Table
                st.markdown("#### Detailed Prediction Metrics")
                summary_rows = []
                for name, res in comparison_data.items():
                    summary_rows.append(
                        {
                            "Modality / Model": name,
                            "Predicted Class": res["predicted_class"],
                            "Decision Confidence": f"{res['confidence']*100:.2f}%",
                            "Mature Probability": f"{res['mature_probability']*100:.2f}%",
                            "Immature Probability": f"{res['immature_probability']*100:.2f}%",
                            "Modality Input Type": "Visual Image ($224 \\times 224$)"
                            if "Image-Only" in name
                            else ("11 Ambient Sensors" if "Environment" in name else "Image + 11 Sensors"),
                        }
                    )
                st.table(pd.DataFrame(summary_rows))

                # Educational Analysis on Divergence
                st.info(
                    """
                    **Scientific Note on Modality Divergence & Information Complementarity**:  
                    Different models can produce differing predictions because they observe completely distinct information spaces:
                    - **Image-Only** examines localized cap flattening, margin curvature, and gill formation.
                    - **Environment-Only** evaluates ambient chamber climate (thermal accumulation and transpiration vapor deficit).
                    - **Multimodal Fusion** arbitrates between visual embeddings and environmental priors.
                    
                    When visual and environmental predictions conflict, the multimodal model typically follows the visual stream because local morphology is the definitive physical determinant of oyster mushroom maturity.
                    """
                )

            except Exception as e:
                st.error(f"Comparative Inference Failed: {str(e)}")

    st.divider()
    st.caption("Benchmark Comparison: Image-Only (86.49%) • Multimodal (86.33%) • Environment-Only (66.31%)")


if __name__ == "__main__":
    main()
