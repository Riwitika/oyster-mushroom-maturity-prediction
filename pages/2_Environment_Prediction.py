"""
Environment-Only Oyster Mushroom Maturity Prediction Page.
"""

import streamlit as st

st.set_page_config(
    page_title="Environment-Only Prediction | Oyster Mushroom Maturity",
    page_icon="🌡️",
    layout="wide",
)

from src.app.components import (
    render_header,
    render_probability_gauge,
    render_environmental_input_form,
)
from src.app.model_loader import get_environment_predictor
from src.app.utilities import validate_environmental_input


def main():
    render_header(
        title="Environment-Only Oyster Mushroom Maturity Prediction",
        subtitle="Microclimate Sensor Telemetry Classifier (HistGradientBoosting)",
    )

    st.markdown(
        """
        Predict oyster mushroom maturity stage using **11 cross-cycle environmental sensor measurements alone**.
        This model evaluates chamber microclimate patterns without any visual imagery or camera telemetry.
        """
    )

    col1, col2 = st.columns([1, 1], gap="large")

    with col1:
        st.subheader("1. Enter Microclimate Sensor Telemetry")
        raw_readings = render_environmental_input_form(prefix="env_page")

    with col2:
        st.subheader("2. Model Inference & Prediction")

        is_valid, err_msg, cleaned_readings = validate_environmental_input(raw_readings)

        if not is_valid:
            st.error(f"Input Validation Error: {err_msg}")
        else:
            run_btn = st.button("🌡️ Predict Maturity from Telemetry", type="primary", use_container_width=True)

            if run_btn or is_valid:
                try:
                    predictor = get_environment_predictor()

                    with st.spinner("Evaluating environmental microclimate signatures..."):
                        prediction = predictor.predict_environment(cleaned_readings)

                    render_probability_gauge(
                        mature_prob=prediction["mature_probability"],
                        immature_prob=prediction["immature_probability"],
                        predicted_class=prediction["predicted_class"],
                        confidence=prediction["confidence"],
                        model_name="HistGradientBoosting",
                    )

                    st.markdown("#### Input Telemetry Summary")
                    scol1, scol2 = st.columns(2)
                    with scol1:
                        st.write(f"• **Air Temp:** {cleaned_readings['air_temperature']:.1f} °C")
                        st.write(f"• **Air Humidity:** {cleaned_readings['air_humidity']:.1f} %")
                        st.write(f"• **Substrate Temp:** {cleaned_readings['substrate_temperature']:.1f} °C")
                        st.write(f"• **Substrate Moisture:** {cleaned_readings['substrate_moisture_resistive']:.0f}")
                    with scol2:
                        st.write(f"• **VPD:** {cleaned_readings['vapor_pressure_deficit_kpa']:.2f} kPa")
                        st.write(f"• **15m Temp Mean:** {cleaned_readings['temp_roll_mean_15m']:.1f} °C")
                        st.write(f"• **15m Hum Mean:** {cleaned_readings['hum_roll_mean_15m']:.1f} %")
                        st.write(f"• **Features Used:** 11 cross-cycle numerical features")

                    with st.expander("⚠️ Theoretical Limitation: The Mixed-Frame Bottleneck", expanded=True):
                        st.warning(
                            """
                            **Room-Level Telemetry vs. Local Morphology**:  
                            72.8% of camera frames depict both mature and immature mushrooms growing simultaneously on the 
                            same substrate block. Because all mushrooms on a block experience the exact same ambient sensor readings, 
                            environmental models reach an information-theoretic ceiling (~75% maximum theoretical accuracy). 
                            This model provides valuable macroclimate priors (66.31% test accuracy), but cannot differentiate individual adjacent caps.
                            """
                        )

                except Exception as e:
                    st.error(f"Inference Failure: {str(e)}")

    st.divider()
    st.caption("Environment-Only Benchmark: 66.31% Test Accuracy • 0.6481 Macro F1 • Quarantined N = 1,214 Crops")


if __name__ == "__main__":
    main()
