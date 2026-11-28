"""
Oyster Mushroom Maturity Prediction Web Application.
Main Dashboard and System Overview.
"""

from pathlib import Path
import streamlit as st

# Set page config as the very first Streamlit call
st.set_page_config(
    page_title="Oyster Mushroom Maturity Prediction System",
    page_icon="🍄",
    layout="wide",
    initial_sidebar_state="expanded",
)

from src.app.components import render_header, render_benchmark_table, render_limitations_callout
from src.app.model_loader import verify_models_status

def main():
    render_header()

    st.markdown(
        """
        Welcome to the **Oyster Mushroom Maturity Prediction System**, an empirical research and operational ML platform
        developed on the 2024 Duman et al. *Annotated Oyster Mushroom Images with Environmental Context* dataset.
        
        This platform integrates three trained machine learning architectures to predict individual mushroom crop maturity 
        (**`Mature`** vs. **`Immature`**) to optimize harvest timing, prevent spore degradation, and maximize commercial yield.
        """
    )

    # Status Cards for Models
    st.subheader("1. System Status & Model Availability")
    model_status = verify_models_status()
    scol1, scol2, scol3 = st.columns(3)

    with scol1:
        s = model_status["Image-Only"]
        st.markdown(
            f"""
            <div style="border: 1px solid #e2e8f0; border-radius: 8px; padding: 16px; background-color: #f8fafc;">
                <h4>📷 Image-Only Model</h4>
                <p><b>Backbone:</b> {s['name']}</p>
                <p><b>Status:</b> {'🟢 Loaded' if s['available'] else '🔴 Missing'}</p>
                <p><b>Test Accuracy:</b> {s['test_accuracy']*100:.2f}% | <b>Macro F1:</b> {s['test_macro_f1']:.4f}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with scol2:
        s = model_status["Environment-Only"]
        st.markdown(
            f"""
            <div style="border: 1px solid #e2e8f0; border-radius: 8px; padding: 16px; background-color: #f8fafc;">
                <h4>🌡️ Environment-Only Model</h4>
                <p><b>Classifier:</b> {s['name']}</p>
                <p><b>Status:</b> {'🟢 Loaded' if s['available'] else '🔴 Missing'}</p>
                <p><b>Test Accuracy:</b> {s['test_accuracy']*100:.2f}% | <b>Macro F1:</b> {s['test_macro_f1']:.4f}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with scol3:
        s = model_status["Multimodal"]
        st.markdown(
            f"""
            <div style="border: 1px solid #e2e8f0; border-radius: 8px; padding: 16px; background-color: #f8fafc;">
                <h4>🔬 Multimodal Fusion Model</h4>
                <p><b>Fusion Head:</b> {s['name']}</p>
                <p><b>Status:</b> {'🟢 Loaded' if s['available'] else '🔴 Missing'}</p>
                <p><b>Test Accuracy:</b> {s['test_accuracy']*100:.2f}% | <b>Macro F1:</b> {s['test_macro_f1']:.4f}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.divider()

    # Section 2: Quarantined Benchmark Synthesis
    st.subheader("2. Common Quarantined Test Benchmark Synthesis")
    st.markdown(
        """
        All three models were evaluated strictly on the **quarantined benchmark test partition** ($N = 1,214$ crops), 
        grouped by parent camera image to eliminate spatial-temporal leakage:
        """
    )
    render_benchmark_table()

    st.divider()

    # Section 3: Navigation Guide to Prediction Modules
    st.subheader("3. Available Interactive Modules")
    ncol1, ncol2, ncol3, ncol4 = st.columns(4)

    with ncol1:
        st.markdown("#### 📷 Image-Only")
        st.write("Upload individual crop images ($224 \\times 224 \\times 3$) to analyze cap curvature, gill exposure, and color gradation.")
        st.page_link("pages/1_Image_Prediction.py", label="Open Image Predictor", icon="📷")

    with ncol2:
        st.markdown("#### 🌡️ Environment-Only")
        st.write("Provide 11 ambient chamber measurements to test microclimate maturity correlation without camera images.")
        st.page_link("pages/2_Environment_Prediction.py", label="Open Environment Predictor", icon="🌡️")

    with ncol3:
        st.markdown("#### 🔬 Multimodal Fusion")
        st.write("Jointly process RGB crop imagery and synchronized chamber telemetry via deep feature fusion.")
        st.page_link("pages/3_Multimodal_Prediction.py", label="Open Multimodal Predictor", icon="🔬")

    with ncol4:
        st.markdown("#### ⚖️ Model Comparison")
        st.write("Run all three models side-by-side on the exact same input sample to inspect multi-modal consensus and divergence.")
        st.page_link("pages/4_Model_Comparison.py", label="Open Model Comparison", icon="⚖️")

    st.divider()

    # Section 4: Multimodal Architecture Diagram
    st.subheader("4. Multimodal Fusion Deep Learning Architecture")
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

    # Section 5: Limitations and Research Transparency
    st.subheader("5. Research Transparency & Scope Limitations")
    render_limitations_callout()

    st.caption("Multimodal Machine Learning for Oyster Mushroom Maturity Prediction • GitHub: Riwitika/oyster-mushroom-maturity-prediction")


if __name__ == "__main__":
    main()
