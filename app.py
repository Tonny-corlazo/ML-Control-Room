"""ML Experiment Control Room — main entry point."""
import streamlit as st
from modules.state import init_state, has_data
from modules import data_intake

st.set_page_config(
    page_title="ML Control Room",
    page_icon="🎛️",
    layout="wide",
)

init_state()

# ─── SIDEBAR ───
with st.sidebar:
    st.title("🎛️ Control Room")
    st.caption("You drive. The model measures.")

    st.divider()

    # Progress indicator
    st.markdown("**Modules**")
    st.markdown(f"{'✅' if has_data() else '⬜'} 1. Data intake")
    st.markdown(f"{'✅' if st.session_state.get('var_config') else '⬜'} 2. Variable control")
    st.markdown(f"{'✅' if st.session_state.get('fe_config') else '⬜'} 2.5. Feature engineering")
    st.markdown(f"{'✅' if st.session_state.get('model_config') else '⬜'} 3. Model picker")
    st.markdown(f"{'✅' if st.session_state.get('last_result') else '⬜'} 4. Experiment runner")
    st.markdown("⬜ 5. Results inspector")
    st.markdown("⬜ 6. Comparison engine")

    st.divider()

    # Quick sample loader
    if st.button("📦 Load sample dataset", use_container_width=True):
        import pandas as pd
        import numpy as np
        from modules.state import set_dataframe
        rng = np.random.default_rng(42)
        n = 200
        df = pd.DataFrame({
            "feature_1": rng.normal(size=n),
            "feature_2": rng.normal(size=n),
            "feature_3": rng.normal(size=n),
        })
        df["target"] = (df["feature_1"] + 0.5 * df["feature_2"] + 0.3 * rng.normal(size=n) > 0).astype(int)
        set_dataframe(df, source="sample", meta={"filename": "builtin_sample"})
        st.rerun()

# ─── MAIN AREA ───
st.title("🎛️ ML Experiment Control Room")

if not has_data():
    st.info("👈 Start with **Module 1: Data Intake** below.")
    data_intake.render()
else:
    # Module 1
    data_intake.render()
    st.divider()

    # Module 2 — Variable Control
    from modules import variable_control
    variable_control.render()

    # Module 2.5 — Feature Engineering
    if st.session_state.get("var_config"):
        st.divider()
        from modules import feature_engineering
        feature_engineering.render()

    # Module 3 — Model Picker
    if st.session_state.get("var_config"):
        st.divider()
        from modules import model_picker
        model_picker.render()

    # Module 4 — Experiment Runner
    if st.session_state.get("model_config"):
        st.divider()
        from modules import training
        training.render()