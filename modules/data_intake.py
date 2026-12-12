"""Module 1 — Data Intake.

Three ways to get a DataFrame into the control room:
  1. Upload a CSV
  2. Type observations manually (st.data_editor)
  3. Generate synthetic data with parameters you control
"""
import io
import numpy as np
import pandas as pd
import streamlit as st
from modules.state import set_dataframe, has_data, clear_data


# ─────────────────────────────────────────────────────────────
# TAB 1: CSV UPLOAD
# ─────────────────────────────────────────────────────────────
def _csv_upload_tab():
    st.markdown("**Upload a CSV file.** First row must be headers.")

    uploaded = st.file_uploader("Choose a CSV", type=["csv"], key="csv_uploader")
    if uploaded is None:
        st.caption("No file yet. Try the sample dataset in the sidebar if you're just exploring.")
        return

    try:
        df = pd.read_csv(uploaded)
    except Exception as e:
        st.error(f"Could not parse CSV: {e}")
        return

    st.success(f"Loaded **{len(df):,} rows × {len(df.columns)} columns**")
    st.dataframe(df.head(20), use_container_width=True)

    if st.button("✅ Use this dataset", key="use_csv", type="primary"):
        set_dataframe(df, source="csv", meta={"filename": uploaded.name})
        st.rerun()


# ─────────────────────────────────────────────────────────────
# TAB 2: MANUAL ENTRY
# ─────────────────────────────────────────────────────────────
def _manual_entry_tab():
    st.markdown("**Type or paste observations.** Edit cells like a spreadsheet. Add rows at the bottom.")

    # Let the user define the initial column layout
    with st.expander("⚙️ Define columns", expanded=not has_data()):
        cols_input = st.text_input(
            "Comma-separated column names",
            value="feature_1, feature_2, target",
            key="manual_cols",
        )
        col_names = [c.strip() for c in cols_input.split(",") if c.strip()]

    if not col_names:
        st.warning("Define at least one column.")
        return

    # Build or reuse an editable DataFrame
    if "manual_df" not in st.session_state or list(st.session_state.manual_df.columns) != col_names:
        st.session_state.manual_df = pd.DataFrame(
            np.nan, index=range(5), columns=col_names
        )

    edited = st.data_editor(
        st.session_state.manual_df,
        num_rows="dynamic",
        use_container_width=True,
        key="manual_editor",
    )
    st.session_state.manual_df = edited

    # Drop rows that are entirely blank
    cleaned = edited.dropna(how="all").reset_index(drop=True)

    st.caption(f"Rows with data: **{len(cleaned)}**")

    if st.button("✅ Use this dataset", key="use_manual", type="primary"):
        if len(cleaned) < 2:
            st.error("Need at least 2 rows to do anything useful.")
            return
        set_dataframe(cleaned, source="manual", meta={"n_rows": len(cleaned)})
        st.rerun()


# ─────────────────────────────────────────────────────────────
# TAB 3: SYNTHETIC GENERATOR
# ─────────────────────────────────────────────────────────────
def _synthetic_tab():
    st.markdown("**Generate synthetic data.** You control the size, noise, and relationships.")

    c1, c2, c3 = st.columns(3)
    n_rows = c1.slider("Rows", 50, 5000, 500, step=50)
    n_features = c2.slider("Features", 1, 10, 3)
    noise = c3.slider("Noise level", 0.0, 1.0, 0.2, step=0.05)

    task = st.radio(
        "What kind of target?",
        ["Regression (continuous)", "Classification (binary)", "Clustering (no target)"],
        horizontal=True,
    )

    seed = st.number_input("Random seed", value=42, step=1)

    if st.button("🎲 Generate", key="gen_synth", type="primary"):
        rng = np.random.default_rng(int(seed))

        # Features: correlated gaussian blobs
        X = rng.normal(size=(n_rows, n_features))
        # Add some structure so models can actually learn something
        for i in range(1, n_features):
            X[:, i] += 0.3 * X[:, 0]

        df = pd.DataFrame(X, columns=[f"feature_{i+1}" for i in range(n_features)])

        # Build target
        if task.startswith("Regression"):
            w = rng.normal(size=n_features)
            y = X @ w + noise * rng.normal(size=n_rows)
            df["target"] = y

        elif task.startswith("Classification"):
            w = rng.normal(size=n_features)
            logit = X @ w + noise * rng.normal(size=n_rows)
            df["target"] = (logit > np.median(logit)).astype(int)

        else:  # clustering
            st.info("No target column added — clustering will run on features only.")

        set_dataframe(
            df, source="synthetic",
            meta={"n_rows": n_rows, "n_features": n_features, "noise": noise,
                  "task": task, "seed": int(seed)},
        )
        st.rerun()


# ─────────────────────────────────────────────────────────────
# MAIN ENTRY
# ─────────────────────────────────────────────────────────────
def render():
    st.header("📥 Module 1 — Data Intake")
    st.caption("Three ways in. Pick one, then move on to variable control.")

    # If data is already loaded, show a summary + option to clear
    if has_data():
        df = st.session_state.df
        st.success(
            f"**Dataset loaded** — source: `{st.session_state.df_source}` "
            f"· {len(df):,} rows · {len(df.columns)} cols"
        )
        with st.expander("Preview", expanded=False):
            st.dataframe(df.head(20), use_container_width=True)
            st.caption("Column types:")
            st.json(st.session_state.schema)

        if st.button("🗑️ Clear dataset", type="secondary"):
            clear_data()
            st.rerun()
        return

    tab_csv, tab_manual, tab_synth = st.tabs(
        ["📄 Upload CSV", "✍️ Manual Entry", "🎲 Synthetic"]
    )
    with tab_csv:
        _csv_upload_tab()
    with tab_manual:
        _manual_entry_tab()
    with tab_synth:
        _synthetic_tab()