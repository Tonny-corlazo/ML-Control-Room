"""Module 2 — Variable Control.

User picks: target, features, task type, preprocessing.
Everything downstream (models, metrics) keys off this.
"""
import pandas as pd
import streamlit as st


TASK_REGRESSION = "regression"
TASK_CLASSIFICATION = "classification"
TASK_CLUSTERING = "clustering"


def _infer_task(series: pd.Series) -> str:
    """Heuristic: numeric + many unique values → regression; few unique → classification."""
    if not pd.api.types.is_numeric_dtype(series):
        return TASK_CLASSIFICATION
    n_unique = series.nunique()
    if n_unique <= 10:
        return TASK_CLASSIFICATION
    return TASK_REGRESSION


def render():
    st.header("🎚️ Module 2 — Variable Control")
    st.caption("Decide what predicts what. Every choice here is logged with your experiments.")

    df = st.session_state.df
    all_cols = list(df.columns)

    if "var_config" not in st.session_state:
        st.session_state.var_config = None

    col_left, col_right = st.columns([1, 1])

    # ── Task type ──
    with col_left:
        st.markdown("**1. Task type**")
        task = st.radio(
            "What are you doing?",
            [TASK_CLASSIFICATION, TASK_REGRESSION, TASK_CLUSTERING],
            horizontal=True,
            key="task_type",
            help="Classification = predict a category. Regression = predict a number. "
                 "Clustering = find groups, no target.",
        )

    # ── Target ──
    with col_right:
        st.markdown("**2. Target column**")
        bin_config = None
        if task == TASK_CLUSTERING:
            st.info("Clustering has no target — skipped.")
            target = None
        else:
            target = st.selectbox(
                "Which column are you predicting?",
                all_cols,
                key="target_col",
            )
            if target:
                inferred = _infer_task(df[target])
                is_numeric = pd.api.types.is_numeric_dtype(df[target])

                if inferred != task:
                    st.warning(
                        f"Heads up: `{target}` looks like **{inferred}** data "
                        f"({df[target].nunique()} unique values). "
                        f"You selected **{task}**. That's allowed, but check it's intentional."
                    )

                # ── NEW: offer binning when classifying a continuous numeric column ──
                if task == TASK_CLASSIFICATION and is_numeric and df[target].nunique() > 10:
                    st.markdown("**⚠️ This column is continuous.**")
                    st.caption(
                        "Classification needs discrete classes. Either bin this column "
                        "or switch to regression."
                    )
                    bin_mode = st.radio(
                        "How should we bin it?",
                        ["Quantile bins (equal-sized groups)", "Fixed-width bins", "Don't bin (may fail)"],
                        key="bin_mode",
                    )
                    if bin_mode.startswith("Quantile"):
                        n_bins = st.slider("Number of bins", 2, 10, 3, key="bin_n_q")
                        bin_config = {"mode": "quantile", "n_bins": n_bins}
                    elif bin_mode.startswith("Fixed"):
                        n_bins = st.slider("Number of bins", 2, 10, 3, key="bin_n_f")
                        bin_config = {"mode": "fixed", "n_bins": n_bins}
                    else:
                        bin_config = None

    # ── Features ──
    st.markdown("**3. Feature columns**")
    default_features = [c for c in all_cols if c != target]
    features = st.multiselect(
        "Which columns are inputs?",
        options=default_features,
        default=default_features,
        key="feature_cols",
    )

    if not features:
        st.warning("Pick at least one feature.")
        return

    # ── Preprocessing ──
    st.markdown("**4. Preprocessing**")
    p1, p2, p3 = st.columns(3)
    with p1:
        drop_na = st.checkbox("Drop rows with missing values", value=True, key="pp_dropna")
    with p2:
        scale_numeric = st.checkbox("Standardize numeric features", value=True, key="pp_scale")
    with p3:
        encode_categorical = st.checkbox(
            "One-hot encode categoricals", value=True, key="pp_encode",
            help="If off, categoricals will be label-encoded instead.",
        )

    # ── Build the config ──
    config = {
        "task": task,
        "target": target,
        "features": features,
        "bin_config": bin_config,
        "preprocessing": {
            "drop_na": drop_na,
            "scale_numeric": scale_numeric,
            "encode_categorical": encode_categorical,
        },
    }

    st.divider()

    # ── Summary + lock-in ──
    st.markdown("**Config summary**")
    st.json(config, expanded=False)

    if st.button("✅ Lock in variables", type="primary", key="lock_vars"):
        st.session_state.var_config = config
        st.success("Variables locked. Move to Module 3 → Model Picker.")

    if st.session_state.var_config:
        st.info(
            f"🔒 Locked: **{st.session_state.var_config['task']}** · "
            f"target=`{st.session_state.var_config['target']}` · "
            f"{len(st.session_state.var_config['features'])} features"
        )