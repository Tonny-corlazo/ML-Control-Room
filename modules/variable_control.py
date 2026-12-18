"""Module 2 — Variable Control (schema-agnostic)."""
import pandas as pd
import streamlit as st
from modules.profiler import profile_columns

TASK_REGRESSION = "regression"
TASK_CLASSIFICATION = "classification"
TASK_CLUSTERING = "clustering"


def _infer_task(series: pd.Series) -> str:
    if not pd.api.types.is_numeric_dtype(series):
        return TASK_CLASSIFICATION
    return TASK_CLASSIFICATION if series.nunique() <= 10 else TASK_REGRESSION


def render():
    st.header("🎚️ Module 2 — Variable Control")
    st.caption("Decide what predicts what. Every choice here is logged with your experiments.")

    df = st.session_state.df
    all_cols = list(df.columns)
    profiles = profile_columns(df)

    identity_cols = {c: "unique value per row (identifier)" for c, p in profiles.items() if p["is_identity"]}
    high_card_cols = {c: f"{p['n_unique']} unique values" for c, p in profiles.items()
                      if p["is_high_cardinality"] and not p["is_identity"]}
    constant_cols = [c for c, p in profiles.items() if p["is_constant"]]

    col_left, col_right = st.columns([1, 1])

    # ── Task type ──
    with col_left:
        st.markdown("**1. Task type**")
        task = st.radio(
            "What are you doing?",
            [TASK_CLASSIFICATION, TASK_REGRESSION, TASK_CLUSTERING],
            horizontal=True, key="task_type",
        )

    # ── Target ──
    with col_right:
        st.markdown("**2. Target column**")
        bin_config = None
        if task == TASK_CLUSTERING:
            target = None
            st.info("Clustering has no target — skipped.")
        else:
            target = st.selectbox("Which column are you predicting?", all_cols, key="target_col")
            if target:
                inferred = _infer_task(df[target])
                if inferred != task:
                    st.warning(
                        f"`{target}` looks like **{inferred}** ({df[target].nunique()} unique). "
                        f"You chose **{task}** — intentional?"
                    )
                if task == TASK_CLASSIFICATION and pd.api.types.is_numeric_dtype(df[target]) and df[target].nunique() > 10:
                    st.markdown("**⚠️ Continuous target detected**")
                    bin_mode = st.radio(
                        "Bin the target?",
                        ["Quantile", "Fixed-width", "Don't bin (may fail)"],
                        key="bin_mode",
                    )
                    if bin_mode in ("Quantile", "Fixed-width"):
                        n_bins = st.slider("Bins", 2, 10, 3, key="bin_n")
                        bin_config = {"mode": "quantile" if bin_mode == "Quantile" else "fixed", "n_bins": n_bins}

    # ── Features ──
    st.markdown("**3. Feature columns**")
    if identity_cols:
        with st.expander(f"⚠️ {len(identity_cols)} identity column(s) detected", expanded=True):
            st.caption("Unique per row — including them causes leakage.")
            for c, r in identity_cols.items():
                st.markdown(f"- `{c}` — {r}")
    if high_card_cols:
        with st.expander(f"⚠️ {len(high_card_cols)} high-cardinality column(s)", expanded=False):
            for c, r in high_card_cols.items():
                st.markdown(f"- `{c}` — {r}")
    if constant_cols:
        st.info(f"💡 Constant columns (zero info): `{', '.join(constant_cols)}`")

    allow_identity = st.checkbox(
        "⚠️Allow identity columns as features (High Leakage risk)",
        value=False, key="allow_identity",
    )
    allow_high_card = st.checkbox(
        "⚠️Allow high-cardinality columns as features(e.g. Ticket/Cabin)",
        value=False, key="allow_high_card",
    )

    options = [c for c in all_cols if c != target]
    if not allow_identity:
        options = [c for c in options if c not in identity_cols]
    if not allow_high_card:
        options = [c for c in options if c not in high_card_cols]

    #Default: Exlude identity, high cardinality, and constant columns
    exclude_from_defalult = (
        set(identity_cols.keys())
        | set(high_card_cols.keys())
        | set(constant_cols)
    )

    default_features = [c for c in options if c not in exclude_from_defalult]
    features = st.multiselect(
        "Which columns are inputs",
        options=options,
        default=default_features,
        key="feature_cols"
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
        encode_categorical = st.checkbox("One-hot encode categoricals", value=True, key="pp_encode")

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
    st.markdown("**Config summary**")
    st.json(config, expanded=False)

    if st.button("✅ Lock in variables", type="primary", key="lock_vars"):
        st.session_state.var_config = config
        st.success("Variables locked.")

    if st.session_state.get("var_config"):
        vc = st.session_state.var_config
        st.info(
            f"🔒 Locked: **{vc['task']}** · target=`{vc['target']}` · {len(vc['features'])} features"
        )