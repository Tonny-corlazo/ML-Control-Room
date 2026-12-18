"""Module 2.5 — Schema-agnostic Feature Engineering.

Uses profiler to suggest transformations by data shape, never by column name.
"""
import pandas as pd
import numpy as np
import streamlit as st
from modules.profiler import profile_columns


def _extract_prefix(series: pd.Series) -> pd.Series:
    import re
    return (
        series.astype(str)
        .str.extract(r"^([A-Za-z]+[A-Za-z./]*)")[0]
        .str[:8]
        .fillna("Other")
    )


def render():
    st.header("🔧 Module 2.5 — Feature Engineering")
    st.caption(
        "Schema-agnostic transformations. Detected by column *shape*, not column name."
    )

    if not st.session_state.get("var_config"):
        st.warning("⚠️ Lock in your variables first (Module 2).")
        return

    df = st.session_state.df
    target = st.session_state.var_config["target"]
    if target is None:
        st.info("No target — feature engineering skipped for clustering.")
        return

    profiles = profile_columns(df)
    cand = {c: p for c, p in profiles.items() if c != target}

    prefix_cols = [c for c, p in cand.items() if p["likely_has_prefix"]]
    date_cols   = [c for c, p in cand.items() if p["is_date_like"]]
    text_cols   = [c for c, p in cand.items()
                   if p["dtype"] in ("categorical", "text")
                   and p["is_high_cardinality"]
                   and not p["is_identity"]
                   and c not in prefix_cols]
    numeric_cols = [c for c, p in cand.items()
                    if p["dtype"] == "numeric" and not p["is_constant"]]

    applied = {}

    # ── Prefix extraction ──
    if prefix_cols:
        st.markdown("**Prefix extraction**")
        for col in prefix_cols:
            st.caption(f"`{col}` → detected prefixes: {', '.join(profiles[col]['prefix_preview'][:5])}")
        sel = st.multiselect("Extract prefix as a new feature:", prefix_cols, key="fe_prefix")
        for col in sel:
            applied[f"{col}_prefix"] = (lambda d, c=col: _extract_prefix(d[c]))

    # ── Date extraction ──
    if date_cols:
        st.markdown("**Date components**")
        sel = st.multiselect("Break these date columns into parts:", date_cols, key="fe_date")
        for col in sel:
            applied[f"{col}_year"]  = lambda d, c=col: pd.to_datetime(d[c], errors="coerce").dt.year
            applied[f"{col}_month"] = lambda d, c=col: pd.to_datetime(d[c], errors="coerce").dt.month
            applied[f"{col}_dow"]   = lambda d, c=col: pd.to_datetime(d[c], errors="coerce").dt.dayofweek

    # ── Text length ──
    if text_cols:
        st.markdown("**Text length**")
        sel = st.multiselect("Length of these text columns:", text_cols, key="fe_text")
        for col in sel:
            applied[f"{col}_length"] = lambda d, c=col: d[c].astype(str).str.len()

    # ── Numeric arithmetic ──
    if len(numeric_cols) >= 2:
        st.markdown("**Numeric arithmetic**")
        c1, c2, c3 = st.columns(3)
        with c1:
            a = st.selectbox("Column A", numeric_cols, key="fe_num_a")
        with c2:
            b = st.selectbox("Column B", [c for c in numeric_cols if c != a], key="fe_num_b")
        with c3:
            op = st.selectbox(
                "Operation",
                ["sum", "difference", "ratio", "product"],
                key="fe_num_op",
            )

        if st.checkbox("Apply numeric operation", key="fe_num_apply"):
            if op == "sum":
                applied[f"{a}_plus_{b}"] = lambda d, a=a, b=b: d[a] + d[b]
            elif op == "difference":
                applied[f"{a}_minus_{b}"] = lambda d, a=a, b=b: d[a] - d[b]
            elif op == "ratio":
                applied[f"{a}_div_{b}"] = lambda d, a=a, b=b: d[a] / d[b].replace(0, np.nan)
            else:
                applied[f"{a}_times_{b}"] = lambda d, a=a, b=b: d[a] * d[b]

    # ── Custom expression ──
    with st.expander("🛠️ Custom expression (power user)"):
        st.caption("Use `df['col']` syntax. Example: `df['SibSp'] + df['Parch'] + 1`")
        col_name = st.text_input("New feature name", key="fe_custom_name")
        expr = st.text_area(
            "Expression",
            value="df.iloc[:, 0] * 1",
            height=70,
            key="fe_custom_expr",
        )
        if st.button("Test expression", key="fe_test_expr"):
            try:
                r = eval(expr, {"df": df, "pd": pd, "np": np})
                st.success(f"Works. Preview: {list(r)[:5]}")
            except Exception as e:
                st.error(f"Error: {e}")
        if col_name and expr and st.checkbox("Apply custom expression", key="fe_custom_apply"):
            applied[col_name] = lambda d, e=expr: eval(e, {"df": d, "pd": pd, "np": np})

    st.divider()

    if st.button("🔧 Apply feature engineering", type="primary", key="fe_apply"):
        if not applied:
            st.warning("No transformations selected.")
            return

        new_df = df.copy()
        added, failed = [], []
        for name, fn in applied.items():
            try:
                new_df[name] = fn(new_df)
                added.append(name)
            except Exception as e:
                failed.append((name, str(e)))

        for name, err in failed:
            st.warning(f"Failed `{name}`: {err}")

        if not added:
            return

        from modules.state import set_dataframe
        set_dataframe(
            new_df,
            source=st.session_state.df_source,
            meta={**st.session_state.df_meta, "engineered": added},
        )
        st.session_state.fe_config = {"engineered": added}
        st.success(f"Added: `{', '.join(added)}`. Re-lock variables in Module 2.")
        st.rerun()