"""Module 2.5 — Feature Engineering.

Create derived features that capture patterns the raw columns miss.
"""
import pandas as pd
import numpy as np
import streamlit as st


def _safe_rolling_student_avg(df: pd.DataFrame, target: str) -> pd.Series:
    """For each row, average of that student's previous exams (excluding current)."""
    df = df.copy()
    exam_order = {"Opener": 1, "End Term": 2}
    df["_exam_order"] = (df["term"] - 1) * 2 + df["exam_type"].map(exam_order)
    df = df.sort_values(["student_id", "_exam_order"])

    df["_prev_marks"] = df.groupby("student_id")[target].shift(1)
    df["student_avg_so_far"] = (
        df.groupby("student_id")["_prev_marks"]
        .expanding()
        .mean()
        .reset_index(level=0, drop=True)
    )
    df["student_avg_so_far"] = df["student_avg_so_far"].fillna(df[target].mean())

    df = df.drop(columns=["_exam_order", "_prev_marks"])
    df = df.sort_index()
    return df["student_avg_so_far"]


def _subject_avg(df: pd.DataFrame, target: str) -> pd.Series:
    """Average mark for each subject (across all students)."""
    return df.groupby("subject")[target].transform("mean")


def _student_subject_avg(df: pd.DataFrame, target: str) -> pd.Series:
    """Average of this student's history *in this subject* (excluding current)."""
    df = df.copy()
    exam_order = {"Opener": 1, "End Term": 2}
    df["_exam_order"] = (df["term"] - 1) * 2 + df["exam_type"].map(exam_order)
    df = df.sort_values(["student_id", "subject", "_exam_order"])

    df["_prev_marks"] = df.groupby(["student_id", "subject"])[target].shift(1)
    df["student_subject_avg"] = (
        df.groupby(["student_id", "subject"])["_prev_marks"]
        .expanding()
        .mean()
        .reset_index(level=[0, 1], drop=True)
    )
    df["student_subject_avg"] = df["student_subject_avg"].fillna(df[target].mean())
    df = df.drop(columns=["_exam_order", "_prev_marks"]).sort_index()
    return df["student_subject_avg"]


def render():
    st.header("🔧 Module 2.5 — Feature Engineering")
    st.caption(
        "Create derived features to capture patterns the raw columns miss. "
        "All derived features are causal: they use only past information."
    )

    if not st.session_state.get("var_config"):
        st.warning("⚠️ Lock in your variables first (Module 2).")
        return

    df = st.session_state.df
    target = st.session_state.var_config["target"]

    if target is None:
        st.info("No target — feature engineering skipped for clustering.")
        return

    # Check if already engineered
    existing = [
        c for c in ["student_avg_so_far", "subject_avg", "student_subject_avg"]
        if c in df.columns
    ]
    if existing:
        st.success(f"✅ Already engineered: {', '.join(existing)}")
        st.caption("Re-upload the dataset if you want to re-run feature engineering.")
        return

    st.markdown("**Available derived features:**")

    c1, c2, c3 = st.columns(3)

    with c1:
        add_student_avg = st.checkbox(
            "📈 Student's average so far",
            help="For each row, the average of that student's previous exams."
        )

    with c2:
        add_subject_avg = st.checkbox(
            "📊 Subject average",
            help="Average mark for this subject across all students."
        )

    with c3:
        add_student_subject_avg = st.checkbox(
            "🎯 Student × Subject average",
            help="Average of this student's previous exams in this subject."
        )

    if st.button("🔧 Apply feature engineering", type="primary"):
        with st.spinner("Engineering features..."):
            new_df = df.copy()
            added = []

            if add_student_avg:
                new_df["student_avg_so_far"] = _safe_rolling_student_avg(new_df, target)
                added.append("student_avg_so_far")

            if add_subject_avg:
                new_df["subject_avg"] = _subject_avg(new_df, target)
                added.append("subject_avg")

            if add_student_subject_avg:
                new_df["student_subject_avg"] = _student_subject_avg(new_df, target)
                added.append("student_subject_avg")

            if not added:
                st.warning("No features selected.")
                return

            from modules.state import set_dataframe
            set_dataframe(
                new_df,
                source=st.session_state.df_source,
                meta={**st.session_state.df_meta, "engineered": added}
            )
            st.session_state.fe_config = {"engineered": added}
            st.success(f"Added features: {', '.join(added)}. Re-lock variables in Module 2.")
            st.rerun()