"""Module 4 — Training runner.

Takes var_config + model_config, builds a pipeline, trains, returns metrics.
"""
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score, confusion_matrix,
    mean_squared_error, mean_absolute_error, r2_score,
    silhouette_score,
)

from modules.variable_control import TASK_REGRESSION, TASK_CLASSIFICATION, TASK_CLUSTERING


def _build_pipeline(var_config: dict, model_class, params: dict):
    """Build a sklearn Pipeline: preprocessing + model."""
    df = st.session_state.df
    features = var_config["features"]
    pp = var_config["preprocessing"]

    numeric_cols = [c for c in features if pd.api.types.is_numeric_dtype(df[c])]
    categorical_cols = [c for c in features if c not in numeric_cols]

    transformers = []
    if numeric_cols and pp.get("scale_numeric"):
        transformers.append(("num", StandardScaler(), numeric_cols))
    elif numeric_cols:
        transformers.append(("num", "passthrough", numeric_cols))

    if categorical_cols:
        if pp.get("encode_categorical"):
            transformers.append(("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols))
        else:
            transformers.append(("cat", "passthrough", categorical_cols))

    preprocessor = ColumnTransformer(transformers) if transformers else "passthrough"

    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", model_class(**params)),
    ])


def _prepare_xy(var_config: dict):
    """Split df into X, y with preprocessing for NA + target encoding + binning."""
    df = st.session_state.df
    target = var_config["target"]
    features = var_config["features"]
    pp = var_config["preprocessing"]
    bin_config = var_config.get("bin_config")

    work = df[features + ([target] if target else [])].copy()

    if pp.get("drop_na"):
        work = work.dropna()

    if target:
        y = work[target].copy()

        # ── NEW: bin continuous target for classification ──
        if var_config["task"] == TASK_CLASSIFICATION and bin_config:
            if bin_config["mode"] == "quantile":
                y = pd.qcut(y, q=bin_config["n_bins"], labels=False, duplicates="drop")
            elif bin_config["mode"] == "fixed":
                y = pd.cut(y, bins=bin_config["n_bins"], labels=False)
            y = y.astype(int)
            y = pd.Series(y, index=work.index)

        # Classification: encode target if still non-numeric
        if var_config["task"] == TASK_CLASSIFICATION and not pd.api.types.is_numeric_dtype(y):
            y = LabelEncoder().fit_transform(y.astype(str))
            y = pd.Series(y, index=work.index)

        X = work[features]
        return X, y, work
    else:
        X = work[features]
        return X, None, work


def run_experiment() -> dict:
    """Run one experiment and return the results dict."""
    var_config = st.session_state.var_config
    model_config = st.session_state.model_config
    task = var_config["task"]

    X, y, work = _prepare_xy(var_config)

    if len(work) < 10:
        return {"error": f"Too few rows after cleaning: {len(work)}"}

    pipeline = _build_pipeline(var_config, model_config["model_class"], model_config["params"])

    result = {
        "task": task,
        "model_name": model_config["model_name"],
        "params": model_config["params"],
        "n_rows": len(work),
        "n_features": len(var_config["features"]),
        "target": var_config["target"],
        "bin_config": var_config.get("bin_config"),
    }

    # ── Clustering branch ──
    if task == TASK_CLUSTERING:
        labels = pipeline.fit_predict(X)
        result["n_clusters"] = int(len(set(labels)) - (1 if -1 in labels else 0))
        try:
            result["silhouette"] = float(silhouette_score(X, labels))
        except Exception:
            result["silhouette"] = None
        result["labels"] = labels
        return result

    # ── Supervised branch ──
    seed = model_config["seed"]
    test_size = model_config["test_size"]

    # Only stratify if every class has ≥ 2 members
    stratify = None
    if task == TASK_CLASSIFICATION and len(set(y)) > 1:
        counts = pd.Series(y).value_counts()
        if counts.min() >= 2 and len(counts) <= 50:
            stratify = y
        elif counts.min() < 2:
            return {
                "error": (
                    f"Cannot classify: {len(counts[counts < 2])} classes have only 1 sample. "
                    f"This usually means you're classifying a continuous column. "
                    f"Go back to Module 2 and either bin the target or switch to regression."
                )
            }

    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=seed, stratify=stratify
        )
    except ValueError as e:
        return {"error": f"Train/test split failed: {e}"}

    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    if task == TASK_CLASSIFICATION:
        result["accuracy"] = float(accuracy_score(y_test, y_pred))
        result["precision_macro"] = float(precision_score(y_test, y_pred, average="macro", zero_division=0))
        result["recall_macro"] = float(recall_score(y_test, y_pred, average="macro", zero_division=0))
        result["f1_macro"] = float(f1_score(y_test, y_pred, average="macro", zero_division=0))
        result["confusion_matrix"] = confusion_matrix(y_test, y_pred).tolist()
        result["_y_test"] = y_test
        result["_y_pred"] = y_pred
    else:
        result["mse"] = float(mean_squared_error(y_test, y_pred))
        result["rmse"] = float(np.sqrt(result["mse"]))
        result["mae"] = float(mean_absolute_error(y_test, y_pred))
        result["r2"] = float(r2_score(y_test, y_pred))
        result["_y_test"] = y_test
        result["_y_pred"] = y_pred

    # CV
    if model_config["cv_folds"] > 1:
        scoring = "accuracy" if task == TASK_CLASSIFICATION else "r2"
        if task == TASK_CLASSIFICATION:
            counts = pd.Series(y).value_counts()
            if counts.min() < 2:
                result["cv_error"] = "Skipped: some classes have only 1 sample."
            else:
                try:
                    scores = cross_val_score(pipeline, X, y, cv=model_config["cv_folds"], scoring=scoring)
                    result[f"cv_{scoring}_mean"] = float(scores.mean())
                    result[f"cv_{scoring}_std"] = float(scores.std())
                except Exception as e:
                    result["cv_error"] = str(e)
        else:
            try:
                scores = cross_val_score(pipeline, X, y, cv=model_config["cv_folds"], scoring=scoring)
                result[f"cv_{scoring}_mean"] = float(scores.mean())
                result[f"cv_{scoring}_std"] = float(scores.std())
            except Exception as e:
                result["cv_error"] = str(e)

    result["_pipeline"] = pipeline
    return result


# ─── UI wrapper ───
def render():
    st.header("▶️ Module 4 — Experiment Runner")
    st.caption("Hit Run. This trains the model and returns metrics.")

    if not st.session_state.get("var_config"):
        st.warning("⚠️ Lock variables first (Module 2).")
        return
    if not st.session_state.get("model_config"):
        st.warning("⚠️ Lock a model first (Module 3).")
        return

    vc = st.session_state.var_config
    mc = st.session_state.model_config

    st.markdown(
        f"**Ready to run:** `{mc['model_name']}` "
        f"predicting `{vc['target'] or '(none)'}` "
        f"from {len(vc['features'])} features."
    )

    if vc.get("bin_config"):
        st.caption(
            f"Binning applied: {vc['bin_config']['mode']} → "
            f"{vc['bin_config']['n_bins']} classes"
        )

    if st.button("🚀 Run experiment", type="primary", key="run_exp"):
        with st.spinner("Training..."):
            result = run_experiment()

        if "error" in result:
            st.error(result["error"])
            return

        st.session_state.last_result = result
        st.session_state.experiment_count = st.session_state.get("experiment_count", 0) + 1
        st.success(f"Run complete. Experiment #{st.session_state.experiment_count}.")

    # Show last result
    if st.session_state.get("last_result"):
        r = st.session_state.last_result
        st.divider()
        st.subheader(f"📊 Results — {r['model_name']}")

        if r["task"] == TASK_CLASSIFICATION:
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Accuracy", f"{r['accuracy']:.3f}")
            c2.metric("Precision (macro)", f"{r['precision_macro']:.3f}")
            c3.metric("Recall (macro)", f"{r['recall_macro']:.3f}")
            c4.metric("F1 (macro)", f"{r['f1_macro']:.3f}")
            if "cv_accuracy_mean" in r:
                st.caption(
                    f"CV accuracy: {r['cv_accuracy_mean']:.3f} ± {r['cv_accuracy_std']:.3f}"
                )
            elif "cv_error" in r:
                st.caption(f"CV: {r['cv_error']}")

        elif r["task"] == TASK_REGRESSION:
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("R²", f"{r['r2']:.3f}")
            c2.metric("RMSE", f"{r['rmse']:.3f}")
            c3.metric("MAE", f"{r['mae']:.3f}")
            c4.metric("MSE", f"{r['mse']:.3f}")
            if "cv_r2_mean" in r:
                st.caption(f"CV R²: {r['cv_r2_mean']:.3f} ± {r['cv_r2_std']:.3f}")
            elif "cv_error" in r:
                st.caption(f"CV: {r['cv_error']}")

        else:  # clustering
            c1, c2 = st.columns(2)
            c1.metric("Clusters found", r["n_clusters"])
            c2.metric("Silhouette", f"{r['silhouette']:.3f}" if r["silhouette"] is not None else "n/a")

        with st.expander("Raw result dict", expanded=False):
            st.json({k: v for k, v in r.items() if not k.startswith("_")})

                # ── Feature importance (if available) ──
        pipeline = r.get("_pipeline")
        if pipeline is not None:
            with st.expander("🔍 What features actually matter?", expanded=False):
                model = pipeline.named_steps["model"]
                preprocessor = pipeline.named_steps["preprocessor"]

                # Get feature names after preprocessing
                try:
                    feature_names = preprocessor.get_feature_names_out()
                except Exception:
                    feature_names = None

                importances = None
                if hasattr(model, "feature_importances_"):
                    importances = model.feature_importances_
                elif hasattr(model, "coef_"):
                    coef = model.coef_
                    importances = np.abs(coef) if coef.ndim == 1 else np.abs(coef).mean(axis=0)

                if importances is not None and feature_names is not None and len(importances) == len(feature_names):
                    import pandas as pd
                    imp_df = (
                        pd.DataFrame({"feature": feature_names, "importance": importances})
                        .sort_values("importance", ascending=False)
                        .head(15)
                    )
                    st.dataframe(imp_df, use_container_width=True, hide_index=True)
                    st.bar_chart(imp_df.set_index("feature")["importance"])
                elif importances is not None:
                    st.caption(f"Model has {len(importances)} feature importances but names couldn't be matched.")
                else:
                    st.caption("This model doesn't expose feature importances (e.g., Linear models use coef_).")