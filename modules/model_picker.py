"""Module 3 — Model Picker.

Pick a model and its hyperparameters. Options filtered by task type.
"""
import streamlit as st
from sklearn.linear_model import LinearRegression, Ridge, LogisticRegression
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestRegressor, RandomForestClassifier,
    GradientBoostingRegressor, GradientBoostingClassifier,
)
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.svm import SVC, SVR
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering

from modules.variable_control import TASK_REGRESSION, TASK_CLASSIFICATION, TASK_CLUSTERING


# ─── Registry: name → (class, default_params, param_ui) ───
REGISTRY = {
    TASK_REGRESSION: {
        "Linear Regression": (LinearRegression, {}),
        "Ridge": (Ridge, {"alpha": 1.0}),
        "Decision Tree Regressor": (DecisionTreeRegressor, {"max_depth": 5, "random_state": 42}),
        "Random Forest Regressor": (RandomForestRegressor, {"n_estimators": 100, "max_depth": None, "random_state": 42}),
        "Gradient Boosting Regressor": (GradientBoostingRegressor, {"n_estimators": 100, "learning_rate": 0.1, "random_state": 42}),
        "K-Neighbors Regressor": (KNeighborsRegressor, {"n_neighbors": 5}),
        "Support Vector Regressor": (SVR, {"C": 1.0, "kernel": "rbf"}),
    },
    TASK_CLASSIFICATION: {
        "Logistic Regression": (LogisticRegression, {"max_iter": 1000, "C": 1.0}),
        "Decision Tree Classifier": (DecisionTreeClassifier, {"max_depth": 5, "random_state": 42}),
        "Random Forest Classifier": (RandomForestClassifier, {"n_estimators": 100, "max_depth": None, "random_state": 42}),
        "Gradient Boosting Classifier": (GradientBoostingClassifier, {"n_estimators": 100, "learning_rate": 0.1, "random_state": 42}),
        "K-Neighbors Classifier": (KNeighborsClassifier, {"n_neighbors": 5}),
        "Support Vector Classifier": (SVC, {"C": 1.0, "kernel": "rbf"}),
    },
    TASK_CLUSTERING: {
        "K-Means": (KMeans, {"n_clusters": 3, "random_state": 42, "n_init": 10}),
        "DBSCAN": (DBSCAN, {"eps": 0.5, "min_samples": 5}),
        "Agglomerative": (AgglomerativeClustering, {"n_clusters": 3}),
    },
}


def _render_hyperparams(model_name: str, default_params: dict) -> dict:
    """Render widgets for each default param. Return the user's values."""
    params = {}
    if not default_params:
        st.caption("No hyperparameters — this model runs with defaults.")
        return params

    cols = st.columns(min(len(default_params), 3))
    for i, (key, val) in enumerate(default_params.items()):
        col = cols[i % len(cols)]
        with col:
            # Ints
            if isinstance(val, int) and not isinstance(val, bool):
                if key == "random_state":
                    params[key] = int(st.number_input(key, value=val, step=1, key=f"hp_{model_name}_{key}"))
                elif key == "n_estimators":
                    params[key] = int(st.slider(key, 10, 500, val, step=10, key=f"hp_{model_name}_{key}"))
                elif key == "max_depth" and model_name.startswith(("Random", "Decision")):
                    # Allow None
                    use_none = st.checkbox(f"{key} = None (unlimited)", value=(val is None), key=f"hpnone_{model_name}_{key}")
                    if use_none:
                        params[key] = None
                    else:
                        params[key] = int(st.slider(key, 1, 50, 5, key=f"hp_{model_name}_{key}"))
                else:
                    params[key] = int(st.number_input(key, value=val, step=1, key=f"hp_{model_name}_{key}"))
            # Floats
            elif isinstance(val, float):
                lo = 0.0 if val >= 0 else -1.0
                hi = max(val * 10, 1.0) if val > 0 else 1.0
                params[key] = float(st.slider(key, lo, hi, val, key=f"hp_{model_name}_{key}"))
            # Strings
            elif isinstance(val, str):
                params[key] = st.text_input(key, value=val, key=f"hp_{model_name}_{key}")
            else:
                params[key] = val
    return params


def render():
    st.header("🤖 Module 3 — Model Picker")
    st.caption("Choose the algorithm and dial in its hyperparameters.")

    if not st.session_state.get("var_config"):
        st.warning("⚠️ Lock in your variables first (Module 2).")
        return

    task = st.session_state.var_config["task"]
    registry = REGISTRY[task]

    model_name = st.selectbox("Pick a model", list(registry.keys()), key="model_name")
    model_class, defaults = registry[model_name]

    st.markdown("**Hyperparameters**")
    params = _render_hyperparams(model_name, defaults)

    st.divider()

    # ── Training settings that belong with the model ──
    st.markdown("**Training settings**")
    c1, c2, c3 = st.columns(3)
    with c1:
        test_size = st.slider("Test split", 0.1, 0.5, 0.2, step=0.05, key="test_size")
    with c2:
        seed = st.number_input("Random seed", value=42, step=1, key="train_seed")
    with c3:
        cv_folds = st.slider("CV folds (0 = skip)", 0, 10, 5, key="cv_folds",
                             help="Cross-validation folds. 0 disables CV.")

    config = {
        "model_name": model_name,
        "model_class": model_class,
        "params": params,
        "test_size": test_size,
        "seed": int(seed),
        "cv_folds": cv_folds,
    }

    if st.button("✅ Lock in model", type="primary", key="lock_model"):
        st.session_state.model_config = config
        st.success(f"Locked: **{model_name}** with {params or 'default'} params")

    if st.session_state.get("model_config"):
        mc = st.session_state.model_config
        st.info(f"🔒 Locked model: **{mc['model_name']}** · test={mc['test_size']} · seed={mc['seed']}")