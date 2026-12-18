# =============================================================================
# app.py
# Project root: hotel-booking-demand/app.py
# Run from project root:
#     streamlit run app.py
# =============================================================================

import json
import os
import sys

import joblib
import numpy as np
import pandas as pd
import streamlit as st

# -----------------------------------------------------------------------------
# Make sure project root is on sys.path so `from src.PreProcessing import ...`
# works even if Streamlit is launched from another working directory.
# -----------------------------------------------------------------------------
PROJECT_ROOT = os.path.abspath(os.path.dirname(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.PreProcessing import make_preprocessor  # noqa: F401 (kept available for reference)

# =============================================================================
# 1. MANUAL PATHS — EVERY FILE EXPLICITLY LISTED
# =============================================================================

# ---------- Dataset ----------
DATA_PATH = "data/H2.csv"

# ---------- Classification artifacts (loaded for inference) ----------
ART_CLF_UNTUNED_PIPELINE = "artifacts/classification/xgb_untuned_pipeline.joblib"
ART_CLF_TUNED_PIPELINE   = "artifacts/classification/xgb_tuned_pipeline.joblib"
ART_CLF_TUNING_META_ART  = "artifacts/classification/xgb_tuning_meta.json"

# ---------- Classification outputs (metrics / tables / tuning) ----------
OUT_CLF_UNTUNED_METRICS  = "outputs/classification/xgb_untuned_metrics.json"
OUT_CLF_TUNED_METRICS    = "outputs/classification/xgb_tuned_metrics.json"
OUT_CLF_TUNING_META      = "outputs/classification/xgb_tuning_meta.json"
OUT_CLF_COMPARISON_CSV   = "outputs/classification/xgb_comparison.csv"

# ---------- Classification figures ----------
FIG_CLF_UNTUNED_CM       = "outputs/classification/figures/xgb_untuned_confusion_matrix.png"
FIG_CLF_UNTUNED_ROC      = "outputs/classification/figures/xgb_untuned_roc_curve.png"
FIG_CLF_TUNED_CM         = "outputs/classification/figures/xgb_tuned_confusion_matrix.png"
FIG_CLF_TUNED_ROC        = "outputs/classification/figures/xgb_tuned_roc_curve.png"

# ---------- PCA / LDA outputs & figures ----------
OUT_PCA_LDA_COMPARISON   = "outputs/classification/pca_lda_comparison.csv"
OUT_PCA_EXPLAINED_JSON   = "outputs/classification/pca_explained_variance.json"
FIG_PCA_EXPLAINED        = "outputs/classification/figures/pca_explained_variance.png"

# ---------- PCA / LDA artifacts (optional) ----------
ART_PCA_LDA_LOGR_ORIG    = "artifacts/classification/pca_lda/logreg_original_pipeline.joblib"
ART_PCA_LDA_LOGR_PCA     = "artifacts/classification/pca_lda/logreg_pca95_pipeline.joblib"
ART_PCA_LDA_LOGR_LDA     = "artifacts/classification/pca_lda/logreg_lda1_pipeline.joblib"
ART_PCA_LDA_XGB_ORIG     = "artifacts/classification/pca_lda/xgb_original_pipeline.joblib"
ART_PCA_LDA_XGB_PCA      = "artifacts/classification/pca_lda/xgb_pca95_pipeline.joblib"

# ---------- Regression artifacts ----------
ART_REG_LINEAR           = "artifacts/regression/linear_regression_pipeline.joblib"
ART_REG_TREE             = "artifacts/regression/decision_tree_pipeline.joblib"
ART_REG_RF               = "artifacts/regression/random_forest_pipeline.joblib"
ART_REG_XGB              = "artifacts/regression/xgb_regressor_pipeline.joblib"
ART_REG_BEST             = "artifacts/regression/best_regression_pipeline.joblib"

# ---------- Regression outputs & figures ----------
OUT_REG_METRICS_JSON     = "outputs/regression/regression_metrics.json"
OUT_REG_COMPARISON_CSV   = "outputs/regression/regression_comparison.csv"
OUT_REG_TUNING_META      = "outputs/regression/regression_tuning_meta.json"
FIG_REG_PRED_VS_ACTUAL   = "outputs/regression/figures/regression_pred_vs_actual.png"
FIG_REG_RESIDUALS        = "outputs/regression/figures/regression_residuals.png"

# ---------- Clustering artifacts ----------
ART_CLU_KMEANS           = "artifacts/clustering/kmeans_pipeline.joblib"
ART_CLU_AGGLOM           = "artifacts/clustering/agglomerative_pipeline.joblib"
ART_CLU_GMM              = "artifacts/clustering/gmm_pipeline.joblib"
ART_CLU_DBSCAN           = "artifacts/clustering/dbscan_pipeline.joblib"
ART_CLU_BEST             = "artifacts/clustering/best_clustering_pipeline.joblib"

# ---------- Clustering outputs & figures ----------
OUT_CLU_METRICS_JSON     = "outputs/clustering/clustering_metrics.json"
OUT_CLU_COMPARISON_CSV   = "outputs/clustering/clustering_comparison.csv"
OUT_CLU_PROFILES_CSV     = "outputs/clustering/cluster_profiles.csv"
OUT_CLU_DENDROGRAM_CSV   = "outputs/clustering/dendrogram_summary.csv"
FIG_CLU_PCA_2D           = "outputs/clustering/figures/pca_clusters.png"
FIG_CLU_DENDROGRAM       = "outputs/clustering/figures/dendrogram.png"
FIG_CLU_SILHOUETTE       = "outputs/clustering/figures/silhouette_scores.png"

# =============================================================================
# 2. FEATURE DEFINITIONS (same as training scripts)
# =============================================================================

TARGET_CLF = "IsCanceled"
TARGET_REG = "ADR"

DROP_COLS = [
    "IsCanceled", "ReservationStatus", "ReservationStatusDate",
    "AssignedRoomType", "BookingChanges", "DaysInWaitingList", "CustomerType",
]

NUMERICAL = [
    "LeadTime", "ArrivalDateYear", "ArrivalDateWeekNumber",
    "ArrivalDateDayOfMonth", "StaysInWeekendNights", "StaysInWeekNights",
    "Adults", "Children", "Babies", "PreviousCancellations",
    "PreviousBookingsNotCanceled", "ADR", "RequiredCarParkingSpaces",
    "TotalOfSpecialRequests",
]

CATEGORICAL = [
    "ArrivalDateMonth", "Meal", "Country", "MarketSegment",
    "DistributionChannel", "IsRepeatedGuest", "ReservedRoomType",
    "DepositType", "Agent", "Company",
]

# =============================================================================
# 3. PAGE CONFIG & CACHED LOADERS
# =============================================================================

st.set_page_config(
    page_title="City Hotel Booking Demand — ML System",
    page_icon="🏨",
    layout="wide",
)


def file_exists(path: str) -> bool:
    return os.path.isfile(path)


def read_json(path: str):
    if not file_exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def read_csv_safe(path: str):
    if not file_exists(path):
        return None
    return pd.read_csv(path)


@st.cache_data
def load_dataset():
    if not file_exists(DATA_PATH):
        return None
    return pd.read_csv(DATA_PATH)


@st.cache_resource
def load_pipeline(path: str):
    if not file_exists(path):
        return None
    return joblib.load(path)


# =============================================================================
# 4. FORM / INPUT HELPERS
# =============================================================================

def get_dataset_column_info(df: pd.DataFrame, col: str):
    """Return default value and input kind ('int', 'float', 'cat')."""
    if df is None or col not in df.columns:
        return 0.0, "float", []
    series = df[col]
    if pd.api.types.is_integer_dtype(series):
        med = float(series.median()) if series.notna().any() else 0.0
        return float(int(round(med))), "int", []
    if pd.api.types.is_float_dtype(series):
        med = float(series.median()) if series.notna().any() else 0.0
        return med, "float", []
    vals = series.dropna().unique().tolist()
    try:
        vals = sorted(vals)
    except TypeError:
        vals = sorted([str(v) for v in vals])
    default = vals[0] if vals else ""
    return default, "cat", vals


def build_booking_form(df: pd.DataFrame, prefix: str, exclude_cols=None):
    """
    Build a form for all NUMERICAL + CATEGORICAL columns.
    Returns a dict of one booking row.
    """
    exclude_cols = set(exclude_cols or [])
    row = {}

    num_cols = [c for c in NUMERICAL if c not in exclude_cols]
    cat_cols = [c for c in CATEGORICAL if c not in exclude_cols]

    st.markdown("**Numerical fields**")
    cols = st.columns(2)
    for i, col in enumerate(num_cols):
        default, kind, _ = get_dataset_column_info(df, col)
        with cols[i % 2]:
            if kind == "int":
                row[col] = st.number_input(
                    col,
                    value=int(default),
                    step=1,
                    key=f"{prefix}_num_{col}",
                )
            else:
                row[col] = st.number_input(
                    col,
                    value=float(default),
                    step=1.0,
                    format="%.2f",
                    key=f"{prefix}_num_{col}",
                )

    st.markdown("**Categorical fields**")
    cols2 = st.columns(2)
    for i, col in enumerate(cat_cols):
        default, kind, vals = get_dataset_column_info(df, col)
        with cols2[i % 2]:
            if vals:
                options = ["(missing)"] + vals
                idx = 0
                try:
                    if default in vals:
                        idx = options.index(default)
                except Exception:
                    idx = 0
                sel = st.selectbox(
                    col,
                    options=options,
                    index=idx,
                    format_func=lambda v: "(missing)" if v == "(missing)" else str(v),
                    key=f"{prefix}_cat_{col}",
                )
                row[col] = np.nan if sel == "(missing)" else sel
            else:
                txt = st.text_input(col, value="", key=f"{prefix}_cat_{col}")
                row[col] = np.nan if txt.strip() == "" else txt

    return row


def render_image_if_exists(path: str, caption: str):
    if file_exists(path):
        st.image(path, caption=caption, use_column_width=True)


def render_metrics_json(path: str, label: str):
    data = read_json(path)
    if not data:
        return None
    st.markdown(f"**{label}**")
    flat = {}
    for k, v in data.items():
        if k == "confusion_matrix":
            continue
        if isinstance(v, (int, float)):
            flat[k] = round(float(v), 4)
    if flat:
        st.dataframe(pd.DataFrame([flat]), use_container_width=True)
    if "confusion_matrix" in data:
        cm = data["confusion_matrix"]
        st.write("Confusion matrix:")
        st.dataframe(
            pd.DataFrame(
                cm,
                index=["actual 0 (not canceled)", "actual 1 (canceled)"],
                columns=["pred 0", "pred 1"],
            ),
            use_container_width=True,
        )
    return data


# =============================================================================
# 5. SIDEBAR
# =============================================================================

st.sidebar.title("🏨 City Hotel Booking ML")
st.sidebar.caption("CSE382 — End-to-End Machine Learning Project")

page = st.sidebar.radio(
    "Navigation",
    [
        "Overview & EDA",
        "Classification (IsCanceled)",
        "Regression (ADR)",
        "Clustering",
        "PCA & LDA",
        "Model Comparison & Tuning",
    ],
)

st.sidebar.divider()
st.sidebar.subheader("Artifact status")

st.sidebar.write(
    "Classification tuned:",
    "✅" if file_exists(ART_CLF_TUNED_PIPELINE) else "❌ missing",
)
st.sidebar.write(
    "Regression models:",
    "✅" if any(file_exists(p) for p in [ART_REG_BEST, ART_REG_RF, ART_REG_XGB, ART_REG_LINEAR, ART_REG_TREE]) else "❌ missing",
)
st.sidebar.write(
    "Clustering model:",
    "✅" if any(file_exists(p) for p in [ART_CLU_BEST, ART_CLU_KMEANS, ART_CLU_AGGLOM, ART_CLU_GMM, ART_CLU_DBSCAN]) else "❌ missing",
)
st.sidebar.write(
    "Dataset H2.csv:",
    "✅" if file_exists(DATA_PATH) else "❌ missing",
)

df = load_dataset()

# =============================================================================
# 6. PAGE: OVERVIEW & EDA
# =============================================================================

if page == "Overview & EDA":
    st.title("Dataset Overview — City Hotel (H2)")

    if df is None:
        st.error(f"Dataset not found at `{DATA_PATH}`. Place `H2.csv` in `data/`.")
        st.stop()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Bookings (rows)", f"{len(df):,}")
    c2.metric("Variables (cols)", f"{df.shape[1]}")
    cancel_rate = df[TARGET_CLF].mean() * 100 if TARGET_CLF in df.columns else float("nan")
    c3.metric("Cancellation rate", f"{cancel_rate:.1f}%")
    c4.metric("Duplicates", f"{int(df.duplicated().sum()):,}")

    st.subheader("Target distribution (IsCanceled)")
    if TARGET_CLF in df.columns:
        vc = df[TARGET_CLF].value_counts().rename_axis("IsCanceled").reset_index(name="count")
        vc["share"] = (vc["count"] / len(df)).round(4)
        st.dataframe(vc, use_container_width=True)

    st.subheader("Missing values")
    miss = df.isna().sum()
    miss = miss[miss > 0].sort_values(ascending=False)
    if len(miss) == 0:
        st.success("No missing values.")
    else:
        miss_df = pd.DataFrame({
            "column": miss.index,
            "missing_count": miss.values,
            "missing_pct": (miss.values / len(df) * 100).round(2),
        })
        st.dataframe(miss_df, use_container_width=True)

    st.subheader("Numeric summary")
    num_summary = df.select_dtypes(include=[np.number]).describe().T
    st.dataframe(num_summary.round(2), use_container_width=True)

    st.subheader("Categorical cardinality")
    cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
    if cat_cols:
        card = pd.DataFrame({
            "column": cat_cols,
            "unique_values": [df[c].nunique(dropna=True) for c in cat_cols],
        }).sort_values("unique_values", ascending=False)
        st.dataframe(card, use_container_width=True)

    st.subheader("First 10 rows")
    st.dataframe(df.head(10), use_container_width=True)

    st.subheader("EDA figures")
    eda_candidates = [
        "outputs/eda/target_distribution.png",
        "outputs/eda/missing_values.png",
        "outputs/eda/adr_distribution.png",
        "outputs/eda/lead_time_distribution.png",
        "outputs/eda/cancel_rate_by_segment.png",
    ]
    found_eda = False
    for p in eda_candidates:
        if file_exists(p):
            render_image_if_exists(p, os.path.basename(p))
            found_eda = True
    if not found_eda:
        st.info("No EDA images found under `outputs/eda/`. (Optional — place EDA plots there to display them here.)")

# =============================================================================
# 7. PAGE: CLASSIFICATION (IsCanceled)
# =============================================================================

elif page == "Classification (IsCanceled)":
    st.title("Classification — IsCanceled (XGBoost)")

    tuned_model = load_pipeline(ART_CLF_TUNED_PIPELINE)
    untuned_model = load_pipeline(ART_CLF_UNTUNED_PIPELINE)

    if tuned_model is None and untuned_model is None:
        st.error(
            "No classification artifacts found.\n\n"
            f"Expected:\n- `{ART_CLF_TUNED_PIPELINE}`\n- `{ART_CLF_UNTUNED_PIPELINE}`\n\n"
            "Run: `python -m src.Classification.XGBoostClassification` from the project root."
        )
        st.stop()

    selected_model = tuned_model if tuned_model is not None else untuned_model
    selected_name = (
        "Tuned XGBoost Pipeline (`xgb_tuned_pipeline.joblib`)"
        if tuned_model is not None
        else "Untuned XGBoost Pipeline (`xgb_untuned_pipeline.joblib`)"
    )

    st.success(f"Loaded selected model: **{selected_name}**")

    # ---------- Evaluation metrics ----------
    st.subheader("Evaluation results on held-out test set")

    col_a, col_b = st.columns(2)
    with col_a:
        render_metrics_json(OUT_CLF_UNTUNED_METRICS, "Untuned XGBoost — test metrics")
    with col_b:
        render_metrics_json(OUT_CLF_TUNED_METRICS, "Tuned XGBoost — test metrics")

    # ---------- Comparison table ----------
    st.subheader("Untuned vs Tuned comparison")
    comp = read_csv_safe(OUT_CLF_COMPARISON_CSV)
    if comp is not None:
        st.dataframe(comp, use_container_width=True)
    else:
        st.info(f"Comparison file not found: `{OUT_CLF_COMPARISON_CSV}`")

    # ---------- Tuning meta ----------
    st.subheader("Hyperparameter optimization results (Optuna)")
    tuning_meta = read_json(OUT_CLF_TUNING_META) or read_json(ART_CLF_TUNING_META_ART)
    if tuning_meta is not None:
        t1, t2 = st.columns(2)
        t1.metric("Best CV ROC-AUC", f"{float(tuning_meta.get('best_cv_roc_auc', 0.0)):.4f}")
        t2.metric("Trials", str(tuning_meta.get("n_trials", "—")))
        st.write("**Best hyperparameters**")
        st.json(tuning_meta.get("best_params", {}))
    else:
        st.info(f"Tuning metadata not found at `{OUT_CLF_TUNING_META}` or `{ART_CLF_TUNING_META_ART}`")

    # ---------- Figures ----------
    st.subheader("Evaluation plots")
    fig_cols = st.columns(2)
    with fig_cols[0]:
        render_image_if_exists(FIG_CLF_UNTUNED_CM, "Untuned Confusion Matrix")
        render_image_if_exists(FIG_CLF_TUNED_CM, "Tuned Confusion Matrix")
    with fig_cols[1]:
        render_image_if_exists(FIG_CLF_UNTUNED_ROC, "Untuned ROC Curve")
        render_image_if_exists(FIG_CLF_TUNED_ROC, "Tuned ROC Curve")

    # ---------- Interactive prediction ----------
    st.divider()
    st.subheader("Predict cancellation probability for a booking")
    st.caption("Prediction point: booking confirmation time (pre-arrival).")

    with st.form("classification_prediction_form"):
        booking_row = build_booking_form(df, prefix="clf")
        submit_clf = st.form_submit_button("Predict IsCanceled")

    if submit_clf:
        try:
            X_input = pd.DataFrame([booking_row])
            proba = float(selected_model.predict_proba(X_input)[0, 1])
            pred = int(proba >= 0.5)

            r1, r2 = st.columns(2)
            r1.metric("Probability of cancellation", f"{proba:.3f}")
            r2.metric("Predicted class", f"{pred} ({'Canceled' if pred else 'Not canceled'})")

            if pred == 1:
                st.error("Prediction: booking is likely to be **CANCELED** (IsCanceled = 1).")
            else:
                st.success("Prediction: booking is likely to be **HONORED** (IsCanceled = 0).")
        except Exception as e:
            st.error(f"Prediction error: {e}")

# =============================================================================
# 8. PAGE: REGRESSION (ADR)
# =============================================================================

elif page == "Regression (ADR)":
    st.title("Regression — Average Daily Rate (ADR)")

    # Explicit list of regression artifact candidates
    reg_candidates = [
        ("Best Regression Pipeline", ART_REG_BEST),
        ("Random Forest Regressor", ART_REG_RF),
        ("XGBoost Regressor", ART_REG_XGB),
        ("Decision Tree Regressor", ART_REG_TREE),
        ("Linear Regression", ART_REG_LINEAR),
    ]
    available_reg = [(label, path) for label, path in reg_candidates if file_exists(path)]

    if not available_reg:
        st.error(
            "No regression artifacts found.\n\n"
            "Expected one or more of:\n"
            f"- `{ART_REG_BEST}`\n"
            f"- `{ART_REG_RF}`\n"
            f"- `{ART_REG_XGB}`\n"
            f"- `{ART_REG_TREE}`\n"
            f"- `{ART_REG_LINEAR}`\n\n"
            "Run your regression training script from the project root."
        )
    else:
        labels = [x[0] for x in available_reg]
        selected_label = st.selectbox("Select regression artifact", labels)
        selected_path = dict(available_reg)[selected_label]
        reg_model = load_pipeline(selected_path)

        if reg_model is not None:
            st.success(f"Loaded **{selected_label}** from `{selected_path}`")

        # ---------- Regression tables ----------
        st.subheader("Regression evaluation tables")
        reg_comp = read_csv_safe(OUT_REG_COMPARISON_CSV)
        if reg_comp is not None:
            st.dataframe(reg_comp, use_container_width=True)

        reg_metrics = read_json(OUT_REG_METRICS_JSON)
        if reg_metrics is not None:
            st.write("**Regression metrics JSON**")
            st.json(reg_metrics)

        reg_tune = read_json(OUT_REG_TUNING_META)
        if reg_tune is not None:
            st.write("**Regression tuning metadata**")
            st.json(reg_tune)

        st.subheader("Regression plots")
        render_image_if_exists(FIG_REG_PRED_VS_ACTUAL, "Predicted vs Actual ADR")
        render_image_if_exists(FIG_REG_RESIDUALS, "Residuals")

        # ---------- Interactive ADR prediction ----------
        st.divider()
        st.subheader("Predict ADR for a booking")
        st.caption(
            "Note: `ADR` is the regression target, so it is excluded from the input form."
        )

        # Detect required raw features from fitted pipeline if available
        exclude_for_reg = ["ADR"]
        try:
            if hasattr(reg_model, "feature_names_in_"):
                allowed = list(reg_model.feature_names_in_)
                exclude_for_reg = [c for c in (NUMERICAL + CATEGORICAL + ["ADR"]) if c not in allowed]
            elif hasattr(reg_model, "named_steps") and "preprocessor" in reg_model.named_steps:
                prep = reg_model.named_steps["preprocessor"]
                if hasattr(prep, "feature_names_in_"):
                    allowed = list(prep.feature_names_in_)
                    exclude_for_reg = [c for c in (NUMERICAL + CATEGORICAL + ["ADR"]) if c not in allowed]
        except Exception:
            exclude_for_reg = ["ADR"]

        with st.form("regression_prediction_form"):
            reg_row = build_booking_form(df, prefix="reg", exclude_cols=exclude_for_reg)
            submit_reg = st.form_submit_button("Predict ADR")

        if submit_reg:
            try:
                X_reg = pd.DataFrame([reg_row])
                adr_pred = float(reg_model.predict(X_reg)[0])
                st.metric("Predicted ADR", f"{adr_pred:.2f}")
            except Exception as e:
                st.error(f"Prediction error: {e}")

# =============================================================================
# 9. PAGE: CLUSTERING
# =============================================================================

elif page == "Clustering":
    st.title("Clustering — Booking Segments")

    st.subheader("Clustering evaluation & comparison")
    clu_comp = read_csv_safe(OUT_CLU_COMPARISON_CSV)
    if clu_comp is not None:
        st.dataframe(clu_comp, use_container_width=True)
    else:
        st.info(f"Clustering comparison CSV not found: `{OUT_CLU_COMPARISON_CSV}`")

    clu_metrics = read_json(OUT_CLU_METRICS_JSON)
    if clu_metrics is not None:
        st.write("**Clustering metrics JSON**")
        st.json(clu_metrics)

    st.subheader("Cluster profiles / interpretation")
    profiles = read_csv_safe(OUT_CLU_PROFILES_CSV)
    if profiles is not None:
        st.dataframe(profiles, use_container_width=True)
    else:
        st.info(f"Cluster profiles CSV not found: `{OUT_CLU_PROFILES_CSV}`")

    dendro_summary = read_csv_safe(OUT_CLU_DENDROGRAM_CSV)
    if dendro_summary is not None:
        st.subheader("Dendrogram summary")
        st.dataframe(dendro_summary, use_container_width=True)

    st.subheader("Cluster visualizations")
    render_image_if_exists(FIG_CLU_PCA_2D, "PCA 2D Cluster Visualization")
    render_image_if_exists(FIG_CLU_DENDROGRAM, "Hierarchical Clustering Dendrogram")
    render_image_if_exists(FIG_CLU_SILHOUETTE, "Silhouette Scores by k")

    # ---------- Optional: assign a cluster ----------
    st.divider()
    st.subheader("Assign a booking to a cluster (optional)")
    clu_candidates = [
        ("Best Clustering Pipeline", ART_CLU_BEST),
        ("K-Means", ART_CLU_KMEANS),
        ("Agglomerative", ART_CLU_AGGLOM),
        ("Gaussian Mixture (GMM)", ART_CLU_GMM),
        ("DBSCAN", ART_CLU_DBSCAN),
    ]
    available_clu = [(label, path) for label, path in clu_candidates if file_exists(path)]

    if not available_clu:
        st.info("No saved clustering pipeline artifacts found.")
    else:
        clu_label = st.selectbox(
            "Select clustering artifact",
            [x[0] for x in available_clu],
            key="clu_model_select",
        )
        clu_path = dict(available_clu)[clu_label]
        clu_model = load_pipeline(clu_path)

        st.caption("Enter a JSON object with the clustering input features:")
        default_json = json.dumps(
            {
                "LeadTime": 30,
                "StaysInWeekendNights": 2,
                "StaysInWeekNights": 3,
                "ADR": 95.0,
                "TotalOfSpecialRequests": 1,
            },
            indent=2,
        )
        raw_json = st.text_area("Booking JSON", value=default_json, height=160)

        if st.button("Predict cluster"):
            try:
                row = json.loads(raw_json)
                X_clu = pd.DataFrame([row])
                cluster_id = clu_model.predict(X_clu)[0]
                st.success(f"Assigned cluster: **{cluster_id}**")
            except Exception as e:
                st.error(f"Clustering prediction error: {e}")

# =============================================================================
# 10. PAGE: PCA & LDA
# =============================================================================

elif page == "PCA & LDA":
    st.title("Dimensionality Reduction — PCA & LDA")

    st.subheader("Original vs PCA vs LDA comparison")
    pca_comp = read_csv_safe(OUT_PCA_LDA_COMPARISON)
    if pca_comp is not None:
        st.dataframe(pca_comp, use_container_width=True)
    else:
        st.info(
            f"PCA/LDA comparison CSV not found: `{OUT_PCA_LDA_COMPARISON}`.\n\n"
            "Run your PCA/LDA script to generate it."
        )

    st.subheader("PCA explained variance")
    pca_var = read_json(OUT_PCA_EXPLAINED_JSON)
    if pca_var is not None:
        st.json(pca_var)
    else:
        st.info(f"PCA explained variance JSON not found: `{OUT_PCA_EXPLAINED_JSON}`")

    render_image_if_exists(FIG_PCA_EXPLAINED, "PCA Cumulative Explained Variance")

    st.subheader("Saved PCA / LDA artifacts status")
    pca_artifacts = [
        ("Logistic Regression — Original", ART_PCA_LDA_LOGR_ORIG),
        ("Logistic Regression — PCA (95%)", ART_PCA_LDA_LOGR_PCA),
        ("Logistic Regression — LDA (1 comp)", ART_PCA_LDA_LOGR_LDA),
        ("XGBoost — Original", ART_PCA_LDA_XGB_ORIG),
        ("XGBoost — PCA (95%)", ART_PCA_LDA_XGB_PCA),
    ]
    status_rows = []
    for label, path in pca_artifacts:
        status_rows.append({
            "configuration": label,
            "artifact_path": path,
            "exists": "✅" if file_exists(path) else "❌",
        })
    st.dataframe(pd.DataFrame(status_rows), use_container_width=True)

# =============================================================================
# 11. PAGE: MODEL COMPARISON & TUNING
# =============================================================================

elif page == "Model Comparison & Tuning":
    st.title("Model Comparison & Hyperparameter Tuning")

    st.subheader("All comparison tables (explicit paths)")

    comparison_paths = [
        ("Classification — XGBoost untuned vs tuned", OUT_CLF_COMPARISON_CSV),
        ("Classification — Original vs PCA vs LDA", OUT_PCA_LDA_COMPARISON),
        ("Regression — Model comparison", OUT_REG_COMPARISON_CSV),
        ("Clustering — Algorithm comparison", OUT_CLU_COMPARISON_CSV),
    ]

    for label, path in comparison_paths:
        st.markdown(f"### {label}")
        if file_exists(path):
            st.caption(f"`{path}`")
            data = read_csv_safe(path)
            if data is not None:
                st.dataframe(data, use_container_width=True)
        else:
            st.warning(f"Missing: `{path}`")

    st.subheader("All tuning metadata (explicit paths)")

    tuning_paths = [
        ("Classification — Optuna tuning metadata", OUT_CLF_TUNING_META),
        ("Classification — Optuna metadata (artifacts copy)", ART_CLF_TUNING_META_ART),
        ("Regression — tuning metadata", OUT_REG_TUNING_META),
    ]

    for label, path in tuning_paths:
        st.markdown(f"### {label}")
        if file_exists(path):
            st.caption(f"`{path}`")
            st.json(read_json(path))
        else:
            st.warning(f"Missing: `{path}`")

    st.subheader("Selected / deployed models")
    st.markdown(
        f"""
- **Classification (IsCanceled):** Tuned XGBoost pipeline  
  Path: `{ART_CLF_TUNED_PIPELINE}` — {"✅ exists" if file_exists(ART_CLF_TUNED_PIPELINE) else "❌ missing"}
- **Regression (ADR):** Best saved regression pipeline  
  Path: `{ART_REG_BEST}` — {"✅ exists" if file_exists(ART_REG_BEST) else "⚠️ check alternative regression artifacts"}
- **Clustering:** Best clustering pipeline  
  Path: `{ART_CLU_BEST}` — {"✅ exists" if file_exists(ART_CLU_BEST) else "⚠️ check alternative clustering artifacts"}
"""
    )