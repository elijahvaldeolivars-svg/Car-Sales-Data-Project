import os
import json
import numpy as np
import pandas as pd
import altair as alt
import streamlit as st

st.set_page_config(
    page_title="Car Sales AI Governance Audit",
    page_icon="🚗",
    layout="wide",
)

def resolve_path(filename: str) -> str:
    if os.path.exists(filename):
        return filename
    subpath = os.path.join("artifacts", filename)
    if os.path.exists(subpath):
        return subpath
    stem, ext = os.path.splitext(filename)
    for root, _, files in os.walk("."):
        if ".git" in root:
            continue
        for f in files:
            if f == filename or (f.startswith(stem) and f.endswith(ext)):
                return os.path.join(root, f)
    raise FileNotFoundError(f"Could not find {filename} anywhere in repository.")

@st.cache_data
def load_artifacts():
    with open(resolve_path("audit_summary_metrics.json"), "r") as f:
        metrics = json.load(f)
    race_df = pd.read_csv(resolve_path("fairlearn_by_race.csv"))
    gender_df = pd.read_csv(resolve_path("fairlearn_by_gender.csv"))
    presidio_summary = pd.read_csv(resolve_path("presidio_column_summary.csv"))
    presidio_rows = pd.read_parquet(resolve_path("presidio_audited_rows.parquet"))
    shap_imp = pd.read_csv(resolve_path("shap_importance.csv"))
    shap_details = pd.read_parquet(resolve_path("shap_sample_details.parquet"))

    mit_df, mit_summary, mit_err = None, None, None
    try:
        mit_df = pd.read_csv(resolve_path("fairlearn_mitigation_by_race.csv"))
        with open(resolve_path("fairlearn_mitigation_summary.json"), "r") as f:
            mit_summary = json.load(f)
    except Exception as e:
        mit_err = str(e)

    return metrics, race_df, gender_df, presidio_summary, presidio_rows, shap_imp, shap_details, mit_df, mit_summary, mit_err

def build_beeswarm_df(shap_imp, shap_details):
    feature_order = shap_imp["Feature"].tolist()
    rng = np.random.default_rng(42)
    records = []
    for feat in feature_order:
        shap_col = f"shap_{feat}"
        if shap_col not in shap_details.columns:
            continue
        s_vals = shap_details[shap_col].astype(float).values
        f_vals = shap_details[feat].astype(float).values
        f_min, f_max = np.nanmin(f_vals), np.nanmax(f_vals)
        norm_vals = (f_vals - f_min) / (f_max - f_min) if f_max > f_min else np.zeros_like(f_vals)
        hist, bin_edges = np.histogram(s_vals, bins=25)
        bin_idx = np.clip(np.digitize(s_vals, bin_edges) - 1, 0, len(hist) - 1)
        spread = (hist[bin_idx] / hist.max()) * 0.32
        jitter = rng.uniform(-spread, spread)
        for sv, fv, nv, jit in zip(s_vals, f_vals, norm_vals, jitter):
            records.append({
                "Feature": feat,
                "SHAP Value": float(sv),
                "Raw Feature Value": round(float(fv), 2),
                "Normalized Value": float(nv),
                "Jitter": float(jit),
            })
    return pd.DataFrame(records), feature_order

st.title("🚗 Car Dataset Bias, Privacy & Explainability Audit")
st.caption("Governance audit across 10,000 synthetic vehicle transactions evaluating PII/proxy leakage, group pricing disparities, Equalized Odds mitigation, and SHAP attribution.")

try:
    metrics, race_df, gender_df, presidio_summary, presidio_rows, shap_imp, shap_details, mit_df, mit_summary, mit_err = load_artifacts()
except Exception as e:
    st.error(f"Missing or unreadable artifact file: {e}")
    st.stop()

col1, col2, col3, col4, col5, col6 = st.columns(6)
col1.metric("Overall Over-MSRP Rate", f"{metrics['overall_over_msrp_rate']:.1%}")
col2.metric("Model ROC-AUC", f"{metrics['model_roc_auc']:.3f}")
col3.metric("Race Parity Diff", f"{metrics['race_demographic_parity_diff']:.3f}")
col4.metric("Race Equalized Odds Diff", f"{metrics['race_equalized_odds_diff']:.3f}")
col5.metric("Gender Parity Diff", f"{metrics['gender_demographic_parity_diff']:.3f}")
col6.metric("Gender Equalized Odds Diff", f"{metrics['gender_equalized_odds_diff']:.3f}")

st.divider()

tab1, tab2, tab3, tab4 = st.tabs([
    "⚖️ Fairness, Error Rates & Root Cause",
    "🛠️ ThresholdOptimizer Mitigation",
    "🔒 Privacy & Proxies (Presidio)",
    "🧠 Explainability (SHAP)",
])

# ==================== TAB 1: FAIRLEARN ====================
with tab1:
    st.subheader("Group Fairness & Error Rate Audit")
    group_choice = st.radio(
        "Select Protected Attribute:",
        ["Customer Race", "Customer Gender"],
        horizontal=True,
    )

    active_df = race_df.copy() if group_choice == "Customer Race" else gender_df.copy()
    group_col = "customer_race" if group_choice == "Customer Race" else "customer_gender"

    if "True Positive Rate" in active_df.columns:
        active_df["False Negative Rate"] = 1.0 - active_df["True Positive Rate"]

    c1, c2 = st.columns(2)
    with c1:
        st.markdown(f"**Actual vs. Predicted Over-MSRP Rate by {group_choice}**")
        rate_chart_df = active_df.set_index(group_col)[["Actual Over-MSRP Rate", "Selection Rate (Predicted Over-MSRP)"]]
        st.bar_chart(rate_chart_df)

    with c2:
        st.markdown(f"**Mean Dollar Markup ($) by {group_choice}**")
        markup_chart_df = active_df.set_index(group_col)[["Mean Dollar Markup ($)"]]
        st.bar_chart(markup_chart_df)

    st.divider()
    st.markdown(f"**False Positive Rate (FPR) vs. False Negative Rate (FNR) by {group_choice}**")
    err1, err2 = st.columns([1.4, 1])
    with err1:
        error_cols = [c for c in ["False Positive Rate", "False Negative Rate"] if c in active_df.columns]
        if error_cols:
            err_chart_df = active_df.set_index(group_col)[error_cols]
            st.bar_chart(err_chart_df)

    with err2:
        st.info(
            "**How to Read These Error Rates:**\n"
            "- **False Positive Rate (FPR):** Customer paid at or below MSRP, but the model falsely flagged them as Over-MSRP.\n"
      with err2:
     st.info(
         "**How to Read These Error Rates:**\n"
         "- **FPR:** Paid at/below MSRP, falsely flagged Over-MSRP.\n"
         "- **FNR (1 - TPR):** Paid Over-MSRP, missed by model.\n"
         "- **Equalized Odds Gap:** Largest group gap in FPR or TPR."
     )
