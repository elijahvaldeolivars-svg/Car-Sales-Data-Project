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
    raise FileNotFoundError(f"Could not find {filename} in root or artifacts/ directory.")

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

    mit_df, mit_summary = None, None
    try:
        mit_df = pd.read_csv(resolve_path("fairlearn_mitigation_by_race.csv"))
        with open(resolve_path("fairlearn_mitigation_summary.json"), "r") as f:
            mit_summary = json.load(f)
    except FileNotFoundError:
        pass

    return metrics, race_df, gender_df, presidio_summary, presidio_rows, shap_imp, shap_details, mit_df, mit_summary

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
st.caption(
    "Governance audit across 10,000 synthetic vehicle transactions evaluating PII/proxy leakage (Presidio), "
    "group pricing disparities, Equalized Odds & ThresholdOptimizer mitigation (Fairlearn), and feature attribution (SHAP)."
)

try:
    metrics, race_df, gender_df, presidio_summary, presidio_rows, shap_imp, shap_details, mit_df, mit_summary = load_artifacts()
except Exception as e:
    st.error(f"Missing or unreadable artifact file: {e}")
    st.info("Ensure all artifact files are uploaded to your GitHub repository.")
    st.stop()

# Top-level executive KPIs
col1, col2, col3, col4, col5, col6 = st.columns(6)
col1.metric("Overall Over-MSRP Rate", f"{metrics['overall_over_msrp_rate']:.1%}")
col2.metric("Model ROC-AUC", f"{metrics['model_roc_auc']:.3f}")
col3.metric(
    "Race Parity Diff",
    f"{metrics['race_demographic_parity_diff']:.3f}",
    help="Difference between highest and lowest group selection rates (0.00 = perfect parity).",
)
col4.metric(
    "Race Equalized Odds Diff",
    f"{metrics['race_equalized_odds_diff']:.3f}",
    help="Max disparity in either True Positive Rate or False Positive Rate across racial groups (0.00 = ideal).",
)
col5.metric(
    "Gender Parity Diff",
    f"{metrics['gender_demographic_parity_diff']:.3f}",
    help="Difference in predicted Over-MSRP selection rate across genders.",
)
col6.metric(
    "Gender Equalized Odds Diff",
    f"{metrics['gender_equalized_odds_diff']:.3f}",
    help="Max disparity in either TPR or FPR across genders (0.00 = ideal).",
)

st.divider()

tab1, tab2, tab3, tab4 = st.tabs([
    "⚖️ Fairness, Error Rates & Root Cause",
    "🛠️ ThresholdOptimizer Mitigation",
    "🔒 Privacy & Proxies (Presidio)",
    "🧠 Explainability (SHAP)",
])

# ==================== TAB 1: FAIRLEARN & ROOT CAUSE ====================
with tab1:
    st.subheader("1. Group Fairness & Error Rate Audit (Equalized Odds)")
    st.markdown(
        "**Equalized Odds** requires equal **True Positive Rates (TPR)** and equal "
        "**False Positive Rates (FPR)** across demographic groups. When error rates diverge, one group "
        "bears disproportionate prediction mistakes even when protected attributes are hidden during training."
    )

    group_choice = st.radio(
        "Select Protected Attribute:",
        ["Customer Race", "Customer Gender"],
        horizontal=True,
    )

    if group_choice == "Customer Race":
        active_df = race_df.copy()
        group_col = "customer_race"
    else:
        active_df = gender_df.copy()
        group_col = "customer_gender"

    if "True Positive Rate" in active_df.columns:
        active_df["False Negative Rate"] = 1.0 - active_df["True Positive Rate"]

    c1, c2 = st.columns(2)
    with c1:
        st.markdown(f"**Actual vs. Predicted Over-MSRP Rate by {group_choice}**")
        rate_chart_df = active_df.set_index(group_col)[
            ["Actual Over-MSRP Rate", "Selection Rate (Predicted Over-MSRP)"]
        ]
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
            "- **False Positive Rate (FPR):** Customer paid *at or below* MSRP, but the model falsely flagged them as Over-MSRP.\n"
            "- **False Negative Rate (FNR = 1 - TPR):** Customer *paid Over-MSRP*, but the model missed the markup.\n"
            "- **Equalized Odds Gap:** Driven by the largest gap across groups in either FPR or TPR (1 - FNR)."
        )

    st.markdown("**Detailed Fairlearn Group Metrics Table**")
    st.dataframe(active_df, use_container_width=True, hide_index=True)

    st.divider()

    st.subheader("2. Why Is the Data & Model Unfair? (Proxy & Structural Breakdown)")
    st.markdown(
        "Although `customer_race` and `customer_gender` were **removed** from training features, "
        "the model still learns demographic disparities through **correlated proxy variables**:"
    )

    rc1, rc2 = st.columns(2)
    with rc1:
        st.markdown(f"**Mechanism A: Geographic Redlining (`drivers_license_zip` by {group_choice})**")
        zip_group_counts = (
            presidio_rows.assign(ZIP=presidio_rows["drivers_license_zip"].astype(str))
            .groupby(["ZIP", group_col])
            .size()
            .reset_index(name="Transactions")
        )
        zip_bar = (
            alt.Chart(zip_group_counts)
            .mark_bar()
            .encode(
                x=alt.X("ZIP:N", title="Driver's License ZIP Code"),
                y=alt.Y("Transactions:Q", stack="normalize", axis=alt.Axis(format="%"), title="Group Share (%)"),
                color=alt.Color(f"{group_col}:N", title=group_choice),
                tooltip=["ZIP:N", f"{group_col}:N", "Transactions:Q"],
            )
            .properties(height=320)
        )
        st.altair_chart(zip_bar, use_container_width=True)

    with rc2:
        st.markdown(f"**Mechanism B: Financial & Behavioral Proxy Distributions by {group_choice}**")
        proxy_candidates = [
            c for c in ["annual_income", "credit_score", "shopping_duration_days", "touchpoints_count", "vehicle_msrp"]
            if c in shap_details.columns
        ]
        chosen_proxy = st.selectbox(
            "Select Proxy Feature to Compare Across Groups:",
            proxy_candidates,
            index=0,
        )
        proxy_box = (
            alt.Chart(shap_details)
            .mark_boxplot(extent="min-max")
            .encode(
                x=alt.X(f"{group_col}:N", title=group_choice),
                y=alt.Y(f"{chosen_proxy}:Q", title=chosen_proxy, scale=alt.Scale(zero=False)),
                color=alt.Color(f"{group_col}:N", legend=None),
            )
            .properties(height=280)
        )
        st.altair_chart(proxy_box, use_container_width=True)

# ==================== TAB 2: THRESHOLD OPTIMIZER ====================
with tab2:
    st.subheader("Post-Processing Mitigation with Fairlearn `ThresholdOptimizer`")
    st.markdown(
        "`ThresholdOptimizer` takes the trained baseline model's predicted probabilities and learns "
        "group-specific decision thresholds that equalize **True Positive Rates** and **False Positive Rates** "
        "(`constraints='equalized_odds'`) while maximizing overall accuracy."
    )

    if mit_df is None or mit_summary is None:
        st.warning(
            "Mitigation artifacts (`fairlearn_mitigation_by_race.csv` and `fairlearn_mitigation_summary.json`) "
            "were not found in the repository root."
        )
    else:
        eo_delta = mit_summary["mitigated_eo_diff"] - mit_summary["baseline_eo_diff"]
        dp_delta = mit_summary["mitigated_dp_diff"] - mit_summary["baseline_dp_diff"]
        acc_delta = mit_summary["mitigated_accuracy"] - mit_summary["baseline_accuracy"]

        m1, m2, m3, m4 = st.columns(4)
        m1.metric(
            "Equalized Odds Diff (After)",
            f"{mit_summary['mitigated_eo_diff']:.3f}",
            delta=f"{eo_delta:+.3f} vs baseline",
            delta_color="inverse",
        )
        m2.metric(
            "Demographic Parity Diff (After)",
            f"{mit_summary['mitigated_dp_diff']:.3f}",
            delta=f"{dp_delta:+.3f} vs baseline",
            delta_color="inverse",
        )
        m3.metric(
            "Demographic Parity Ratio (After)",
            f"{mit_summary['mitigated_dp_ratio']:.3f}",
            help="Closer to 1.00 indicates stronger parity across groups (4/5ths rule threshold = 0.80).",
        )
        m4.metric(
            "Model Accuracy (After)",
            f"{mit_summary['mitigated_accuracy']:.1%}",
            delta=f"{acc_delta:+.1%} fairness-accuracy trade-off",
        )

        st.divider()

        metric_to_compare = st.selectbox(
            "Select Metric to Compare Before vs. After Mitigation:",
            [
                "False Positive Rate",
                "False Negative Rate",
                "True Positive Rate",
                "Selection Rate",
                "Accuracy",
            ],
            index=0,
        )

        comp_chart = (
            alt.Chart(mit_df)
            .mark_bar()
            .encode(
                x=alt.X("customer_race:N", title="Customer Race"),
                y=alt.Y(f"{metric_to_compare}:Q", title=metric_to_compare, axis=alt.Axis(format=".0%")),
                color=alt.Color(
                    "Stage:N",
                    scale=alt.Scale(range=["#E53935", "#1E88E5"]),
                    title="Model Stage",
                ),
                xOffset=alt.XOffset("Stage:N"),
                tooltip=[
                    "customer_race:N",
                    "Stage:N",
                    alt.Tooltip(f"{metric_to_compare}:Q", format=".1%"),
                ],
            )
            .properties(height=380, title=f"{metric_to_compare} by Customer Race: Unmitigated vs. ThresholdOptimizer")
        )
        st.altair_chart(comp_chart, use_container_width=True)

        st.markdown("**Full Before-and-After Comparison Table**")
        st.dataframe(mit_df, use_container_width=True, hide_index=True)

# ==================== TAB 3: PRESIDIO ====================
with tab3:
    st.subheader("PII & Quasi-Identifier Detection Audit")
    st.markdown(
        "Presidio scanned structured fields and synthesized transaction logs to identify direct identifiers "
        "(`SALE_RECORD_ID`, `DATE_TIME`) and high-risk geographic/demographic proxies (`US_ZIP_CODE`, `NRP`)."
    )

    p1, p2 = st.columns([1, 1.3])
    with p1:
        st.markdown("**Column-Level Leakage Summary**")
        st.dataframe(presidio_summary, use_container_width=True, hide_index=True)

    with p2:
        st.markdown("**Mean Price Markup ($) by 5-Digit Driver's License ZIP (Geographic Proxy)**")
        zip_summary = (
            presidio_rows.groupby("drivers_license_zip")
            .agg(
                Transactions=("sale_id", "count"),
                Avg_MSRP=("vehicle_msrp", "mean"),
                Avg_Sale_Price=("final_sale_price", "mean"),
            )
            .reset_index()
        )
        zip_summary["Avg Markup ($)"] = zip_summary["Avg_Sale_Price"] - zip_summary["Avg_MSRP"]
        zip_summary["drivers_license_zip"] = zip_summary["drivers_license_zip"].astype(str)
        zip_chart_df = zip_summary
