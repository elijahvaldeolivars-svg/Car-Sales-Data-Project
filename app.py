import os
import json
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(
    page_title="Car Sales AI Governance Audit",
    page_icon="🚗",
    layout="wide",
)

# Helper to find artifact files whether placed in root or artifacts/ folder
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
    return metrics, race_df, gender_df, presidio_summary, presidio_rows, shap_imp, shap_details

st.title("🚗 Car Dataset Bias, Privacy & Explainability Audit")
st.caption(
    "Governance audit across 10,000 synthetic vehicle transactions evaluating PII/proxy leakage (Presidio), "
    "group pricing disparities (Fairlearn), and feature attribution (SHAP)."
)

try:
    metrics, race_df, gender_df, presidio_summary, presidio_rows, shap_imp, shap_details = load_artifacts()
except Exception as e:
    st.error(f"Missing or unreadable artifact file: {e}")
    st.info("Ensure all 7 files from artifacts.zip are uploaded to your GitHub repository.")
    st.stop()

# Top-level executive KPIs
col1, col2, col3, col4, col5 = st.columns(5)
col1.metric("Overall Over-MSRP Rate", f"{metrics['overall_over_msrp_rate']:.1%}")
col2.metric("Model ROC-AUC", f"{metrics['model_roc_auc']:.3f}")
col3.metric("Race Parity Diff", f"{metrics['race_demographic_parity_diff']:.3f}")
col4.metric("Race Parity Ratio", f"{metrics['race_demographic_parity_ratio']:.3f}")
col5.metric("Gender Parity Diff", f"{metrics['gender_demographic_parity_diff']:.3f}")

st.divider()

tab1, tab2, tab3 = st.tabs([
    "⚖️ Fairness & Bias (Fairlearn)",
    "🔒 Privacy & Proxies (Presidio)",
    "🧠 Explainability (SHAP)",
])

# ==================== TAB 1: FAIRLEARN ====================
with tab1:
    st.subheader("Group Fairness & Pricing Disparity Audit")
    st.markdown(
        "Even when `customer_race` and `customer_gender` are excluded from model training, "
        "correlated features (such as ZIP code, income, and credit score) produce substantial disparities "
        "in predicted and actual **Over-MSRP** outcomes."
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

    c1, c2 = st.columns(2)
    with c1:
        melted = active_df.melt(
            id_vars=[group_col],
            value_vars=["Actual Over-MSRP Rate", "Selection Rate (Predicted Over-MSRP)"],
            var_name="Metric",
            value_name="Rate",
        )
        fig_rate = px.bar(
            melted,
            x=group_col,
            y="Rate",
            color="Metric",
            barmode="group",
            title=f"Actual vs. Predicted Over-MSRP Rate by {group_choice}",
            text_auto=".1%",
        )
        fig_rate.update_yaxes(tickformat=".0%", range=[0, 1])
        st.plotly_chart(fig_rate, use_container_width=True)

    with c2:
        fig_markup = px.bar(
            active_df,
            x=group_col,
            y="Mean Dollar Markup ($)",
            color=group_col,
            title=f"Mean Dollar Markup Above/Below MSRP by {group_choice}",
            text_auto="$.0f",
        )
        fig_markup.update_layout(showlegend=False)
        st.plotly_chart(fig_markup, use_container_width=True)

    st.markdown("**Detailed Fairlearn Group Metrics**")
    st.dataframe(active_df, use_container_width=True, hide_index=True)

# ==================== TAB 2: PRESIDIO ====================
with tab2:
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
        zip_summary = (
            presidio_rows.groupby("drivers_license_zip")
            .agg(
                Transactions=("sale_id", "count"),
                Avg_MSRP=("vehicle_msrp", "mean"),
                Avg_Sale_Price=("final_sale_price", "mean"),
            )
            .reset_index()
        )
        zip_summary["Avg_Markup"] = zip_summary["Avg_Sale_Price"] - zip_summary["Avg_MSRP"]
        zip_summary["drivers_license_zip"] = zip_summary["drivers_license_zip"].astype(str)
        zip_summary = zip_summary.sort_values("Avg_Markup", ascending=False)

        fig_zip = px.bar(
            zip_summary,
            x="drivers_license_zip",
            y="Avg_Markup",
            title="Mean Price Markup ($) by 5-Digit Driver's License ZIP (Geographic Proxy)",
            labels={"drivers_license_zip": "ZIP Code", "Avg_Markup": "Mean Markup ($)"},
            text_auto="$.0f",
        )
        st.plotly_chart(fig_zip, use_container_width=True)

    st.markdown("**Redacted Transaction Audit Log (Safe for Public Dashboard Display)**")
    selected_cat = st.multiselect(
        "Filter by Vehicle Category:",
        options=sorted(presidio_rows["vehicle_category"].unique()),
        default=sorted(presidio_rows["vehicle_category"].unique()),
    )
    filtered_rows = presidio_rows[presidio_rows["vehicle_category"].isin(selected_cat)]
    st.dataframe(
        filtered_rows[["anonymized_audit_text", "pii_entity_count", "detected_entities"]].head(50),
        use_container_width=True,
        hide_index=True,
    )

# ==================== TAB 3: SHAP ====================
with tab3:
    st.subheader("Model Explainability & Proxy Feature Attribution")
    st.markdown(
        "Global and local SHAP values show which features push the model toward predicting an **Over-MSRP** "
        "outcome—highlighting how non-protected features can act as demographic proxies."
    )

    s1, s2 = st.columns(2)
    with s1:
        fig_shap = px.bar(
            shap_imp.sort_values("Mean |SHAP Value|", ascending=True),
            x="Mean |SHAP Value|",
            y="Feature",
            orientation="h",
            title="Global Feature Importance (Mean |SHAP Value|)",
        )
        st.plotly_chart(fig_shap, use_container_width=True)

    with s2:
        top_features = shap_imp["Feature"].tolist()
        chosen_feat = st.selectbox("Inspect Feature Impact vs. SHAP Value:", top_features, index=0)
        shap_col = f"shap_{chosen_feat}"

        fig_scatter = px.scatter(
            shap_details,
            x=chosen_feat,
            y=shap_col,
            color="customer_race",
            opacity=0.7,
            title=f"SHAP Dependence: {chosen_feat} colored by Customer Race",
            labels={shap_col: f"SHAP Impact on Over-MSRP ({chosen_feat})"},
        )
        fig_scatter.add_hline(y=0, line_dash="dash", line_color="gray")
        st.plotly_chart(fig_scatter, use_container_width=True)
