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

def build_proxy_group_table(presidio_rows: pd.DataFrame, group_type: str) -> tuple[pd.DataFrame, str]:
    df = presidio_rows.copy()
    df["paid_over_msrp"] = (df["final_sale_price"] > df["vehicle_msrp"]).astype(int)
    df["markup"] = df["final_sale_price"] - df["vehicle_msrp"]

    if group_type == "Driver's License ZIP (Geographic Proxy)":
        col_name = "ZIP Code"
        df[col_name] = df["drivers_license_zip"].astype(str)
    else:
        col_name = "Credit Score Tier"
        df[col_name] = pd.cut(
            df["credit_score"],
            bins=[0, 579, 669, 739, 850],
            labels=["Subprime (<580)", "Fair (580-669)", "Good (670-739)", "Prime (740+)"],
        ).astype(str)

    summary = (
        df.groupby(col_name, observed=False)
        .agg(
            Transactions=("sale_id", "count"),
            **{
                "Actual Over-MSRP Rate": ("paid_over_msrp", "mean"),
                "Mean Dollar Markup ($)": ("markup", "mean"),
                "Avg Credit Score": ("credit_score", "mean"),
                "Avg Income ($)": ("annual_income", "mean"),
            },
        )
        .reset_index()
    )
    return summary, col_name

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

# ==================== TAB 1: FAIRLEARN & SENSITIVE VS NON-SENSITIVE ====================
with tab1:
    st.subheader("1. Sensitive vs. Non-Sensitive Feature Classification")
    st.markdown(
        "A common AI mistake is assuming data is 'safe' once **Race** and **Gender** are deleted. "
        "In reality, dataset features fall into **four distinct sensitivity tiers**—and seemingly non-sensitive "
        "variables (like ZIP code or credit score) often act as **hidden proxies**."
    )

    sensitivity_taxonomy = pd.DataFrame([
        {
            "Sensitivity Tier": "🔴 Direct Protected Attributes",
            "Dataset Columns": "customer_race, customer_gender",
            "Used in AI Training?": "No (Removed)",
            "Governance Risk": "Legally protected traits; used strictly as audit keys to measure group fairness.",
        },
        {
            "Sensitivity Tier": "🟠 Direct PII (Identifiers)",
            "Dataset Columns": "sale_id, sale_timestamp",
            "Used in AI Training?": "No (Removed)",
            "Governance Risk": "Traces back to an individual transaction; must be redacted (<REDACTED>) before sharing.",
        },
        {
            "Sensitivity Tier": "🟡 Quasi-Identifiers / Proxies",
            "Dataset Columns": "drivers_license_zip, credit_score, annual_income",
            "Used in AI Training?": "Yes (As Features)",
            "Governance Risk": "Look non-sensitive, but correlate strongly with race/gender and drive redlining bias.",
        },
        {
            "Sensitivity Tier": "🟢 Non-Sensitive Operational Features",
            "Dataset Columns": "vehicle_category, vehicle_msrp, shopping_duration_days, touchpoints_count, previous_cars_owned",
            "Used in AI Training?": "Yes (As Features)",
            "Governance Risk": "Low direct identity risk; reflect vehicle choice and shopping behavior.",
        },
    ])
    st.dataframe(sensitivity_taxonomy, use_container_width=True, hide_index=True)

    st.divider()

    st.subheader("2. Group Fairness & Error Rate Audit (Protected & Proxy Attributes)")
    st.markdown(
        "Compare outcomes across **Protected Attributes** (`Race`, `Gender`) as well as **Quasi-Identifier Proxies** "
        "(`ZIP Code`, `Credit Score Tier`) to see how pricing and model errors shift across groups."
    )

    group_choice = st.radio(
        "Select Attribute to Audit:",
        [
            "Customer Race (Protected)",
            "Customer Gender (Protected)",
            "Driver's License ZIP (Geographic Proxy)",
            "Credit Score Tier (Financial Proxy)",
        ],
        horizontal=True,
    )

    is_protected = group_choice in ["Customer Race (Protected)", "Customer Gender (Protected)"]

    if group_choice == "Customer Race (Protected)":
        active_df = race_df.copy()
        group_col = "customer_race"
    elif group_choice == "Customer Gender (Protected)":
        active_df = gender_df.copy()
        group_col = "customer_gender"
    else:
        active_df, group_col = build_proxy_group_table(presidio_rows, group_choice)

    if is_protected and "True Positive Rate" in active_df.columns:
        active_df["False Negative Rate"] = 1.0 - active_df["True Positive Rate"]

    c1, c2 = st.columns(2)
    with c1:
        if is_protected:
            st.markdown(f"**Actual vs. Predicted Over-MSRP Rate by {group_choice}**")
            rate_chart_df = active_df.set_index(group_col)[
                ["Actual Over-MSRP Rate", "Selection Rate (Predicted Over-MSRP)"]
            ]
        else:
            st.markdown(f"**Actual Over-MSRP Rate by {group_choice}**")
            rate_chart_df = active_df.set_index(group_col)[["Actual Over-MSRP Rate"]]
        st.bar_chart(rate_chart_df)

    with c2:
        st.markdown(f"**Mean Dollar Markup ($) by {group_choice}**")
        markup_chart_df = active_df.set_index(group_col)[["Mean Dollar Markup ($)"]]
        st.bar_chart(markup_chart_df)

    if is_protected:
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

    st.markdown(f"**Detailed Group Metrics Table ({group_choice})**")
    st.dataframe(active_df, use_container_width=True, hide_index=True)

    st.divider()

    st.subheader("3. Root Cause: How Proxies Leak Protected Information")
    root_group_label = st.radio(
        "Inspect Proxy Leakage Against:",
        ["Customer Race", "Customer Gender"],
        horizontal=True,
        key="root_cause_radio",
    )
    root_col = "customer_race" if root_group_label == "Customer Race" else "customer_gender"

    rc1, rc2 = st.columns(2)
    with rc1:
        st.markdown(f"**Mechanism A: Geographic Redlining (`drivers_license_zip` by {root_group_label})**")
        zip_group_counts = (
            presidio_rows.assign(ZIP=presidio_rows["drivers_license_zip"].astype(str))
            .groupby(["ZIP", root_col])
            .size()
            .reset_index(name="Transactions")
        )
        zip_bar = (
            alt.Chart(zip_group_counts)
            .mark_bar()
            .encode(
                x=alt.X("ZIP:N", title="Driver's License ZIP Code"),
                y=alt.Y("Transactions:Q", stack="normalize", axis=alt.Axis(format="%"), title="Group Share (%)"),
                color=alt.Color(f"{root_col}:N", title=root_group_label),
                tooltip=["ZIP:N", f"{root_col}:N", "Transactions:Q"],
            )
            .properties(height=320)
        )
        st.altair_chart(zip_bar, use_container_width=True)

    with rc2:
        st.markdown(f"**Mechanism B: Financial & Behavioral Proxy Distributions by {root_group_label}**")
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
                x=alt.X(f"{root_col}:N", title=root_group_label),
                y=alt.Y(f"{chosen_proxy}:Q", title=chosen_proxy, scale=alt.Scale(zero=False)),
                color=alt.Color(f"{root_col}:N", legend=None),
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
        st.warning(f"Mitigation load status: {mit_err}")
    else:
        eo_delta = mit_summary["mitigated_eo_diff"] - mit_summary["baseline_eo_diff"]
        dp_delta = mit_summary["mitigated_dp_diff"] - mit_summary["baseline_dp_diff"]
        acc_delta = mit_summary["mitigated_accuracy"] - mit_summary["baseline_accuracy"]

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Equalized Odds Diff (After)", f"{mit_summary['mitigated_eo_diff']:.3f}", delta=f"{eo_delta:+.3f} vs baseline", delta_color="inverse")
        m2.metric("Demographic Parity Diff (After)", f"{mit_summary['mitigated_dp_diff']:.3f}", delta=f"{dp_delta:+.3f} vs baseline", delta_color="inverse")
        m3.metric("Demographic Parity Ratio (After)", f"{mit_summary['mitigated_dp_ratio']:.3f}")
        m4.metric("Model Accuracy (After)", f"{mit_summary['mitigated_accuracy']:.1%}", delta=f"{acc_delta:+.1%} fairness-accuracy trade-off")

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
        zip_chart_df = zip_summary.set_index("drivers_license_zip")[["Avg Markup ($)"]]
        st.bar_chart(zip_chart_df)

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

# ==================== TAB 4: SHAP ====================
with tab4:
    st.subheader("Model Explainability & Proxy Feature Attribution")
    st.markdown(
        "Global and local SHAP values show which features push the model toward predicting an **Over-MSRP** "
        "outcome—highlighting how non-protected features can act as demographic proxies."
    )

    st.markdown("**SHAP Summary Beeswarm Plot (500-Row Audit Sample)**")
    st.caption(
        "Each dot is one customer transaction. Horizontal position shows whether the feature pushed the "
        "Over-MSRP prediction higher (right) or lower (left); color shows normalized feature value (blue = low, red = high)."
    )

    beeswarm_df, feature_order = build_beeswarm_df(shap_imp, shap_details)

    zero_rule = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(
        color="gray", strokeDash=[4, 4]
    ).encode(x="x:Q")

    beeswarm_points = (
        alt.Chart(beeswarm_df)
        .mark_circle(size=32, opacity=0.75)
        .encode(
            x=alt.X("SHAP Value:Q", title="SHAP Value (Impact on Over-MSRP Prediction)"),
            y=alt.Y("Feature:N", sort=feature_order, title=None),
            yOffset=alt.YOffset("Jitter:Q"),
            color=alt.Color(
                "Normalized Value:Q",
                scale=alt.Scale(
                    domain=[0, 0.5, 1],
                    range=["#1E88E5", "#9C27B0", "#FF0D57"],
                ),
                legend=alt.Legend(title="Feature Value (Low -> High)"),
            ),
            tooltip=["Feature:N", "Raw Feature Value:Q", alt.Tooltip("SHAP Value:Q", format=".4f")],
        )
        .properties(height=420)
    )

    st.altair_chart(zero_rule + beeswarm_points, use_container_width=True)

    st.divider()

    s1, s2 = st.columns(2)
    with s1:
        st.markdown("**Global Feature Importance (Mean |SHAP Value|)**")
        shap_chart_df = shap_imp.set_index("Feature")[["Mean |SHAP Value|"]]
        st.bar_chart(shap_chart_df, horizontal=True)

    with s2:
        top_features = shap_imp["Feature"].tolist()
        chosen_feat = st.selectbox("Inspect Feature Impact vs. SHAP Value:", top_features, index=0)
        shap_col = f"shap_{chosen_feat}"

        st.markdown(f"**SHAP Dependence: {chosen_feat} colored by Customer Race**")
        st.scatter_chart(
            shap_details,
            x=chosen_feat,
            y=shap_col,
            color="customer_race",
        )
