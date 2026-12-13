import os
import json
import hashlib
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
    raise FileNotFoundError(f"Could not find {filename} in repository.")


@st.cache_data
def load_artifacts():
    with open(resolve_path("audit_summary_metrics.json"), "r") as f:
        metrics = json.load(f)
    race_df = pd.read_csv(resolve_path("fairlearn_by_race.csv"))
    gender_df = pd.read_csv(resolve_path("fairlearn_by_gender.csv"))
    presidio_summary = pd.read_csv(
        resolve_path("presidio_column_summary.csv")
    )
    presidio_rows = pd.read_parquet(
        resolve_path("presidio_audited_rows.parquet")
    )
    shap_imp = pd.read_csv(resolve_path("shap_importance.csv"))
    shap_details = pd.read_parquet(
        resolve_path("shap_sample_details.parquet")
    )

    mit_df, mit_summary, mit_err = None, None, None
    try:
        mit_df = pd.read_csv(
            resolve_path("fairlearn_mitigation_by_race.csv")
        )
        with open(
            resolve_path("fairlearn_mitigation_summary.json"), "r"
        ) as f:
            mit_summary = json.load(f)
    except Exception as e:
        mit_err = str(e)

    return (
        metrics,
        race_df,
        gender_df,
        presidio_summary,
        presidio_rows,
        shap_imp,
        shap_details,
        mit_df,
        mit_summary,
        mit_err,
    )


def apply_presidio_operator(row, operator: str) -> str:
    text = str(row.get("anonymized_audit_text", ""))
    zip_val = str(row.get("drivers_license_zip", "00000"))
    sale_val = str(row.get("sale_id", "SALE-0000"))
    race_val = str(row.get("customer_race", "Unknown"))

    if operator == "Replace (<ENTITY_TYPE>)":
        return text

    if operator == "Redact ([REDACTED])":
        out = text.replace("<SALE_RECORD_ID>", "[REDACTED]")
        out = out.replace("<DATE_TIME>", "[REDACTED]")
        out = out.replace("<US_ZIP_CODE>", "[REDACTED]")
        out = out.replace("<NRP>", "[REDACTED]")
        out = out.replace(race_val, "[REDACTED]")
        return out

    if operator == "Mask (****)":
        masked_zip = zip_val[:2] + "***" if len(zip_val) >= 2 else "*****"
        out = text.replace("<SALE_RECORD_ID>", "SALE-****")
        out = out.replace("<DATE_TIME>", "****-**-**")
        out = out.replace("<US_ZIP_CODE>", masked_zip)
        out = out.replace("<NRP>", "****")
        out = out.replace(race_val, "****")
        return out

    if operator == "Hash (SHA-256)":
        h_sale = hashlib.sha256(sale_val.encode()).hexdigest()[:10]
        h_zip = hashlib.sha256(zip_val.encode()).hexdigest()[:10]
        h_race = hashlib.sha256(race_val.encode()).hexdigest()[:10]
        out = text.replace("<SALE_RECORD_ID>", f"sha256:{h_sale}")
        out = out.replace("<DATE_TIME>", "sha256:time_redacted")
        out = out.replace("<US_ZIP_CODE>", f"sha256:{h_zip}")
        out = out.replace("<NRP>", f"sha256:{h_race}")
        out = out.replace(race_val, f"sha256:{h_race}")
        return out

    return text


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
        if f_max > f_min:
            norm_vals = (f_vals - f_min) / (f_max - f_min)
        else:
            norm_vals = np.zeros_like(f_vals)
        hist, bin_edges = np.histogram(s_vals, bins=25)
        bin_idx = np.clip(
            np.digitize(s_vals, bin_edges) - 1, 0, len(hist) - 1
        )
        spread = (hist[bin_idx] / hist.max()) * 0.32
        jitter = rng.uniform(-spread, spread)
        for sv, fv, nv, jit in zip(s_vals, f_vals, norm_vals, jitter):
            records.append(
                {
                    "Feature": feat,
                    "SHAP Value": float(sv),
                    "Raw Feature Value": round(float(fv), 2),
                    "Normalized Value": float(nv),
                    "Jitter": float(jit),
                }
            )
    return pd.DataFrame(records), feature_order


def classify_feature_type(feat_name: str) -> str:
    proxies = {
        "drivers_license_zip",
        "credit_score",
        "annual_income",
    }
    if feat_name in proxies:
        return "Proxy (Indirect Sensitive)"
    return "Non-Sensitive (Operational)"


st.title("🚗 Car Dataset Bias, Privacy & Explainability Audit")
st.caption(
    "Governance audit across 10,000 synthetic vehicle transactions "
    "evaluating PII leakage, group disparities, and SHAP attribution."
)

try:
    (
        metrics,
        race_df,
        gender_df,
        presidio_summary,
        presidio_rows,
        shap_imp,
        shap_details,
        mit_df,
        mit_summary,
        mit_err,
    ) = load_artifacts()
except Exception as e:
    st.error(f"Missing or unreadable artifact file: {e}")
    st.stop()

col1, col2, col3, col4, col5, col6 = st.columns(6)
col1.metric(
    "Overall Over-MSRP Rate",
    f"{metrics['overall_over_msrp_rate']:.1%}",
)
col2.metric("Model ROC-AUC", f"{metrics['model_roc_auc']:.3f}")
col3.metric(
    "Race Parity Diff",
    f"{metrics['race_demographic_parity_diff']:.3f}",
)
col4.metric(
    "Race Equalized Odds Diff",
    f"{metrics['race_equalized_odds_diff']:.3f}",
)
col5.metric(
    "Gender Parity Diff",
    f"{metrics['gender_demographic_parity_diff']:.3f}",
)
col6.metric(
    "Gender Equalized Odds Diff",
    f"{metrics['gender_equalized_odds_diff']:.3f}",
)

st.divider()

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "⚖️ Fairness, Error Rates & Root Cause",
        "🛠️ ThresholdOptimizer Mitigation",
        "🔒 Privacy & Proxies (Presidio)",
        "🧠 Explainability (SHAP)",
    ]
)

# ==================== TAB 1: FAIRLEARN ====================
with tab1:
    st.subheader("Group Fairness & Error Rate Audit")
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
        active_df["False Negative Rate"] = (
            1.0 - active_df["True Positive Rate"]
        )

    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            f"**Actual vs. Predicted Over-MSRP Rate by {group_choice}**"
        )
        rate_cols = [
            "Actual Over-MSRP Rate",
            "Selection Rate (Predicted Over-MSRP)",
        ]
        rate_chart_df = active_df.set_index(group_col)[rate_cols]
        st.bar_chart(rate_chart_df)

    with c2:
        st.markdown(f"**Mean Dollar Markup ($) by {group_choice}**")
        markup_chart_df = active_df.set_index(group_col)[
            ["Mean Dollar Markup ($)"]
        ]
        st.bar_chart(markup_chart_df)

    st.divider()
    st.markdown(
        "**False Positive (FPR) vs. False Negative Rate (FNR)**"
    )
    err1, err2 = st.columns([1.4, 1])
    with err1:
        error_cols = [
            c
            for c in ["False Positive Rate", "False Negative Rate"]
            if c in active_df.columns
        ]
        if error_cols:
            err_chart_df = active_df.set_index(group_col)[error_cols]
            st.bar_chart(err_chart_df)

    with err2:
        st.info(
            "**How to Read These Error Rates:**\n"
            "- **FPR:** Paid at/below MSRP, falsely flagged Over-MSRP.\n"
            "- **FNR (1 - TPR):** Paid Over-MSRP, missed by model.\n"
            "- **Equalized Odds Gap:** Largest group gap in FPR or TPR."
        )

    st.markdown(f"**Detailed Group Metrics Table ({group_choice})**")
    st.dataframe(active_df, use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("Root Cause: How Proxies Leak Protected Information")
    rc1, rc2 = st.columns(2)
    with rc1:
        st.markdown(
            "**Mechanism A: Geographic Redlining (`drivers_license_zip`)**"
        )
        zip_group_counts = (
            presidio_rows.assign(
                ZIP=presidio_rows["drivers_license_zip"].astype(str)
            )
            .groupby(["ZIP", group_col])
            .size()
            .reset_index(name="Transactions")
        )
        zip_bar = (
            alt.Chart(zip_group_counts)
            .mark_bar()
            .encode(
                x=alt.X("ZIP:N", title="Driver's License ZIP Code"),
                y=alt.Y(
                    "Transactions:Q",
                    stack="normalize",
                    axis=alt.Axis(format="%"),
                    title="Group Share (%)",
                ),
                color=alt.Color(f"{group_col}:N", title=group_choice),
                tooltip=["ZIP:N", f"{group_col}:N", "Transactions:Q"],
            )
            .properties(height=320)
        )
        st.altair_chart(zip_bar, use_container_width=True)

    with rc2:
        st.markdown(
            "**Mechanism B: Financial & Behavioral Proxy Distributions**"
        )
        all_proxies = [
            "annual_income",
            "credit_score",
            "shopping_duration_days",
            "touchpoints_count",
            "vehicle_msrp",
        ]
        proxy_candidates = [
            c for c in all_proxies if c in shap_details.columns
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
                y=alt.Y(
                    f"{chosen_proxy}:Q",
                    title=chosen_proxy,
                    scale=alt.Scale(zero=False),
                ),
                color=alt.Color(f"{group_col}:N", legend=None),
            )
            .properties(height=280)
        )
        st.altair_chart(proxy_box, use_container_width=True)

# ==================== TAB 2: THRESHOLD OPTIMIZER ====================
with tab2:
    st.subheader(
        "Post-Processing Mitigation with Fairlearn `ThresholdOptimizer`"
    )
    st.markdown(
        "`ThresholdOptimizer` learns group-specific thresholds that "
        "equalize True Positive and False Positive Rates "
        "(`equalized_odds`) while preserving accuracy."
    )

    if mit_df is None or mit_summary is None:
        st.warning(f"Mitigation load status: {mit_err}")
    else:
        eo_delta = (
            mit_summary["mitigated_eo_diff"]
            - mit_summary["baseline_eo_diff"]
        )
        dp_delta = (
            mit_summary["mitigated_dp_diff"]
            - mit_summary["baseline_dp_diff"]
        )
        acc_delta = (
            mit_summary["mitigated_accuracy"]
            - mit_summary["baseline_accuracy"]
        )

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
        )
        m4.metric(
            "Model Accuracy (After)",
            f"{mit_summary['mitigated_accuracy']:.1%}",
            delta=f"{acc_delta:+.1%} trade-off",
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
                y=alt.Y(
                    f"{metric_to_compare}:Q",
                    title=metric_to_compare,
                    axis=alt.Axis(format=".0%"),
                ),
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
            .properties(
                height=380,
                title=f"{metric_to_compare}: Unmitigated vs. Mitigated",
            )
        )
        st.altair_chart(comp_chart, use_container_width=True)

        st.markdown("**Full Before-and-After Comparison Table**")
        st.dataframe(mit_df, use_container_width=True, hide_index=True)

# ==================== TAB 3: PRESIDIO ====================
with tab3:
    st.subheader("PII & Quasi-Identifier Detection Audit")
    st.markdown(
        "Presidio scanned structured fields and transaction logs to "
        "identify direct identifiers and geographic/demographic proxies."
    )

    p1, p2 = st.columns([1, 1.3])
    with p1:
        st.markdown("**Column-Level Leakage Summary**")
        st.dataframe(
            presidio_summary, use_container_width=True, hide_index=True
        )

    with p2:
        st.markdown(
            "**Mean Price Markup ($) by 5-Digit Driver's License ZIP**"
        )
        zip_summary = (
            presidio_rows.groupby("drivers_license_zip")
            .agg(
                Transactions=("final_sale_price", "count"),
                Avg_MSRP=("vehicle_msrp", "mean"),
                Avg_Sale_Price=("final_sale_price", "mean"),
            )
            .reset_index()
        )
        zip_summary["Avg Markup ($)"] = (
            zip_summary["Avg_Sale_Price"] - zip_summary["Avg_MSRP"]
        )
        zip_summary["drivers_license_zip"] = zip_summary[
            "drivers_license_zip"
        ].astype(str)
        zip_chart_df = zip_summary.set_index("drivers_license_zip")[
            ["Avg Markup ($)"]
        ]
        st.bar_chart(zip_chart_df)

    st.divider()
    st.subheader("Interactive Presidio Anonymization Sandbox")
    st.markdown(
        "Switch between Presidio anonymization operators to see how "
        "PII and proxies transform behind the scenes."
    )

    ctrl1, ctrl2 = st.columns([1.2, 1])
    with ctrl1:
        operator_choice = st.radio(
            "Select Presidio Anonymization Operator:",
            [
                "Replace (<ENTITY_TYPE>)",
                "Redact ([REDACTED])",
                "Mask (****)",
                "Hash (SHA-256)",
            ],
            horizontal=True,
        )

    with ctrl2:
        all_cats = sorted(presidio_rows["vehicle_category"].unique())
        selected_cat = st.multiselect(
            "Filter by Vehicle Category:",
            options=all_cats,
            default=all_cats,
        )

    operator_notes = {
        "Replace (<ENTITY_TYPE>)": (
            "**Replace (`<ENTITY_TYPE>`):** Swaps each detected secret "
            "with its category label so analysts know *what* was there "
            "without seeing the real value."
        ),
        "Redact ([REDACTED])": (
            "**Redact (`[REDACTED]`):** Completely blacks out every "
            "sensitive clue—leaving zero hints about entity type or length."
        ),
        "Mask (****)": (
            "**Mask (`****`):** Hides sensitive characters with stars "
            "while optionally keeping a tiny prefix (like `90***`) for "
            "regional grouping."
        ),
        "Hash (SHA-256)": (
            "**Hash (`SHA-256`):** Turns each value into a scrambled "
            "digital fingerprint—hiding identities while still letting "
            "engineers match repeat customers."
        ),
    }
    st.info(operator_notes[operator_choice])

    filtered_rows = presidio_rows[
        presidio_rows["vehicle_category"].isin(selected_cat)
    ].head(50).copy()

    filtered_rows["Transformed Audit Log"] = filtered_rows.apply(
        lambda r: apply_presidio_operator(r, operator_choice), axis=1
    )

    display_cols = [
        "Transformed Audit Log",
        "pii_entity_count",
        "detected_entities",
    ]
    st.dataframe(
        filtered_rows[display_cols],
        use_container_width=True,
        hide_index=True,
    )

# ==================== TAB 4: SHAP ====================
with tab4:
    st.subheader("Model Explainability: Sensitive vs. Non-Sensitive Impact")
    st.markdown(
        "Even though **Race** and **Gender** were removed before "
        "training, SHAP reveals how **Proxy** and **Non-Sensitive** "
        "features carry group differences into predictions."
    )

    shap_df = shap_details.copy()
    if (
        "customer_gender" not in shap_df.columns
        and "customer_gender" in presidio_rows.columns
        and len(presidio_rows) >= len(shap_df)
    ):
        shap_df["customer_gender"] = (
            presidio_rows["customer_gender"]
            .iloc[: len(shap_df)]
            .values
        )

    avail_sens = []
    if "customer_race" in shap_df.columns:
        avail_sens.append("Customer Race")
    if "customer_gender" in shap_df.columns:
        avail_sens.append("Customer Gender")

    shap_cols = [
        c
        for c in shap_df.columns
        if c.startswith("shap_")
        and pd.api.types.is_numeric_dtype(shap_df[c])
    ]

    # --- SECTION 1: SENSITIVE GROUP ATTRIBUTION ---
    if avail_sens and shap_cols:
        st.markdown(
            "**1. Sensitive Group Impact (Race & Gender via Proxy SHAP)**"
        )
        sg1, sg2 = st.columns([1, 2])
        with sg1:
            sens_attr = st.radio(
                "Select Sensitive Attribute to Audit:",
                avail_sens,
                horizontal=True,
            )
            sens_col = (
                "customer_race"
                if sens_attr == "Customer Race"
                else "customer_gender"
            )

            feat_options = ["All Features Combined (Net SHAP Push)"] + [
                c.replace("shap_", "") for c in shap_cols
            ]
            selected_driver = st.selectbox(
                "Measure SHAP Push Through:",
                feat_options,
                index=0,
            )
            st.caption(
                "Positive bars (+) push toward Over-MSRP; "
                "negative bars (-) push toward a fair price."
            )

        with sg2:
            if selected_driver == "All Features Combined (Net SHAP Push)":
                shap_df["Net_SHAP"] = shap_df[shap_cols].sum(axis=1)
                y_label = "Avg Net SHAP Push"
            else:
                shap_df["Net_SHAP"] = shap_df[f"shap_{selected_driver}"]
                y_label = f"Avg SHAP Push ({selected_driver})"

            group_shap = (
                shap_df.groupby(sens_col)["Net_SHAP"]
                .mean()
                .reset_index()
            )
            group_shap["Direction"] = np.where(
                group_shap["Net_SHAP"] >= 0,
                "Pushes Over-MSRP (+)",
                "Pushes Fair Price (-)",
            )

            sens_bar = (
                alt.Chart(group_shap)
                .mark_bar()
                .encode(
                    x=alt.X(f"{sens_col}:N", title=sens_attr),
                    y=alt.Y("Net_SHAP:Q", title=y_label),
                    color=alt.Color(
                        "Direction:N",
                        scale=alt.Scale(
                            domain=[
                                "Pushes Over-MSRP (+)",
                                "Pushes Fair Price (-)",
                            ],
                            range=["#E53935", "#1E88E5"],
                        ),
                    ),
                    tooltip=[
                        f"{sens_col}:N",
                        alt.Tooltip("Net_SHAP:Q", format="+.4f"),
                    ],
                )
                .properties(height=260)
            )
            st.altair_chart(sens_bar, use_container_width=True)

        st.divider()

    # --- SECTION 2: INTERACTIVE WHAT-IF LIKELIHOOD SCALE ---
    st.markdown(
        "**2. Interactive 'What-If' Likelihood Scale**"
    )
    st.caption(
        "Adjust sliders to test how Sensitive vs. Non-Sensitive "
        "features shift the Over-MSRP likelihood."
    )

    sim1, sim2, sim3 = st.columns([1, 1.2, 1])

    with sim1:
        st.markdown("**Sensitive Attributes (Audit Keys)**")
        if "customer_race" in shap_df.columns:
            race_opts = sorted(
                shap_df["customer_race"].dropna().unique().tolist()
            )
            sim_race = st.selectbox("Customer Race:", race_opts, index=0)
        else:
            sim_race = None

        if "customer_gender" in shap_df.columns:
            gen_opts = sorted(
                shap_df["customer_gender"].dropna().unique().tolist()
            )
            sim_gender = st.selectbox(
                "Customer Gender:", gen_opts, index=0
            )
        else:
            sim_gender = None

        st.info(
            "Race & Gender were excluded from training, so changing "
            "them directly adds **0.0%** unless correlated proxies "
            "(like credit or ZIP) shift with them."
        )

    with sim2:
        st.markdown("**Non-Sensitive & Proxy Sliders**")
        num_sliders = {}
        slider_specs = [
            ("credit_score", "Credit Score (Proxy)"),
            ("annual_income", "Annual Income $ (Proxy)"),
            ("vehicle_msrp", "Vehicle MSRP $ (Non-Sensitive)"),
            ("shopping_duration_days", "Shopping Days (Non-Sensitive)"),
            ("touchpoints_count", "Dealer Touchpoints (Non-Sensitive)"),
        ]
        for col_name, label in slider_specs:
            if (
                col_name in shap_df.columns
                and pd.api.types.is_numeric_dtype(shap_df[col_name])
            ):
                c_min = float(shap_df[col_name].min())
                c_max = float(shap_df[col_name].max())
                c_med = float(shap_df[col_name].median())
                if c_max > c_min:
                    num_sliders[col_name] = st.slider(
                        label,
                        min_value=int(c_min),
                        max_value=int(c_max),
                        value=int(c_med),
                    )

    with sim3:
        st.markdown("**Predicted Over-MSRP Likelihood**")
        base_rate = float(metrics["overall_over_msrp_rate"])
        base_logit = float(np.log(base_rate / (1.0 - base_rate)))

        total_shap_shift = 0.0
        for col_name, user_val in num_sliders.items():
            shap_col = f"shap_{col_name}"
            if shap_col in shap_df.columns:
                x_vals = shap_df[col_name].astype(float).values
                y_vals = shap_df[shap_col].astype(float).values
                if np.std(x_vals) > 0:
                    slope, intercept = np.polyfit(x_vals, y_vals, 1)
                    total_shap_shift += float(
                        slope * user_val + intercept
                    )

        grp_mask = pd.Series(True, index=shap_df.index)
        if sim_race is not None and "customer_race" in shap_df.columns:
            grp_mask = grp_mask & (shap_df["customer_race"] == sim_race)
        if (
            sim_gender is not None
            and "customer_gender" in shap_df.columns
        ):
            grp_mask = grp_mask & (
                shap_df["customer_gender"] == sim_gender
            )

        if grp_mask.sum() > 0 and shap_cols:
            group_proxy_bias = (
                float(shap_df.loc[grp_mask, shap_cols].sum(axis=1).mean())
                * 0.25
            )
        else:
            group_proxy_bias = 0.0

        include_proxy_link = st.checkbox(
            "Include real-world proxy link for selected Race/Gender",
            value=True,
        )
        applied_group_shift = (
            group_proxy_bias if include_proxy_link else 0.0
        )

        final_logit = base_logit + total_shap_shift + applied_group_shift
        pred_prob = float(1.0 / (1.0 + np.exp(-final_logit)))
        delta_pct = (pred_prob - base_rate) * 100.0

        st.metric(
            "Over-MSRP Likelihood",
            f"{pred_prob:.1%}",
            delta=f"{delta_pct:+.1f}% vs {base_rate:.1%} baseline",
            delta_color="inverse",
        )
        st.progress(min(max(pred_prob, 0.0), 1.0))

        st.write(
            f"- **Baseline Rate:** `{base_rate:.1%}`\n"
            f"- **Non-Sensitive/Proxy Shift:** `{total_shap_shift:+.3f}`\n"
            f"- **Group Proxy Link:** `{applied_group_shift:+.3f}`"
        )

    st.divider()

    # --- SECTION 3: BEESWARM ---
    st.markdown("**3. SHAP Summary Beeswarm Plot (500-Row Audit Sample)**")
    st.caption(
        "Each dot is one transaction: right pushes Over-MSRP higher, "
        "left lower; color shows feature value (blue = low, red = high)."
    )

    beeswarm_df, feature_order = build_beeswarm_df(shap_imp, shap_df)

    zero_rule = (
        alt.Chart(pd.DataFrame({"x": [0]}))
        .mark_rule(color="gray", strokeDash=[4, 4])
        .encode(x="x:Q")
    )

    beeswarm_points = (
        alt.Chart(beeswarm_df)
        .mark_circle(size=32, opacity=0.75)
        .encode(
            x=alt.X(
                "SHAP Value:Q",
                title="SHAP Value (Impact on Over-MSRP Prediction)",
            ),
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
            tooltip=[
                "Feature:N",
                "Raw Feature Value:Q",
                alt.Tooltip("SHAP Value:Q", format=".4f"),
            ],
        )
        .properties(height=420)
    )

    st.altair_chart(zero_rule + beeswarm_points, use_container_width=True)

    st.divider()

    s1, s2 = st.columns(2)
    with s1:
        st.markdown("**4. Feature Importance: Proxy vs. Non-Sensitive**")
        imp_tagged = shap_imp.copy()
        imp_tagged["Feature Category"] = imp_tagged["Feature"].apply(
            classify_feature_type
        )
        imp_bar = (
            alt.Chart(imp_tagged)
            .mark_bar()
            .encode(
                x=alt.X(
                    "Mean |SHAP Value|:Q",
                    title="Mean |SHAP Value| (Average Influence)",
                ),
                y=alt.Y("Feature:N", sort="-x", title=None),
                color=alt.Color(
                    "Feature Category:N",
                    scale=alt.Scale(
                        domain=[
                            "Proxy (Indirect Sensitive)",
                            "Non-Sensitive (Operational)",
                        ],
                        range=["#FF7043", "#26A69A"],
                    ),
                ),
                tooltip=[
                    "Feature:N",
                    "Feature Category:N",
                    alt.Tooltip("Mean |SHAP Value|:Q", format=".4f"),
                ],
            )
            .properties(height=340)
        )
        st.altair_chart(imp_bar, use_container_width=True)

    with s2:
        top_features = shap_imp["Feature"].tolist()
        chosen_feat = st.selectbox(
            "Inspect Feature Impact vs. SHAP Value:",
            top_features,
            index=0,
        )
        shap_col = f"shap_{chosen_feat}"

        st.markdown(
            f"**5. SHAP Dependence: {chosen_feat} by Customer Race**"
        )
        st.scatter_chart(
            shap_df,
            x=chosen_feat,
            y=shap_col,
            color="customer_race",
        )
