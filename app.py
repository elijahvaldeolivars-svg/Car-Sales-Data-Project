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
    sub = os.path.join("artifacts", filename)
    if os.path.exists(sub):
        return sub
    stem, ext = os.path.splitext(filename)
    for root, _, files in os.walk("."):
        if ".git" in root:
            continue
        for f in files:
            if f == filename or (
                f.startswith(stem) and f.endswith(ext)
            ):
                return os.path.join(root, f)
    raise FileNotFoundError("Missing " + filename)


@st.cache_data
def load_artifacts():
    with open(resolve_path("audit_summary_metrics.json")) as f:
        metrics = json.load(f)
    race_df = pd.read_csv(resolve_path("fairlearn_by_race.csv"))
    gender_df = pd.read_csv(
        resolve_path("fairlearn_by_gender.csv")
    )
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
            resolve_path("fairlearn_mitigation_summary.json")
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
        mzip = zip_val[:2] + "***" if len(zip_val) >= 2 else "***"
        out = text.replace("<SALE_RECORD_ID>", "SALE-****")
        out = out.replace("<DATE_TIME>", "****-**-**")
        out = out.replace("<US_ZIP_CODE>", mzip)
        out = out.replace("<NRP>", "****")
        out = out.replace(race_val, "****")
        return out

    if operator == "Hash (SHA-256)":
        hs = hashlib.sha256(sale_val.encode()).hexdigest()[:10]
        hz = hashlib.sha256(zip_val.encode()).hexdigest()[:10]
        hr = hashlib.sha256(race_val.encode()).hexdigest()[:10]
        out = text.replace("<SALE_RECORD_ID>", "sha256:" + hs)
        out = out.replace("<DATE_TIME>", "sha256:time")
        out = out.replace("<US_ZIP_CODE>", "sha256:" + hz)
        out = out.replace("<NRP>", "sha256:" + hr)
        out = out.replace(race_val, "sha256:" + hr)
        return out

    return text


def build_beeswarm_df(shap_imp, shap_details):
    feature_order = shap_imp["Feature"].tolist()
    rng = np.random.default_rng(42)
    records = []
    for feat in feature_order:
        scol = "shap_" + feat
        if scol not in shap_details.columns:
            continue
        s_vals = shap_details[scol].astype(float).values
        f_vals = shap_details[feat].astype(float).values
        fmin, fmax = np.nanmin(f_vals), np.nanmax(f_vals)
        if fmax > fmin:
            nvals = (f_vals - fmin) / (fmax - fmin)
        else:
            nvals = np.zeros_like(f_vals)
        hist, edges = np.histogram(s_vals, bins=25)
        bidx = np.clip(
            np.digitize(s_vals, edges) - 1, 0, len(hist) - 1
        )
        spread = (hist[bidx] / hist.max()) * 0.32
        jitter = rng.uniform(-spread, spread)
        for sv, fv, nv, jit in zip(s_vals, f_vals, nvals, jitter):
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


def build_enriched_audit_df(presidio_rows, shap_details):
    df = presidio_rows.copy()
    n = len(df)
    for col in shap_details.columns:
        if col.startswith("shap_"):
            continue
        if col not in df.columns and len(shap_details) >= n:
            df[col] = shap_details[col].iloc[:n].values

    if (
        "final_sale_price" in df.columns
        and "vehicle_msrp" in df.columns
    ):
        df["markup_dollars"] = (
            df["final_sale_price"] - df["vehicle_msrp"]
        )
        df["is_over_msrp"] = (df["markup_dollars"] > 0).astype(
            float
        )
    else:
        df["markup_dollars"] = 0.0
        df["is_over_msrp"] = 0.0

    slice_cols = []

    if "vehicle_category" in df.columns:
        df["Vehicle Category"] = df["vehicle_category"].astype(str)
        slice_cols.append("Vehicle Category")

    if "drivers_license_zip" in df.columns:
        df["ZIP Code"] = df["drivers_license_zip"].astype(str)
        slice_cols.append("ZIP Code")

    if "credit_score" in df.columns:
        df["Credit Score Tier"] = pd.cut(
            df["credit_score"].astype(float),
            bins=[0, 579, 669, 739, 950],
            labels=[
                "Subprime (<580)",
                "Near-Prime (580-669)",
                "Prime (670-739)",
                "Super-Prime (740+)",
            ],
        ).astype(str)
        slice_cols.append("Credit Score Tier")

    if "annual_income" in df.columns:
        df["Income Bracket"] = pd.qcut(
            df["annual_income"].astype(float),
            q=4,
            labels=["Q1 (Lowest)", "Q2", "Q3", "Q4 (Highest)"],
            duplicates="drop",
        ).astype(str)
        slice_cols.append("Income Bracket")

    if "shopping_duration_days" in df.columns:
        df["Shopping Duration"] = pd.cut(
            df["shopping_duration_days"].astype(float),
            bins=[-1, 3, 14, 30, 9999],
            labels=[
                "Impulse (0-3d)",
                "Short (4-14d)",
                "Moderate (15-30d)",
                "Extended (30d+)",
            ],
        ).astype(str)
        slice_cols.append("Shopping Duration")

    if "vehicle_msrp" in df.columns:
        df["Vehicle Price Tier"] = pd.qcut(
            df["vehicle_msrp"].astype(float),
            q=4,
            labels=["Budget", "Mid-Market", "Upper-Mid", "Luxury"],
            duplicates="drop",
        ).astype(str)
        slice_cols.append("Vehicle Price Tier")

    if "touchpoints_count" in df.columns:
        df["Dealer Touchpoints"] = pd.cut(
            df["touchpoints_count"].astype(float),
            bins=[-1, 2, 5, 10, 9999],
            labels=[
                "1-2 Visits",
                "3-5 Visits",
                "6-10 Visits",
                "10+ Visits",
            ],
        ).astype(str)
        slice_cols.append("Dealer Touchpoints")

    skip = {
        "sale_id",
        "anonymized_audit_text",
        "detected_entities",
        "customer_race",
        "customer_gender",
        "ZIP Code",
        "Vehicle Category",
    }
    for c in df.columns:
        if c in skip or c in slice_cols:
            continue
        if df[c].dtype == "object" and 2 <= df[c].nunique() <= 15:
            slice_cols.append(c)

    return df, slice_cols


st.title("🚗 Car Dataset Bias, Privacy & Explainability Audit")
st.caption(
    "Governance audit across 10,000 synthetic vehicle "
    "transactions evaluating PII, fairness, and SHAP."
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
    st.error("Missing or unreadable artifact file: " + str(e))
    st.stop()

enriched_df, nonsens_options = build_enriched_audit_df(
    presidio_rows, shap_details
)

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
    st.subheader(
        "Group Comparison: Sensitive vs. Non-Sensitive Slices"
    )
    st.markdown(
        "Compare Over-MSRP rates and dollar markups across "
        "**Sensitive Keys** and **Non-Sensitive / Proxy** slices."
    )

    sel1, sel2 = st.columns([1, 1.5])
    with sel1:
        slice_category = st.radio(
            "1. Choose Attribute Type:",
            [
                "Sensitive (Protected Keys)",
                "Non-Sensitive & Proxy Features",
            ],
            horizontal=True,
        )

    is_sensitive = slice_category == "Sensitive (Protected Keys)"

    with sel2:
        if is_sensitive:
            group_choice = st.selectbox(
                "2. Select Sensitive Attribute:",
                ["Customer Race", "Customer Gender"],
                index=0,
            )
        else:
            group_choice = st.selectbox(
                "2. Select Non-Sensitive / Proxy Attribute:",
                nonsens_options,
                index=0,
            )

    if is_sensitive:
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
                "**Actual vs. Predicted Over-MSRP ("
                + group_choice
                + ")**"
            )
            rcols = [
                "Actual Over-MSRP Rate",
                "Selection Rate (Predicted Over-MSRP)",
            ]
            st.bar_chart(active_df.set_index(group_col)[rcols])

        with c2:
            st.markdown(
                "**Mean Dollar Markup ($) (" + group_choice + ")**"
            )
            st.bar_chart(
                active_df.set_index(group_col)[
                    ["Mean Dollar Markup ($)"]
                ]
            )

        st.divider()
        st.markdown(
            "**False Positive (FPR) vs. False Negative Rate (FNR)**"
        )
        err1, err2 = st.columns([1.4, 1])
        with err1:
            ecols = [
                c
                for c in [
                    "False Positive Rate",
                    "False Negative Rate",
                ]
                if c in active_df.columns
            ]
            if ecols:
                st.bar_chart(active_df.set_index(group_col)[ecols])

        with err2:
            info_msg = (
                "**Error Rates Guide:**\n"
                "- **FPR:** Falsely flagged Over-MSRP.\n"
                "- **FNR:** Missed Over-MSRP.\n"
                "- **EO Gap:** Max group FPR/TPR gap."
            )
            st.info(info_msg)

        st.markdown(
            "**Detailed Group Metrics (" + group_choice + ")**"
        )
        st.dataframe(
            active_df, use_container_width=True, hide_index=True
        )

    else:
        group_col = group_choice
        clean_ns = enriched_df[
            enriched_df[group_col].notna()
            & (enriched_df[group_col].astype(str) != "nan")
        ].copy()

        summary_ns = (
            clean_ns.groupby(group_col, observed=False)
            .agg(
                Transactions=("is_over_msrp", "count"),
                Actual_Rate=("is_over_msrp", "mean"),
                Mean_Markup=("markup_dollars", "mean"),
                Median_Markup=("markup_dollars", "median"),
            )
            .reset_index()
        )
        summary_ns["Actual Over-MSRP Rate"] = summary_ns[
            "Actual_Rate"
        ]
        summary_ns["Mean Dollar Markup ($)"] = summary_ns[
            "Mean_Markup"
        ].round(2)
        summary_ns["Median Dollar Markup ($)"] = summary_ns[
            "Median_Markup"
        ].round(2)

        rgap = (
            summary_ns["Actual Over-MSRP Rate"].max()
            - summary_ns["Actual Over-MSRP Rate"].min()
        )
        mgap = (
            summary_ns["Mean Dollar Markup ($)"].max()
            - summary_ns["Mean Dollar Markup ($)"].min()
        )

        k1, k2, k3 = st.columns(3)
        k1.metric("Groups Compared", str(len(summary_ns)))
        k2.metric("Over-MSRP Rate Spread", f"{rgap:.1%}")
        k3.metric("Mean Markup Spread", f"${mgap:,.0f}")

        c1, c2 = st.columns(2)
        with c1:
            st.markdown(
                "**Actual Over-MSRP Rate by " + group_choice + "**"
            )
            st.bar_chart(
                summary_ns.set_index(group_col)[
                    ["Actual Over-MSRP Rate"]
                ]
            )

        with c2:
            st.markdown(
                "**Mean Dollar Markup ($) by "
                + group_choice
                + "**"
            )
            st.bar_chart(
                summary_ns.set_index(group_col)[
                    ["Mean Dollar Markup ($)"]
                ]
            )

        if "customer_race" in clean_ns.columns:
            st.markdown(
                "**Racial Share Inside Each "
                + group_choice
                + " Group**"
            )
            comp_df = (
                clean_ns.groupby(
                    [group_col, "customer_race"], observed=False
                )
                .size()
                .reset_index(name="Count")
            )
            cx = alt.X(group_col + ":N", title=group_choice)
            cy = alt.Y(
                "Count:Q",
                stack="normalize",
                axis=alt.Axis(format="%"),
                title="Share of Buyers (%)",
            )
            cc = alt.Color(
                "customer_race:N", title="Customer Race"
            )
            ct = [group_col + ":N", "customer_race:N", "Count:Q"]
            comp_chart = (
                alt.Chart(comp_df)
                .mark_bar()
                .encode(x=cx, y=cy, color=cc, tooltip=ct)
                .properties(height=280)
            )
            st.altair_chart(comp_chart, use_container_width=True)

        show_cols = [
            group_col,
            "Transactions",
            "Actual Over-MSRP Rate",
            "Mean Dollar Markup ($)",
            "Median Dollar Markup ($)",
        ]
        st.markdown(
            "**Detailed Non-Sensitive Breakdown ("
            + group_choice
            + ")**"
        )
        st.dataframe(
            summary_ns[show_cols],
            use_container_width=True,
            hide_index=True,
        )

    st.divider()
    st.subheader(
        "Root Cause: How Proxies Leak Protected Information"
    )
    rc_group = (
        group_col
        if group_col in ["customer_race", "customer_gender"]
        else "customer_race"
    )
    rc_label = (
        "Customer Gender"
        if rc_group == "customer_gender"
        else "Customer Race"
    )

    rc1, rc2 = st.columns(2)
    with rc1:
        st.markdown(
            "**Mechanism A: Geographic Redlining (ZIP Code)**"
        )
        zip_counts = (
            enriched_df.assign(
                ZIP=enriched_df["drivers_license_zip"].astype(str)
            )
            .groupby(["ZIP", rc_group])
            .size()
            .reset_index(name="Transactions")
        )
        zx = alt.X("ZIP:N", title="Driver's License ZIP")
        zy = alt.Y(
            "Transactions:Q",
            stack="normalize",
            axis=alt.Axis(format="%"),
            title="Group Share (%)",
        )
        zc = alt.Color(rc_group + ":N", title=rc_label)
        zt = ["ZIP:N", rc_group + ":N", "Transactions:Q"]
        zip_bar = (
            alt.Chart(zip_counts)
            .mark_bar()
            .encode(x=zx, y=zy, color=zc, tooltip=zt)
            .properties(height=320)
        )
        st.altair_chart(zip_bar, use_container_width=True)

    with rc2:
        st.markdown(
            "**Mechanism B: Financial & Behavioral Proxies**"
        )
        all_proxies = [
            "annual_income",
            "credit_score",
            "shopping_duration_days",
            "touchpoints_count",
            "vehicle_msrp",
        ]
        proxy_cands = [
            c for c in all_proxies if c in shap_details.columns
        ]
        chosen_proxy = st.selectbox(
            "Select Proxy Feature to Compare:",
            proxy_cands,
            index=0,
        )
        bgrp = (
            rc_group
            if rc_group in shap_details.columns
            else "customer_race"
        )
        bx = alt.X(bgrp + ":N", title=rc_label)
        by = alt.Y(
            chosen_proxy + ":Q",
            title=chosen_proxy,
            scale=alt.Scale(zero=False),
        )
        bc = alt.Color(bgrp + ":N", legend=None)
        proxy_box = (
            alt.Chart(shap_details)
            .mark_boxplot(extent="min-max")
            .encode(x=bx, y=by, color=bc)
            .properties(height=280)
        )
        st.altair_chart(proxy_box, use_container_width=True)

# ==================== TAB 2: THRESHOLD OPTIMIZER ====================
with tab2:
    st.subheader(
        "Post-Processing Mitigation with `ThresholdOptimizer`"
    )
    st.markdown(
        "`ThresholdOptimizer` learns group-specific thresholds "
        "to equalize TPR and FPR (`equalized_odds`)."
    )

    if mit_df is None or mit_summary is None:
        st.warning("Mitigation load status: " + str(mit_err))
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
            "Select Metric to Compare Before vs. After:",
            [
                "False Positive Rate",
                "False Negative Rate",
                "True Positive Rate",
                "Selection Rate",
                "Accuracy",
            ],
            index=0,
        )

        mx = alt.X("customer_race:N", title="Customer Race")
        my = alt.Y(
            metric_to_compare + ":Q",
            title=metric_to_compare,
            axis=alt.Axis(format=".0%"),
        )
        mc = alt.Color(
            "Stage:N",
            scale=alt.Scale(range=["#E53935", "#1E88E5"]),
            title="Model Stage",
        )
        mt = [
            "customer_race:N",
            "Stage:N",
            alt.Tooltip(metric_to_compare + ":Q", format=".1%"),
        ]
        comp_chart = (
            alt.Chart(mit_df)
            .mark_bar()
            .encode(
                x=mx,
                y=my,
                color=mc,
                xOffset=alt.XOffset("Stage:N"),
                tooltip=mt,
            )
            .properties(
                height=380,
                title=metric_to_compare + ": Before vs. After",
            )
        )
        st.altair_chart(comp_chart, use_container_width=True)

        st.markdown("**Full Before-and-After Comparison Table**")
        st.dataframe(
            mit_df, use_container_width=True, hide_index=True
        )

# ==================== TAB 3: PRESIDIO ====================
with tab3:
    st.subheader("PII & Quasi-Identifier Detection Audit")
    st.markdown(
        "Presidio scanned structured fields and logs to flag "
        "direct identifiers and geographic/demographic proxies."
    )

    p1, p2 = st.columns([1, 1.3])
    with p1:
        st.markdown("**Column-Level Leakage Summary**")
        st.dataframe(
            presidio_summary,
            use_container_width=True,
            hide_index=True,
        )

    with p2:
        st.markdown(
            "**Mean Price Markup ($) by Driver's License ZIP**"
        )
        zip_sum = (
            presidio_rows.groupby("drivers_license_zip")
            .agg(
                Transactions=("final_sale_price", "count"),
                Avg_MSRP=("vehicle_msrp", "mean"),
                Avg_Sale=("final_sale_price", "mean"),
            )
            .reset_index()
        )
        zip_sum["Avg Markup ($)"] = (
            zip_sum["Avg_Sale"] - zip_sum["Avg_MSRP"]
        )
        zip_sum["drivers_license_zip"] = zip_sum[
            "drivers_license_zip"
        ].astype(str)
        st.bar_chart(
            zip_sum.set_index("drivers_license_zip")[
                ["Avg Markup ($)"]
            ]
        )

    st.divider()
    st.subheader("Interactive Presidio Anonymization Sandbox")
    st.markdown(
        "Switch between Presidio anonymization operators to see "
        "how PII and proxies transform behind the scenes."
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
        all_cats = sorted(
            presidio_rows["vehicle_category"].unique()
        )
        selected_cat = st.multiselect(
            "Filter by Vehicle Category:",
            options=all_cats,
            default=all_cats,
        )

    op_notes = {
        "Replace (<ENTITY_TYPE>)": (
            "**Replace (`<ENTITY_TYPE>`):** Swaps each secret "
            "with its category tag without revealing the value."
        ),
        "Redact ([REDACTED])": (
            "**Redact (`[REDACTED]`):** Blacks out every clue, "
            "leaving zero hints about entity type or length."
        ),
        "Mask (****)": (
            "**Mask (`****`):** Hides characters with stars while "
            "keeping a partial prefix (e.g., `90***`)."
        ),
        "Hash (SHA-256)": (
            "**Hash (`SHA-256`):** Turns values into scrambled "
            "fingerprints so analysts can link repeat buyers."
        ),
    }
    st.info(op_notes[operator_choice])

    filtered_rows = (
        presidio_rows[
            presidio_rows["vehicle_category"].isin(selected_cat)
        ]
        .head(50)
        .copy()
    )

    filtered_rows["Transformed Audit Log"] = filtered_rows.apply(
        lambda r: apply_presidio_operator(r, operator_choice),
        axis=1,
    )

    dcols = [
        "Transformed Audit Log",
        "pii_entity_count",
        "detected_entities",
    ]
    st.dataframe(
        filtered_rows[dcols],
        use_container_width=True,
        hide_index=True,
    )

# ==================== TAB 4: SHAP ====================
with tab4:
    st.subheader(
        "Model Explainability: Sensitive vs. Non-Sensitive Impact"
    )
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

    if avail_sens and shap_cols:
        st.markdown(
            "**1. Sensitive Group Impact (via Proxy SHAP)**"
        )
        sg1, sg2 = st.columns([1, 2])
        with sg1:
            sens_attr = st.radio(
                "Select Sensitive Attribute:",
                avail_sens,
                horizontal=True,
            )
            sens_col = (
                "customer_race"
                if sens_attr == "Customer Race"
                else "customer_gender"
            )
            feat_opts = [
                "All Features Combined (Net SHAP Push)"
            ] + [c.replace("shap_", "") for c in shap_cols]
            sel_driver = st.selectbox(
                "Measure SHAP Push Through:",
                feat_opts,
                index=0,
            )
            st.caption(
                "Positive (+) pushes toward Over-MSRP; "
                "negative (-) pushes toward a fair price."
            )

        with sg2:
            if (
                sel_driver
                == "All Features Combined (Net SHAP Push)"
            ):
                shap_df["Net_SHAP"] = shap_df[shap_cols].sum(
                    axis=1
                )
                ylabel = "Avg Net SHAP Push"
            else:
                shap_df["Net_SHAP"] = shap_df[
                    "shap_" + sel_driver
                ]
                ylabel = "Avg SHAP Push (" + sel_driver + ")"

            grp_shap = (
                shap_df.groupby(sens_col)["Net_SHAP"]
                .mean()
                .reset_index()
            )
            grp_shap["Direction"] = np.where(
                grp_shap["Net_SHAP"] >= 0,
                "Pushes Over-MSRP (+)",
                "Pushes Fair Price (-)",
            )

            sx = alt.X(sens_col + ":N", title=sens_attr)
            sy = alt.Y("Net_SHAP:Q", title=ylabel)
            sc = alt.Color(
                "Direction:N",
                scale=alt.Scale(
                    domain=[
                        "Pushes Over-MSRP (+)",
                        "Pushes Fair Price (-)",
                    ],
                    range=["#E53935", "#1E88E5"],
                ),
            )
            st_tip = [
                sens_col + ":N",
                alt.Tooltip("Net_SHAP:Q", format="+.4f"),
            ]
            sens_bar = (
                alt.Chart(grp_shap)
                .mark_bar()
                .encode(x
