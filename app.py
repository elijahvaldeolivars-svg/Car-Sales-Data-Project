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


def build_enriched_audit_df(presidio_rows, shap_details):
    df = presidio_rows.copy()
    for col in [
        "credit_score",
        "annual_income",
        "shopping_duration_days",
        "touchpoints_count",
        "vehicle_msrp",
        "customer_race",
        "customer_gender",
    ]:
        if col not in df.columns and col in shap_details.columns:
            if len(shap_details) >= len(df):
                df[col] = shap_details[col].iloc[: len(df)].values

    if (
        "final_sale_price" in df.columns
        and "vehicle_msrp" in df.columns
    ):
        df["markup_dollars"] = (
            df["final_sale_price"] - df["vehicle_msrp"]
        )
        df["is_over_msrp"] = (df["markup_dollars"] > 0).astype(float)
    else:
        df["markup_dollars"] = 0.0
        df["is_over_msrp"] = 0.0

    if "drivers_license_zip" in df.columns:
        df["ZIP Code"] = df["drivers_license_zip"].astype(str)

    if "vehicle_category" in df.columns:
        df["Vehicle Category"] = df["vehicle_category"].astype(str)

    if "credit_score" in df.columns:
        df["Credit Score Tier"] = pd.cut(
            df["credit_score"],
            bins=[0, 579, 669, 739, 900],
            labels=[
                "Subprime (<580)",
                "Near-Prime (580-669)",
                "Prime (670-739)",
                "Super-Prime (740+)",
            ],
        ).astype(str)

    if "annual_income" in df.columns:
        df["Income Bracket"] = pd.qcut(
            df["annual_income"],
            q=4,
            labels=["Q1 (Lowest)", "Q2", "Q3", "Q4 (Highest)"],
            duplicates="drop",
        ).astype(str)

    if "shopping_duration_days" in df.columns:
        df["Shopping Duration"] = pd.cut(
            df["shopping_duration_days"],
            bins=[-1, 3, 14, 30, 999],
            labels=[
                "Impulse (0-3d)",
                "Short (4-14d)",
                "Moderate (15-30d)",
                "Extended (30d+)",
            ],
        ).astype(str)

    if "vehicle_msrp" in df.columns:
        df["Vehicle Price Tier"] = pd.qcut(
            df["vehicle_msrp"],
            q=4,
            labels=["Budget", "Mid-Market", "Upper-Mid", "Luxury"],
            duplicates="drop",
        ).astype(str)

    if "touchpoints_count" in df.columns:
        df["Dealer Touchpoints"] = pd.cut(
            df["touchpoints_count"],
            bins=[-1, 2, 5, 10, 999],
            labels=[
                "1-2 Visits",
                "3-5 Visits",
                "6-10 Visits",
                "10+ Visits",
            ],
        ).astype(str)

    return df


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

enriched_df = build_enriched_audit_df(presidio_rows, shap_details)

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
    st.subheader("Group Comparison: Sensitive vs. Non-Sensitive Slices")
    st.markdown(
        "Compare Over-MSRP rates, dollar markups, and error rates "
        "across **Sensitive Attributes** (Race, Gender) and every "
        "**Non-Sensitive / Proxy Attribute** in the dataset."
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

    with sel2:
        if slice_category == "Sensitive (Protected Keys)":
            group_choice = st.selectbox(
                "2. Select Sensitive Attribute:",
                ["Customer Race", "Customer Gender"],
                index=0,
            )
        else:
            nonsens_options = [
                c
                for c in [
                    "Vehicle Category",
                    "Credit Score Tier",
                    "Income Bracket",
                    "Shopping Duration",
                    "Vehicle Price Tier",
                    "Dealer Touchpoints",
                    "ZIP Code",
                ]
                if c in enriched_df.columns
            ]
            group_choice = st.selectbox(
                "2. Select Non-Sensitive / Proxy Attribute:",
                nonsens_options,
                index=0,
            )

    is_sensitive = slice_category == "Sensitive (Protected Keys)"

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
                f"**Actual vs. Predicted Over-MSRP by {group_choice}**"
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
         info_msg = (
             "**Error Rates Guide:**\n"
             "- **FPR:** Falsely flagged Over-MSRP.\n"
             "- **FNR:** Missed Over-MSRP.\n"
             "- **EO Gap:** Max group FPR/TPR gap."
         )
         st.info(info_msg)
