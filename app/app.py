"""
Streamlit Dashboard for the Early Dropout & Academic Intervention Agent.

Run from the project root:
    streamlit run app/app.py
"""

import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# Ensure project root is on sys.path when launched via `streamlit run app/app.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features import clean_data, load_raw_data
from src.interventions import ACTIONABLE_DRIVERS
from src.train import predict_from_raw


MODELS_DIR = PROJECT_ROOT / "models"


st.set_page_config(page_title="Early Academic Risk & Intervention Agent", layout="wide")


@st.cache_resource
def load_model_and_metrics():
    """Load the saved sklearn Pipeline and metrics JSON once."""
    model = joblib.load(MODELS_DIR / "best_model.joblib")
    with open(MODELS_DIR / "metrics.json", encoding="utf-8") as f:
        metrics = json.load(f)
    return model, metrics


@st.cache_data
def load_dashboard_data():
    """Load raw student attributes, precomputed recommendations, grouped SHAP, and fairness."""
    raw_df = clean_data(load_raw_data(PROJECT_ROOT / "data" / "StudentPerformanceFactors.csv"))
    recs_df = pd.read_csv(MODELS_DIR / "student_recommendations.csv")
    shap_df = pd.read_csv(MODELS_DIR / "grouped_shap_values.csv")
    fairness_df = pd.read_csv(MODELS_DIR / "fairness_oof.csv")

    merged = recs_df.copy()
    for col in ["School_Type", "Learning_Disabilities", "Gender"]:
        merged[col] = raw_df[col].values
    return raw_df, merged, shap_df, fairness_df


def make_risk_gauge(risk_score: float, threshold: float = 0.71) -> go.Figure:
    """Create a simple Plotly gauge chart for a student's risk probability."""
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=round(risk_score * 100, 1),
            number={"suffix": "%"},
            title={"text": "Early Academic Risk Score"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": "#1f2937"},
                "steps": [
                    {"range": [0, 5], "color": "#bbf7d0"},
                    {"range": [5, threshold * 100], "color": "#fde68a"},
                    {"range": [threshold * 100, 100], "color": "#fecaca"},
                ],
                "threshold": {
                    "line": {"color": "#dc2626", "width": 3},
                    "thickness": 0.8,
                    "value": threshold * 100,
                },
            },
        )
    )
    fig.update_layout(height=260, margin=dict(l=20, r=20, t=40, b=10))
    return fig


def make_shap_bar_chart(shap_row: pd.Series) -> go.Figure:
    """Plot the top-8 grouped SHAP drivers for a single student."""
    top = shap_row.reindex(shap_row.abs().sort_values(ascending=False).index[:8]).iloc[::-1]
    labels = [
        f"{col}" if col in ACTIONABLE_DRIVERS else f"{col} (context)"
        for col in top.index
    ]
    colors = ["#dc2626" if v > 0 else "#2563eb" for v in top.values]

    fig = go.Figure(
        go.Bar(
            x=top.values,
            y=labels,
            orientation="h",
            marker_color=colors,
        )
    )
    fig.update_layout(
        title="Grouped SHAP Risk Drivers (+ increases risk, - reduces risk)",
        xaxis_title="Grouped SHAP Contribution",
        height=300,
        margin=dict(l=20, r=20, t=40, b=20),
    )
    return fig


def build_advisor_summary(student_row: pd.Series, raw_row: pd.Series) -> str:
    """Generate a plain-text, template-based advisor summary from drivers and actions."""
    sid = int(student_row["student_id"])
    prob_pct = student_row["risk_score"] * 100
    band = student_row["risk_band"]
    drivers = student_row["top_3_drivers"]
    actions = student_row["recommended_actions"]

    return (
        f"Student #{sid} is classified as **{band} Risk** (predicted risk probability: {prob_pct:.1f}%). "
        f"Key profile indicators: Attendance={int(raw_row['Attendance'])}%, "
        f"Hours_Studied={int(raw_row['Hours_Studied'])}/week, "
        f"Tutoring_Sessions={int(raw_row['Tutoring_Sessions'])}. "
        f"Top grouped SHAP drivers: {drivers}. "
        f"Recommended next steps: {actions}."
    )


def main():
    model, metrics = load_model_and_metrics()
    threshold = float(metrics["chosen_threshold"])
    raw_df, merged_df, shap_df, fairness_df = load_dashboard_data()

    st.title("Early Dropout & Academic Intervention Agent")
    st.info(
        "Risk is a proxy: Exam_Score < 65 as an early academic risk indicator; "
        "no dropout label exists in the dataset."
    )

    # Sidebar filters
    st.sidebar.header("Cohort Filters")
    selected_bands = st.sidebar.multiselect(
        "Risk Band",
        options=["High", "Medium", "Low"],
        default=["High", "Medium", "Low"],
    )
    selected_schools = st.sidebar.multiselect(
        "School Type",
        options=sorted(merged_df["School_Type"].unique().tolist()),
        default=sorted(merged_df["School_Type"].unique().tolist()),
    )
    selected_ld = st.sidebar.multiselect(
        "Learning Disabilities",
        options=sorted(merged_df["Learning_Disabilities"].unique().tolist()),
        default=sorted(merged_df["Learning_Disabilities"].unique().tolist()),
    )

    filtered = merged_df[
        merged_df["risk_band"].isin(selected_bands)
        & merged_df["School_Type"].isin(selected_schools)
        & merged_df["Learning_Disabilities"].isin(selected_ld)
    ].sort_values("risk_score", ascending=False)

    tab_cohort, tab_model = st.tabs(["Student Risk & Interventions", "Model and Fairness"])

    with tab_cohort:
        # KPI cards
        total_n = len(filtered)
        pct_high = (filtered["risk_band"] == "High").mean() * 100 if total_n else 0.0
        pct_med = (filtered["risk_band"] == "Medium").mean() * 100 if total_n else 0.0
        avg_risk = filtered["risk_score"].mean() * 100 if total_n else 0.0

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Students", f"{total_n:,}")
        c2.metric("% High Risk", f"{pct_high:.1f}%")
        c3.metric("% Medium Risk", f"{pct_med:.1f}%")
        c4.metric("Avg Risk Score", f"{avg_risk:.1f}%")

        st.subheader("Prioritised Student Risk List")
        display_cols = ["student_id", "risk_score", "risk_band", "top_3_drivers", "recommended_actions"]
        st.dataframe(filtered[display_cols], use_container_width=True, height=300)

        st.download_button(
            label="Download Filtered Student List (CSV)",
            data=filtered[display_cols].to_csv(index=False).encode("utf-8"),
            file_name="filtered_at_risk_students.csv",
            mime="text/csv",
        )

        if total_n == 0:
            st.warning("No students match the current sidebar filters.")
            return

        # Student detail view
        st.divider()
        st.subheader("Student Detail & Intervention Plan")
        selected_id = st.selectbox(
            "Select Student ID",
            options=filtered["student_id"].tolist(),
            index=0,
        )
        student_row = filtered[filtered["student_id"] == selected_id].iloc[0]
        raw_row = raw_df.iloc[int(selected_id)]
        shap_row = shap_df.iloc[int(selected_id)]

        left, right = st.columns([1, 1.3])
        with left:
            st.plotly_chart(make_risk_gauge(float(student_row["risk_score"]), threshold), use_container_width=True)
            st.markdown(f"**Recommended Actions:** {student_row['recommended_actions']}")
        with right:
            st.plotly_chart(make_shap_bar_chart(shap_row), use_container_width=True)

        st.markdown("**Advisor Summary**")
        st.write(build_advisor_summary(student_row, raw_row))

        # What-if simulator (actionable inputs only)
        st.divider()
        st.subheader("What-If Intervention Simulator (Actionable Inputs Only)")
        w1, w2, w3 = st.columns(3)
        with w1:
            new_att = st.slider("Attendance (%)", 60, 100, int(raw_row["Attendance"]))
            new_hours = st.slider("Hours Studied / Week", 1, 44, int(raw_row["Hours_Studied"]))
        with w2:
            new_tut = st.slider("Tutoring Sessions", 0, 8, int(raw_row["Tutoring_Sessions"]))
            new_mot = st.selectbox(
                "Motivation Level",
                ["Low", "Medium", "High"],
                index=["Low", "Medium", "High"].index(str(raw_row["Motivation_Level"])),
            )
        with w3:
            new_res = st.selectbox(
                "Access to Resources",
                ["Low", "Medium", "High"],
                index=["Low", "Medium", "High"].index(str(raw_row["Access_to_Resources"])),
            )
            new_par = st.selectbox(
                "Parental Involvement",
                ["Low", "Medium", "High"],
                index=["Low", "Medium", "High"].index(str(raw_row["Parental_Involvement"])),
            )

        whatif_df = pd.DataFrame([raw_row.copy()])
        whatif_df["Attendance"] = new_att
        whatif_df["Hours_Studied"] = new_hours
        whatif_df["Tutoring_Sessions"] = new_tut
        whatif_df["Motivation_Level"] = new_mot
        whatif_df["Access_to_Resources"] = new_res
        whatif_df["Parental_Involvement"] = new_par

        after_pred = predict_from_raw(whatif_df, model=model, threshold=threshold).iloc[0]

        b1, b2 = st.columns(2)
        b1.metric("Before (Risk Score / Band)", f"{student_row['risk_score']*100:.1f}% ({student_row['risk_band']})")
        b2.metric(
            "After What-If (Risk Score / Band)",
            f"{after_pred['risk_score']*100:.1f}% ({after_pred['risk_band']})",
            delta=f"{(after_pred['risk_score'] - student_row['risk_score'])*100:+.1f}%",
            delta_color="inverse",
        )

    with tab_model:
        st.subheader("Test Set Performance vs. Trivial Baseline")
        tm = metrics["test_metrics"]
        bl = metrics["trivial_baseline_test"]
        comp_df = pd.DataFrame(
            [
                {
                    "Model": f"{metrics['best_model']} ({metrics['feature_set']}, thr={threshold})",
                    "Recall": round(tm["recall"], 4),
                    "Precision": round(tm["precision"], 4),
                    "F1": round(tm["f1"], 4),
                    "ROC-AUC": round(tm["roc_auc"], 4),
                    "PR-AUC": round(tm["pr_auc"], 4),
                },
                {
                    "Model": "Trivial Baseline (Attendance < 75)",
                    "Recall": round(bl["recall"], 4),
                    "Precision": round(bl["precision"], 4),
                    "F1": round(bl["f1"], 4),
                    "ROC-AUC": None,
                    "PR-AUC": None,
                },
            ]
        )
        st.dataframe(comp_df, use_container_width=True, hide_index=True)

        st.subheader("5-Fold Stratified CV Results (Training Split)")
        cv_df = pd.DataFrame(metrics["cv_results"])
        st.dataframe(cv_df, use_container_width=True, hide_index=True)

        st.subheader("Subgroup Fairness Check (Out-of-Fold Across All 6,607 Students)")
        st.dataframe(fairness_df, use_container_width=True, hide_index=True)
        st.info(
            "Fairness guardrail: Protected and non-actionable attributes "
            "(Gender, Family_Income, School_Type, Distance_from_Home, Parental_Education_Level) "
            "never drive recommended interventions."
        )


if __name__ == "__main__":
    main()
