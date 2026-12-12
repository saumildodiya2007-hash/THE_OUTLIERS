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

from src.agent import (
    build_case_queue,
    draft_outreach,
    format_risk_pct,
    has_llm_api_key,
    rewrite_with_llm,
    simulate_interventions,
    sort_case_queue,
)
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


@st.cache_data
def load_case_queue():
    """Build and cache the prioritised High + Medium case queue with simulated plans."""
    model, metrics = load_model_and_metrics()
    raw_df, merged_df, _, _ = load_dashboard_data()
    return build_case_queue(raw_df, merged_df, model=model, threshold=float(metrics["chosen_threshold"]))


def make_simulation_bar_chart(risk_before: float, risk_after: float, plan_label: str) -> go.Figure:
    """Create a compact before/after bar chart for the simulated top-2 intervention plan."""
    fig = go.Figure(
        go.Bar(
            x=["Current Risk", f"After Plan ({plan_label})"],
            y=[round(risk_before * 100, 1), round(risk_after * 100, 1)],
            marker_color=["#dc2626", "#16a34a"],
            text=[format_risk_pct(risk_before), format_risk_pct(risk_after)],
            textposition="auto",
        )
    )
    fig.update_layout(
        title="Simulated Risk Reduction (Top-2 Action Plan)",
        yaxis_title="Risk Score (%)",
        yaxis_range=[0, 105],
        height=260,
        margin=dict(l=20, r=20, t=40, b=20),
    )
    return fig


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

    tab_cohort, tab_agent, tab_model = st.tabs(
        ["Student Risk & Interventions", "Agent Console", "Model and Fairness"]
    )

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
        else:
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
            b1.metric(
                "Before (Risk Score / Band)",
                f"{format_risk_pct(float(student_row['risk_score']))} ({student_row['risk_band']})",
            )
            b2.metric(
                "After What-If (Risk Score / Band)",
                f"{format_risk_pct(float(after_pred['risk_score']))} ({after_pred['risk_band']})",
                delta=f"{(after_pred['risk_score'] - student_row['risk_score'])*100:+.1f}%",
                delta_color="inverse",
            )
            st.caption("Model-estimated impact based on patterns in the data, not a guaranteed outcome.")

    with tab_agent:
        st.subheader("Agent Console")
        st.caption("Human-in-the-loop: advisor approves every action")

        queue_df = load_case_queue()
        intensive_count = int((queue_df["plan_outcome"] == "Needs intensive support").sum())
        quick_win_count = int((queue_df["plan_outcome"] == "Quick win").sum())

        s1, s2, s3 = st.columns(3)
        s1.metric("Total Queued (High + Medium)", f"{len(queue_df):,}")
        s2.metric("Quick Wins", f"{quick_win_count:,}")
        s3.metric("Needs Intensive Support", f"{intensive_count:,}")

        ctrl_sort, ctrl_limit = st.columns([1.2, 1])
        with ctrl_sort:
            sort_mode = st.selectbox(
                "Sort by",
                options=["Quick wins first", "Highest risk", "Needs intensive support"],
                index=0,
                key="agent_sort_mode",
            )
        sorted_queue = sort_case_queue(queue_df, sort_mode)
        max_cases = len(sorted_queue)
        show_options = [n for n in [50, 100, 250, 500] if n < max_cases] + [max_cases]
        with ctrl_limit:
            show_n = st.selectbox(
                "Cases to display",
                options=show_options,
                index=0,
                format_func=lambda x: f"All ({x})" if x == max_cases else f"Top {x}",
                key="agent_queue_limit",
            )

        queue_view = sorted_queue.head(show_n)

        st.caption(
            "Quick win = the plan brings the student below the High cutoff (71%) "
            "or the Medium cutoff (5%) in the model's estimate."
        )
        q_cols = [
            "priority_rank",
            "student_id",
            "risk_band",
            "risk_display",
            "top_3_drivers",
            "best_plan",
            "plan_outcome",
        ]
        st.dataframe(
            queue_view[q_cols].rename(columns={"risk_display": "risk"}),
            use_container_width=True,
            height=280,
            hide_index=True,
        )

        st.divider()
        sel_col, aud_col = st.columns([1, 1])
        with sel_col:
            case_id = st.selectbox(
                "Select Case Student ID",
                options=queue_view["student_id"].tolist(),
                index=0,
                key="agent_case_select",
            )
        with aud_col:
            audience = st.selectbox(
                "Outreach Audience",
                options=["mentor", "student", "parent"],
                index=0,
                key="agent_audience_select",
            )

        case_row = sorted_queue[sorted_queue["student_id"] == case_id].iloc[0]
        case_raw = raw_df.iloc[int(case_id)]
        sims = simulate_interventions(case_raw, model=model, threshold=threshold)

        sim_left, sim_right = st.columns([1, 1.2])
        with sim_left:
            st.plotly_chart(
                make_simulation_bar_chart(
                    float(case_row["risk_before"]),
                    float(case_row["risk_after"]),
                    str(case_row["plan_actions"]),
                ),
                use_container_width=True,
            )
        with sim_right:
            st.markdown(f"**Top-2 Plan:** {case_row['plan_actions']}")
            st.markdown(f"**Risk:** {case_row['risk_before_pct']} -> {case_row['risk_after_pct']}")
            st.markdown(f"**Plan Outcome:** {case_row['plan_outcome']}")
            st.markdown(f"**Simulated Changes:** {case_row['plan_changes']}")
            if sims:
                sim_table = pd.DataFrame(sims)[["action", "change", "risk_before", "risk_after", "risk_drop"]].copy()
                sim_table["risk_before"] = sim_table["risk_before"].apply(format_risk_pct)
                sim_table["risk_after"] = sim_table["risk_after"].apply(format_risk_pct)
                sim_table["risk_drop"] = sim_table["risk_drop"].round(2)
                st.dataframe(sim_table, use_container_width=True, hide_index=True)
            else:
                st.info("No risky actionable levers found for single-step simulation.")
        st.caption("Model-estimated impact based on patterns in the data, not a guaranteed outcome.")

        st.divider()
        st.markdown("**Drafted Outreach Message**")
        msg_key = f"draft_{case_id}_{audience}"
        if msg_key not in st.session_state:
            st.session_state[msg_key] = draft_outreach(case_row, audience=audience, raw_row=case_raw)

        draft_text = st.text_area(
            "Message (editable before approval)",
            value=st.session_state[msg_key],
            height=130,
            key=f"textarea_{msg_key}",
        )
        st.session_state[msg_key] = draft_text

        key_available = has_llm_api_key()
        btn1, btn2 = st.columns(2)
        with btn1:
            if st.button(
                "Improve wording with AI",
                disabled=not key_available,
                help="Requires OPENAI_API_KEY or GEMINI_API_KEY in st.secrets or env" if not key_available else None,
            ):
                st.session_state[msg_key] = rewrite_with_llm(draft_text)
                st.rerun()
        with btn2:
            if "approved_cases" not in st.session_state:
                st.session_state["approved_cases"] = []
            if st.button("Approve plan"):
                approved_entry = {
                    "priority_rank": int(case_row["priority_rank"]),
                    "student_id": int(case_id),
                    "risk_band": str(case_row["risk_band"]),
                    "risk_before": float(case_row["risk_before"]),
                    "risk_after": float(case_row["risk_after"]),
                    "log_odds": float(case_row["log_odds"]),
                    "log_odds_after": float(case_row["log_odds_after"]),
                    "log_odds_drop": float(case_row["log_odds_drop"]),
                    "plan_actions": str(case_row["plan_actions"]),
                    "plan_outcome": str(case_row["plan_outcome"]),
                    "audience": audience,
                    "outreach_message": draft_text,
                }
                existing = [c for c in st.session_state["approved_cases"] if c["student_id"] != int(case_id)]
                existing.append(approved_entry)
                st.session_state["approved_cases"] = existing
                st.success(f"Approved plan for Student #{int(case_id)}.")

        if st.session_state.get("approved_cases"):
            st.markdown("**Approved Cases**")
            approved_df = pd.DataFrame(st.session_state["approved_cases"])
            approved_view_cols = [
                "priority_rank",
                "student_id",
                "risk_band",
                "risk_before",
                "risk_after",
                "plan_actions",
                "plan_outcome",
                "audience",
                "outreach_message",
            ]
            st.dataframe(approved_df[approved_view_cols], use_container_width=True, hide_index=True)
            st.download_button(
                label="Download Approved Cases (CSV)",
                data=approved_df.to_csv(index=False).encode("utf-8"),
                file_name="approved_intervention_cases.csv",
                mime="text/csv",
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
