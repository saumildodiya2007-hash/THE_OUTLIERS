"""
Streamlit Dashboard for the Early Dropout & Academic Intervention Agent.

Run from the project root:
    streamlit run app/app.py
"""

import json
import re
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
from src.chat_agent import EXAMPLE_QUESTIONS, ask_agent
from src.features import clean_data, load_raw_data
from src.interventions import ACTIONABLE_DRIVERS
from src.train import predict_from_raw


MODELS_DIR = PROJECT_ROOT / "models"

# Shared risk & theme colour constants (defined once)
COLOR_HIGH = "#EF4444"
COLOR_MEDIUM = "#F59E0B"
COLOR_LOW = "#22C55E"
COLOR_MUTED = "#9CA3AF"
COLOR_ACCENT = "#06B6D4"
COLOR_SURFACE = "#111827"
COLOR_BORDER = "#1F2937"

SYSTEM_FONT = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif"

DISPLAY_NAMES = {
    "priority_rank": "Priority",
    "student_id": "Student",
    "risk_band": "Risk level",
    "risk_score": "Risk",
    "top_3_drivers": "Main factors",
    "best_plan": "Suggested plan",
    "plan_outcome": "Expected result",
    "recommended_actions": "Recommended actions",
    "plan_actions": "Suggested plan",
    "risk_before": "Risk before",
    "risk_after": "Risk after",
    "risk_drop": "Risk drop",
    "action": "Action",
    "change": "Change",
    "audience": "Audience",
    "outreach_message": "Outreach message",
    "attribute": "Attribute",
    "subgroup": "Subgroup",
    "count": "Count",
    "recall": "Recall",
    "precision": "Precision",
    "flag_rate": "Flag rate",
    "missed_fn": "Missed (FN)",
    "Hours_Studied": "Study hours",
    "Attendance": "Attendance",
    "Previous_Scores": "Previous scores",
    "Access_to_Resources": "Access to resources",
    "Learning_Disabilities": "Learning disability",
    "Tutoring_Sessions": "Tutoring sessions",
    "Parental_Involvement": "Parental involvement",
    "Motivation_Level": "Motivation",
    "Sleep_Hours": "Sleep hours",
    "Internet_Access": "Internet access",
    "Family_Income": "Family income",
    "Teacher_Quality": "Teacher quality",
    "School_Type": "School type",
    "Peer_Influence": "Peer influence",
    "Physical_Activity": "Physical activity",
    "Extracurricular_Activities": "Extracurricular activities",
    "Parental_Education_Level": "Parental education",
    "Distance_from_Home": "Distance from home",
    "Gender": "Gender",
}

OUTCOME_DISPLAY = {
    "Quick win": "Likely to improve",
    "Needs intensive support": "Needs intensive support",
}

SORT_DISPLAY = {
    "Quick wins first": "Likely to improve first",
    "Highest risk": "Highest risk",
    "Needs intensive support": "Needs intensive support",
}

ACTION_REASONS = {
    "Attendance counselling / mentor": "Attendance is below the 80% target threshold.",
    "Study-skills coaching": "Weekly study hours are below the cohort median (20 hrs).",
    "Assign tutoring": "No tutoring sessions recorded this term.",
    "Library, device or data support": "Low resource access or missing home internet.",
    "Counselling / peer mentoring": "Reported motivation level is Low.",
    "Parent-teacher meeting": "Reported parental involvement is Low.",
    "Special-education support": "Learning disability support flag is active.",
    "Wellbeing / sleep hygiene guidance": "Sleep hours are below 6 hrs/night.",
    "No intervention needed, routine monitoring": "Risk score is below the intervention threshold.",
    "No specific risky input flagged; advisor check-in": "Elevated score without a single risky threshold flag.",
}


def pretty(name: str) -> str:
    """Map raw column or feature names to clean human-readable display labels."""
    return DISPLAY_NAMES.get(name, name.replace("_", " ").capitalize())


def parse_drivers_text(drivers_str: str) -> list[dict]:
    """Parse raw grouped-SHAP driver strings without altering the underlying data."""
    parsed = []
    for item in str(drivers_str).split("|"):
        token = item.strip()
        if not token:
            continue
        match = re.match(
            r"^([A-Za-z_]+)\s*\(([+-]?\d+(?:\.\d+)?)(,\s*context,\s*not actionable)?\)$",
            token,
        )
        if match:
            col = match.group(1)
            val = float(match.group(2))
            is_context = bool(match.group(3))
            parsed.append(
                {
                    "raw": col,
                    "label": pretty(col),
                    "value": val,
                    "is_context": is_context,
                }
            )
        else:
            parsed.append({"raw": token, "label": pretty(token), "value": 0.0, "is_context": False})
    return parsed


def format_drivers_for_table(drivers_str: str) -> str:
    """Render top-3 drivers cleanly without raw SHAP numbers for table cells."""
    parts = []
    for drv in parse_drivers_text(drivers_str):
        if drv["is_context"]:
            parts.append(f"{drv['label']} (context only)")
        else:
            direction = "raises risk" if drv["value"] >= 0 else "lowers risk"
            parts.append(f"{drv['label']} ({direction})")
    return ", ".join(parts)


st.set_page_config(
    page_title="Early Academic Risk & Intervention Agent",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def inject_custom_css() -> None:
    """Inject a compact dark-theme CSS layer using the system font stack."""
    st.markdown(
        f"""
        <style>
        html, body, .stApp {{
            font-family: {SYSTEM_FONT};
        }}
        #MainMenu, footer {{ visibility: hidden; }}
        header[data-testid="stHeader"] {{
            background: transparent;
        }}
        .block-container, [data-testid="stMainBlockContainer"] {{
            padding-top: 4rem !important;
            padding-bottom: 1.5rem;
            max-width: 1280px;
        }}
        .hero-title {{
            font-size: 2.0rem;
            font-weight: 700;
            margin-bottom: 0.15rem;
            color: #F9FAFB;
            letter-spacing: -0.02em;
        }}
        .hero-subtitle {{
            font-size: 1.02rem;
            font-weight: 500;
            color: {COLOR_ACCENT};
            margin-bottom: 0.25rem;
        }}
        .proxy-note {{
            font-size: 0.82rem;
            color: {COLOR_MUTED};
            margin-bottom: 1.0rem;
        }}
        [data-testid="stMetric"] {{
            background-color: {COLOR_SURFACE};
            border: 1px solid {COLOR_BORDER};
            border-radius: 12px;
            padding: 0.85rem 1rem;
            box-shadow: 0 4px 12px rgba(0, 0, 0, 0.25);
        }}
        [data-testid="stMetricValue"] {{
            font-size: 1.75rem;
            font-weight: 700;
        }}
        .ui-card {{
            background-color: {COLOR_SURFACE};
            border: 1px solid {COLOR_BORDER};
            border-radius: 12px;
            padding: 0.9rem 1.05rem;
            margin-bottom: 0.65rem;
            box-shadow: 0 4px 12px rgba(0, 0, 0, 0.22);
        }}
        .badge {{
            display: inline-block;
            padding: 0.2rem 0.65rem;
            border-radius: 999px;
            font-size: 0.8rem;
            font-weight: 600;
        }}
        .driver-row {{
            padding: 0.35rem 0;
            border-bottom: 1px solid {COLOR_BORDER};
        }}
        .driver-bar-track {{
            width: 100%;
            height: 6px;
            background: rgba(255, 255, 255, 0.08);
            border-radius: 4px;
            margin-top: 4px;
            overflow: hidden;
        }}
        div.stButton > button[kind="primary"] {{
            background-color: {COLOR_ACCENT};
            color: #06131A;
            border: none;
            border-radius: 10px;
            font-weight: 600;
        }}
        div.stButton > button, div.stDownloadButton > button {{
            border-radius: 10px;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def style_plotly_fig(fig: go.Figure, height: int = 260) -> go.Figure:
    """Apply consistent dark transparent styling, no gridlines, and tight margins."""
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#E5E7EB", family=SYSTEM_FONT, size=12),
        height=height,
        margin=dict(l=14, r=14, t=36, b=14),
    )
    fig.update_xaxes(showgrid=False, zeroline=False)
    fig.update_yaxes(showgrid=False, zeroline=False)
    return fig


def _band_color(band: str) -> str:
    """Return the shared hex colour for High / Medium / Low risk bands."""
    return {"High": COLOR_HIGH, "Medium": COLOR_MEDIUM, "Low": COLOR_LOW}.get(band, COLOR_MUTED)


def _band_pill(band: str) -> str:
    """Return a coloured HTML pill badge for a risk level."""
    color = _band_color(band)
    return (
        f'<span class="badge" style="background:{color}22; color:{color}; '
        f'border:1px solid {color}66;">{band}</span>'
    )


def _style_band_cell(val: str) -> str:
    """Apply plain risk text colour to Risk level table cells."""
    color = _band_color(str(val))
    return f"color: {color}; font-weight: 600;"


def _style_outcome_cell(val: str) -> str:
    """Apply plain risk text colour to Expected result table cells."""
    if str(val) == "Likely to improve":
        return f"color: {COLOR_LOW}; font-weight: 600;"
    if str(val) == "Needs intensive support":
        return f"color: {COLOR_HIGH}; font-weight: 600;"
    return ""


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


def make_risk_gauge(risk_score: float, threshold: float = 0.71) -> go.Figure:
    """Create a dark-themed Plotly gauge chart using the shared risk colour constants."""
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=round(risk_score * 100, 1),
            number={"suffix": "%", "font": {"size": 36, "color": "#F9FAFB"}},
            title={"text": "Early Academic Risk Score", "font": {"size": 14, "color": COLOR_MUTED}},
            gauge={
                "axis": {"range": [0, 100], "tickcolor": COLOR_MUTED},
                "bar": {"color": COLOR_ACCENT},
                "bgcolor": "rgba(255,255,255,0.03)",
                "steps": [
                    {"range": [0, 5], "color": "rgba(34, 197, 94, 0.25)"},
                    {"range": [5, threshold * 100], "color": "rgba(245, 158, 11, 0.25)"},
                    {"range": [threshold * 100, 100], "color": "rgba(239, 68, 68, 0.28)"},
                ],
                "threshold": {
                    "line": {"color": COLOR_HIGH, "width": 3},
                    "thickness": 0.8,
                    "value": threshold * 100,
                },
            },
        )
    )
    return style_plotly_fig(fig, height=270)


def make_shap_bar_chart(shap_row: pd.Series) -> go.Figure:
    """Plot top-8 grouped SHAP drivers with readable names and no raw SHAP numbers."""
    top = shap_row.reindex(shap_row.abs().sort_values(ascending=False).index[:8]).iloc[::-1]
    labels = [
        pretty(col) if col in ACTIONABLE_DRIVERS else f"{pretty(col)} (context only)"
        for col in top.index
    ]
    colors = [COLOR_HIGH if v > 0 else COLOR_LOW for v in top.values]

    fig = go.Figure(
        go.Bar(
            x=top.values,
            y=labels,
            orientation="h",
            marker_color=colors,
            hovertemplate="%{y}<extra></extra>",
        )
    )
    fig.update_layout(
        title="Main Factors (Red = raises risk, Green = lowers risk)",
        xaxis_title="Relative Impact on Risk",
    )
    styled = style_plotly_fig(fig, height=280)
    styled.update_xaxes(showticklabels=False)
    return styled


def make_simulation_bar_chart(risk_before: float, risk_after: float, plan_label: str) -> go.Figure:
    """Create a compact before/after bar chart for the simulated top-2 intervention plan."""
    after_color = COLOR_LOW if risk_after < 0.05 else (COLOR_MEDIUM if risk_after < 0.71 else COLOR_HIGH)
    fig = go.Figure(
        go.Bar(
            x=["Current Risk", f"After Plan ({plan_label})"],
            y=[round(risk_before * 100, 1), round(risk_after * 100, 1)],
            marker_color=[COLOR_HIGH, after_color],
            text=[format_risk_pct(risk_before), format_risk_pct(risk_after)],
            textposition="auto",
        )
    )
    fig.update_layout(
        title="Simulated Risk Reduction",
        yaxis_title="Risk (%)",
        yaxis_range=[0, 108],
    )
    return style_plotly_fig(fig, height=240)


def build_advisor_summary(student_row: pd.Series, raw_row: pd.Series) -> str:
    """Generate a plain-text, template-based advisor summary from drivers and actions."""
    sid = int(student_row["student_id"])
    prob_pct = student_row["risk_score"] * 100
    band = student_row["risk_band"]
    drivers = format_drivers_for_table(str(student_row["top_3_drivers"]))
    actions = student_row["recommended_actions"]

    return (
        f"Student #{sid} is classified as **{band}** risk (predicted risk: {prob_pct:.1f}%). "
        f"Key profile indicators: {pretty('Attendance')}={int(raw_row['Attendance'])}%, "
        f"{pretty('Hours_Studied')}={int(raw_row['Hours_Studied'])}/week, "
        f"{pretty('Tutoring_Sessions')}={int(raw_row['Tutoring_Sessions'])}. "
        f"Main factors: {drivers}. "
        f"Recommended actions: {actions}."
    )


def _render_driver_and_action_cards(student_row: pd.Series) -> None:
    """Render top-3 drivers (with relative bar, no raw numbers) and clean action cards."""
    parsed = parse_drivers_text(str(student_row["top_3_drivers"]))
    max_abs = max((abs(d["value"]) for d in parsed), default=1.0) or 1.0

    st.markdown(f"**{pretty('top_3_drivers')}**")
    rows_html = []
    for drv in parsed:
        if drv["is_context"]:
            rows_html.append(
                f'<div class="driver-row" style="color:{COLOR_MUTED}; font-size:0.88rem;">'
                f'<span>{drv["label"]}</span>'
                f'<span style="float:right; font-size:0.8rem;">context only</span>'
                f'</div>'
            )
        else:
            direction = "raises risk" if drv["value"] >= 0 else "lowers risk"
            bar_color = COLOR_HIGH if drv["value"] >= 0 else COLOR_LOW
            pct_width = max(12, int(round(abs(drv["value"]) / max_abs * 100)))
            rows_html.append(
                f'<div class="driver-row">'
                f'<div style="display:flex; justify-content:space-between; font-size:0.9rem;">'
                f'<span style="color:#F3F4F6; font-weight:500;">{drv["label"]}</span>'
                f'<span style="color:{bar_color}; font-size:0.82rem; font-weight:600;">{direction}</span>'
                f'</div>'
                f'<div class="driver-bar-track">'
                f'<div style="width:{pct_width}%; height:100%; background:{bar_color}; border-radius:4px;"></div>'
                f'</div>'
                f'</div>'
            )
    st.markdown(f'<div class="ui-card">{"".join(rows_html)}</div>', unsafe_allow_html=True)

    st.markdown(f"**{pretty('recommended_actions')}**")
    actions = [a.strip() for a in str(student_row["recommended_actions"]).split("|") if a.strip()]
    for act in actions:
        reason = ACTION_REASONS.get(act, "Triggered by top actionable risk factor.")
        st.markdown(
            f'<div class="ui-card" style="padding:0.65rem 0.9rem; margin-bottom:0.45rem; border-left:3px solid {COLOR_ACCENT};">'
            f'<div style="font-weight:600; font-size:0.94rem;">{act}</div>'
            f'<div style="font-size:0.82rem; color:{COLOR_MUTED};">{reason}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )


def main():
    inject_custom_css()
    model, metrics = load_model_and_metrics()
    threshold = float(metrics["chosen_threshold"])
    raw_df, merged_df, shap_df, fairness_df = load_dashboard_data()

    # Hero Header
    st.markdown('<div class="hero-title">Early Academic Risk & Intervention Agent</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-subtitle">Predict. Explain. Plan. Advisor approves.</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="proxy-note">Proxy target: Exam_Score &lt; 65 as an early academic risk indicator; '
        'no dropout label exists in the dataset.</div>',
        unsafe_allow_html=True,
    )

    # Sidebar filters (collapsed by default)
    st.sidebar.header("Cohort Filters")
    selected_bands = st.sidebar.multiselect(
        pretty("risk_band"),
        options=["High", "Medium", "Low"],
        default=["High", "Medium", "Low"],
    )
    selected_schools = st.sidebar.multiselect(
        pretty("School_Type"),
        options=sorted(merged_df["School_Type"].unique().tolist()),
        default=sorted(merged_df["School_Type"].unique().tolist()),
    )
    selected_ld = st.sidebar.multiselect(
        pretty("Learning_Disabilities"),
        options=sorted(merged_df["Learning_Disabilities"].unique().tolist()),
        default=sorted(merged_df["Learning_Disabilities"].unique().tolist()),
    )

    filtered = merged_df[
        merged_df["risk_band"].isin(selected_bands)
        & merged_df["School_Type"].isin(selected_schools)
        & merged_df["Learning_Disabilities"].isin(selected_ld)
    ].sort_values("risk_score", ascending=False)

    # 4 Top KPI Cards
    total_n = len(filtered)
    pct_high = (filtered["risk_band"] == "High").mean() * 100 if total_n else 0.0
    pct_med = (filtered["risk_band"] == "Medium").mean() * 100 if total_n else 0.0
    avg_risk = filtered["risk_score"].mean() * 100 if total_n else 0.0

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Students", f"{total_n:,}")
    k2.metric("High Risk %", f"{pct_high:.1f}%")
    k3.metric("Medium Risk %", f"{pct_med:.1f}%")
    k4.metric("Avg Risk Score", f"{avg_risk:.1f}%")

    tab_students, tab_detail, tab_agent, tab_model, tab_chat = st.tabs(
        ["Students", "Student Detail & What-If", "Agent Console", "Model & Fairness", "Ask the Agent"]
    )

    # ------------------------------------------------------------------
    # TAB 1: STUDENTS
    # ------------------------------------------------------------------
    with tab_students:
        display_cols = ["student_id", "risk_score", "risk_band", "top_3_drivers", "recommended_actions"]
        table_df = filtered[display_cols].copy()
        table_df["top_3_drivers"] = table_df["top_3_drivers"].apply(format_drivers_for_table)

        st.dataframe(
            table_df.style.map(_style_band_cell, subset=["risk_band"]),
            use_container_width=True,
            height=380,
            hide_index=True,
            column_config={
                "student_id": st.column_config.NumberColumn(pretty("student_id"), format="%d"),
                "risk_score": st.column_config.ProgressColumn(
                    pretty("risk_score"),
                    min_value=0.0,
                    max_value=1.0,
                    format="%.2f",
                ),
                "risk_band": st.column_config.TextColumn(pretty("risk_band")),
                "top_3_drivers": st.column_config.TextColumn(pretty("top_3_drivers")),
                "recommended_actions": st.column_config.TextColumn(pretty("recommended_actions")),
            },
        )

        st.download_button(
            label="Download Filtered List (CSV)",
            data=filtered[display_cols].to_csv(index=False).encode("utf-8"),
            file_name="filtered_at_risk_students.csv",
            mime="text/csv",
            type="secondary",
        )

    # ------------------------------------------------------------------
    # TAB 2: STUDENT DETAIL & WHAT-IF
    # ------------------------------------------------------------------
    with tab_detail:
        if total_n == 0:
            st.warning("No students match the current sidebar filters.")
        else:
            selected_id = st.selectbox(
                f"Select {pretty('student_id')}",
                options=filtered["student_id"].tolist(),
                index=0,
            )
            student_row = filtered[filtered["student_id"] == selected_id].iloc[0]
            raw_row = raw_df.iloc[int(selected_id)]
            shap_row = shap_df.iloc[int(selected_id)]

            left, right = st.columns([1, 1.3])
            with left:
                st.plotly_chart(make_risk_gauge(float(student_row["risk_score"]), threshold), use_container_width=True)
                st.markdown(
                    f'<div style="text-align:center; margin-top:-0.5rem;">{_band_pill(str(student_row["risk_band"]))}</div>',
                    unsafe_allow_html=True,
                )
            with right:
                _render_driver_and_action_cards(student_row)
                with st.expander("Advisor Summary", expanded=False):
                    st.write(build_advisor_summary(student_row, raw_row))

            with st.expander("Main Factors Chart", expanded=False):
                st.plotly_chart(make_shap_bar_chart(shap_row), use_container_width=True)

            st.divider()
            st.subheader("What-If Simulator")
            wf_left, wf_right = st.columns([1.35, 1])
            with wf_left:
                w1, w2 = st.columns(2)
                with w1:
                    new_att = st.slider(f"{pretty('Attendance')} (%)", 60, 100, int(raw_row["Attendance"]))
                    new_hours = st.slider(f"{pretty('Hours_Studied')} / week", 1, 44, int(raw_row["Hours_Studied"]))
                    new_tut = st.slider(pretty("Tutoring_Sessions"), 0, 8, int(raw_row["Tutoring_Sessions"]))
                with w2:
                    new_mot = st.selectbox(
                        pretty("Motivation_Level"),
                        ["Low", "Medium", "High"],
                        index=["Low", "Medium", "High"].index(str(raw_row["Motivation_Level"])),
                    )
                    new_res = st.selectbox(
                        pretty("Access_to_Resources"),
                        ["Low", "Medium", "High"],
                        index=["Low", "Medium", "High"].index(str(raw_row["Access_to_Resources"])),
                    )
                    new_par = st.selectbox(
                        pretty("Parental_Involvement"),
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

            before_prob = float(student_row["risk_score"])
            after_prob = float(after_pred["risk_score"])
            delta_pp = (after_prob - before_prob) * 100
            delta_color = COLOR_LOW if delta_pp < -0.05 else (COLOR_HIGH if delta_pp > 0.05 else COLOR_MUTED)

            with wf_right:
                st.markdown(
                    f"""
                    <div class="ui-card" style="text-align:center; padding:1.25rem 1rem;">
                        <div style="font-size:0.85rem; color:{COLOR_MUTED}; margin-bottom:0.4rem;">Before &rarr; After</div>
                        <div style="font-size:2.05rem; font-weight:700; color:#F9FAFB;">
                            {format_risk_pct(before_prob)} &rarr;
                            <span style="color:{delta_color};">{format_risk_pct(after_prob)}</span>
                        </div>
                        <div style="font-size:0.95rem; font-weight:600; color:{delta_color}; margin-top:0.3rem;">
                            {delta_pp:+.1f} pp &middot; {student_row['risk_band']} &rarr; {after_pred['risk_band']}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                st.caption("Model-estimated impact, not a guaranteed outcome.")

    # ------------------------------------------------------------------
    # TAB 3: AGENT CONSOLE
    # ------------------------------------------------------------------
    with tab_agent:
        st.markdown(
            f'<span class="badge" style="background:{COLOR_ACCENT}22; color:{COLOR_ACCENT}; '
            f'border:1px solid {COLOR_ACCENT}66; margin-bottom:0.6rem;">'
            f'Human-in-the-loop: advisor approves every action</span>',
            unsafe_allow_html=True,
        )

        queue_df = load_case_queue()
        quick_win_count = int((queue_df["plan_outcome"] == "Quick win").sum())
        intensive_count = int((queue_df["plan_outcome"] == "Needs intensive support").sum())

        top1, top2, top3, top4 = st.columns([1, 1, 1.3, 0.9])
        with top1:
            st.markdown(
                f'<div class="ui-card" style="border-left:4px solid {COLOR_LOW};">'
                f'<div style="font-size:0.8rem; color:{COLOR_MUTED};">Likely to improve</div>'
                f'<div style="font-size:1.6rem; font-weight:700; color:{COLOR_LOW};">{quick_win_count:,}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )
        with top2:
            st.markdown(
                f'<div class="ui-card" style="border-left:4px solid {COLOR_HIGH};">'
                f'<div style="font-size:0.8rem; color:{COLOR_MUTED};">Needs intensive support</div>'
                f'<div style="font-size:1.6rem; font-weight:700; color:{COLOR_HIGH};">{intensive_count:,}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )
        with top3:
            sort_mode = st.selectbox(
                "Sort by",
                options=["Quick wins first", "Highest risk", "Needs intensive support"],
                index=0,
                format_func=lambda m: SORT_DISPLAY.get(m, m),
                key="agent_sort_mode",
            )
        sorted_queue = sort_case_queue(queue_df, sort_mode)
        max_cases = len(sorted_queue)
        show_options = [n for n in [50, 100, 250, 500] if n < max_cases] + [max_cases]
        with top4:
            show_n = st.selectbox(
                "Show",
                options=show_options,
                index=0,
                format_func=lambda x: f"All ({x})" if x == max_cases else f"Top {x}",
                key="agent_queue_limit",
            )

        st.caption(
            "Likely to improve = the plan brings the student below the High cutoff (71%) "
            "or the Medium cutoff (5%) in the model's estimate."
        )
        queue_view = sorted_queue.head(show_n)

        q_show = queue_view[
            ["priority_rank", "student_id", "risk_band", "risk_display", "top_3_drivers", "plan_actions", "risk_before_pct", "risk_after_pct", "plan_outcome"]
        ].copy()
        q_show["top_3_drivers"] = q_show["top_3_drivers"].apply(format_drivers_for_table)
        q_show["best_plan"] = (
            q_show["plan_actions"]
            + " · Risk: "
            + q_show["risk_before_pct"]
            + " -> "
            + q_show["risk_after_pct"]
        )
        q_show["plan_outcome"] = q_show["plan_outcome"].map(lambda v: OUTCOME_DISPLAY.get(v, v))
        q_show = q_show.rename(columns={"risk_display": "risk_score"})[
            ["priority_rank", "student_id", "risk_band", "risk_score", "top_3_drivers", "best_plan", "plan_outcome"]
        ]

        st.dataframe(
            q_show.style.map(_style_band_cell, subset=["risk_band"]).map(
                _style_outcome_cell, subset=["plan_outcome"]
            ),
            use_container_width=True,
            height=280,
            hide_index=True,
            column_config={
                "priority_rank": st.column_config.NumberColumn(pretty("priority_rank"), format="%d"),
                "student_id": st.column_config.NumberColumn(pretty("student_id"), format="%d"),
                "risk_band": st.column_config.TextColumn(pretty("risk_band")),
                "risk_score": st.column_config.TextColumn(pretty("risk_score")),
                "top_3_drivers": st.column_config.TextColumn(pretty("top_3_drivers")),
                "best_plan": st.column_config.TextColumn(pretty("best_plan")),
                "plan_outcome": st.column_config.TextColumn(pretty("plan_outcome")),
            },
        )

        st.divider()
        case_id = st.selectbox(
            f"Select {pretty('student_id')}",
            options=queue_view["student_id"].tolist(),
            index=0,
            key="agent_case_select",
        )
        case_row = sorted_queue[sorted_queue["student_id"] == case_id].iloc[0]
        case_raw = raw_df.iloc[int(case_id)]
        sims = simulate_interventions(case_raw, model=model, threshold=threshold)

        plan_col, msg_col = st.columns([1.05, 1.15])
        with plan_col:
            outcome_label = OUTCOME_DISPLAY.get(str(case_row["plan_outcome"]), str(case_row["plan_outcome"]))
            outcome_color = COLOR_LOW if case_row["plan_outcome"] == "Quick win" else COLOR_HIGH
            st.markdown(
                f"""
                <div class="ui-card">
                    <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:0.4rem;">
                        <span style="font-weight:700;">{case_row['plan_actions']}</span>
                        <span style="color:{outcome_color}; font-size:0.85rem; font-weight:600;">
                            {outcome_label}
                        </span>
                    </div>
                    <div style="font-size:1.2rem; font-weight:700; color:#F9FAFB;">
                        Risk: {case_row['risk_before_pct']} &rarr; {case_row['risk_after_pct']}
                    </div>
                    <div style="font-size:0.84rem; color:{COLOR_MUTED}; margin-top:0.25rem;">
                        {case_row['plan_changes']}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.plotly_chart(
                make_simulation_bar_chart(
                    float(case_row["risk_before"]),
                    float(case_row["risk_after"]),
                    str(case_row["plan_actions"]),
                ),
                use_container_width=True,
            )
            st.caption("Model-estimated impact, not a guaranteed outcome.")

            with st.expander("Single-Lever Simulation Table", expanded=False):
                if sims:
                    sim_table = pd.DataFrame(sims)[["action", "change", "risk_before", "risk_after", "risk_drop"]].copy()
                    sim_table["risk_before"] = sim_table["risk_before"].apply(format_risk_pct)
                    sim_table["risk_after"] = sim_table["risk_after"].apply(format_risk_pct)
                    sim_table["risk_drop"] = sim_table["risk_drop"].round(2)
                    st.dataframe(
                        sim_table,
                        use_container_width=True,
                        hide_index=True,
                        column_config={c: st.column_config.TextColumn(pretty(c)) for c in sim_table.columns},
                    )
                else:
                    st.info("No risky actionable levers found for single-step simulation.")

        with msg_col:
            audience = st.selectbox(
                "Outreach Audience",
                options=["mentor", "student", "parent"],
                index=0,
                key="agent_audience_select",
            )
            msg_key = f"draft_{case_id}_{audience}"
            if msg_key not in st.session_state:
                st.session_state[msg_key] = draft_outreach(case_row, audience=audience, raw_row=case_raw)

            draft_text = st.text_area(
                "Drafted Outreach Message",
                value=st.session_state[msg_key],
                height=160,
                key=f"textarea_{msg_key}",
            )
            st.session_state[msg_key] = draft_text

            key_available = has_llm_api_key()
            b_ai, b_app = st.columns(2)
            with b_ai:
                if st.button(
                    "Improve wording with AI",
                    disabled=not key_available,
                    help="Requires OPENAI_API_KEY or GEMINI_API_KEY in st.secrets or env" if not key_available else None,
                    use_container_width=True,
                ):
                    st.session_state[msg_key] = rewrite_with_llm(draft_text)
                    st.rerun()
            with b_app:
                if "approved_cases" not in st.session_state:
                    st.session_state["approved_cases"] = []
                if st.button("Approve plan", type="primary", use_container_width=True):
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
            st.divider()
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
            approved_disp = approved_df[approved_view_cols].copy()
            approved_disp["plan_outcome"] = approved_disp["plan_outcome"].map(
                lambda v: OUTCOME_DISPLAY.get(v, v)
            )
            st.dataframe(
                approved_disp.style.map(_style_band_cell, subset=["risk_band"]).map(
                    _style_outcome_cell, subset=["plan_outcome"]
                ),
                use_container_width=True,
                hide_index=True,
                column_config={c: st.column_config.Column(pretty(c)) for c in approved_view_cols},
            )
            st.download_button(
                label="Download Approved Cases (CSV)",
                data=approved_df.to_csv(index=False).encode("utf-8"),
                file_name="approved_intervention_cases.csv",
                mime="text/csv",
                type="secondary",
            )

    # ------------------------------------------------------------------
    # TAB 4: MODEL & FAIRNESS
    # ------------------------------------------------------------------
    with tab_model:
        tm = metrics["test_metrics"]
        bl = metrics["trivial_baseline_test"]

        m_left, m_right = st.columns(2)
        with m_left:
            st.markdown(f"**{metrics['best_model']}** (`{metrics['feature_set']}`, threshold `{threshold}`)")
            c1, c2, c3, c4, c5 = st.columns(5)
            c1.metric("Recall", f"{tm['recall']:.3f}")
            c2.metric("Precision", f"{tm['precision']:.3f}")
            c3.metric("F1", f"{tm['f1']:.3f}")
            c4.metric("ROC-AUC", f"{tm['roc_auc']:.3f}")
            c5.metric("PR-AUC", f"{tm['pr_auc']:.3f}")
        with m_right:
            st.markdown("**Trivial Baseline** (`Attendance < 75`)")
            b1, b2, b3, b4, b5 = st.columns(5)
            b1.metric("Recall", f"{bl['recall']:.3f}")
            b2.metric("Precision", f"{bl['precision']:.3f}")
            b3.metric("F1", f"{bl['f1']:.3f}")
            b4.metric("ROC-AUC", "—")
            b5.metric("PR-AUC", "—")

        st.divider()
        st.subheader("Out-of-Fold Subgroup Fairness (All 6,607 Students)")
        fair_disp = fairness_df.copy()
        fair_disp["attribute"] = fair_disp["attribute"].apply(pretty)
        for col in ["recall", "precision", "flag_rate"]:
            fair_disp[col] = fair_disp[col].round(4)
        st.dataframe(
            fair_disp,
            use_container_width=True,
            hide_index=True,
            column_config={c: st.column_config.Column(pretty(c)) for c in fair_disp.columns},
        )
        st.caption(
            "Fairness guardrail: Gender, Family_Income, School_Type, Distance_from_Home, "
            "and Parental_Education_Level never drive recommendations."
        )

        with st.expander("5-Fold Stratified CV Comparison (Training Split)", expanded=False):
            st.dataframe(pd.DataFrame(metrics["cv_results"]), use_container_width=True, hide_index=True)

    # ------------------------------------------------------------------
    # TAB 5: ASK THE AGENT
    # ------------------------------------------------------------------
    with tab_chat:
        st.subheader("Ask the Agent")
        st.caption("Advisor approves every action. Ask in plain English about the cohort, a student, a plan, or a what-if.")

        chat_ctx = {
            "model": model,
            "metrics": metrics,
            "threshold": threshold,
            "raw_df": raw_df,
            "recs_df": merged_df,
            "fairness_df": fairness_df,
            "queue_df": load_case_queue(),
        }

        if "chat_history" not in st.session_state:
            st.session_state["chat_history"] = []
        if "approved_cases" not in st.session_state:
            st.session_state["approved_cases"] = []

        for turn_idx, msg in enumerate(st.session_state["chat_history"]):
            with st.chat_message(msg["role"]):
                st.write(msg["content"])
                if msg["role"] == "assistant" and "payload" in msg:
                    _render_chat_payload(
                        msg["payload"],
                        turn_idx=turn_idx,
                        threshold=threshold,
                        raw_df=raw_df,
                    )
                    st.caption(
                        f"Router: {msg.get('router_used', 'rule-based')} · "
                        "If LLM routing is used, it only interprets the question and never sees student data or writes numbers."
                    )

        prompt_text = st.chat_input("Ask about a student, plan, cohort summary, fairness, or what-if...")
        ex_cols = st.columns(4)
        clicked_example = None
        for idx, ex_q in enumerate(EXAMPLE_QUESTIONS):
            if ex_cols[idx].button(ex_q, key=f"chat_ex_{idx}", use_container_width=True):
                clicked_example = ex_q

        user_query = prompt_text or clicked_example
        if user_query:
            resp = ask_agent(user_query, chat_ctx, use_llm=has_llm_api_key())
            st.session_state["chat_history"].append({"role": "user", "content": user_query})
            st.session_state["chat_history"].append(
                {
                    "role": "assistant",
                    "content": resp["answer_text"],
                    "payload": resp["result"],
                    "router_used": resp["router_used"],
                }
            )
            st.rerun()


def _approve_case_entry(case_row: pd.Series, audience: str, message_text: str) -> None:
    """Write an approved case into the shared st.session_state['approved_cases'] list."""
    entry = {
        "priority_rank": int(case_row["priority_rank"]),
        "student_id": int(case_row["student_id"]),
        "risk_band": str(case_row["risk_band"]),
        "risk_before": float(case_row["risk_before"]),
        "risk_after": float(case_row["risk_after"]),
        "log_odds": float(case_row["log_odds"]),
        "log_odds_after": float(case_row["log_odds_after"]),
        "log_odds_drop": float(case_row["log_odds_drop"]),
        "plan_actions": str(case_row["plan_actions"]),
        "plan_outcome": str(case_row["plan_outcome"]),
        "audience": audience,
        "outreach_message": message_text,
    }
    existing = [c for c in st.session_state.get("approved_cases", []) if c["student_id"] != entry["student_id"]]
    existing.append(entry)
    st.session_state["approved_cases"] = existing


def _render_chat_payload(payload: dict, turn_idx: int, threshold: float, raw_df: pd.DataFrame) -> None:
    """Render structured tool output inside an assistant chat bubble."""
    if "error" in payload:
        return
    tool = payload["tool"]
    data = payload["data"]

    if tool == "list_cases" and len(data) > 0:
        q_show = data[
            ["priority_rank", "student_id", "risk_band", "risk_display", "top_3_drivers", "plan_actions", "risk_before_pct", "risk_after_pct", "plan_outcome"]
        ].copy()
        q_show["top_3_drivers"] = q_show["top_3_drivers"].apply(format_drivers_for_table)
        q_show["best_plan"] = (
            q_show["plan_actions"] + " · Risk: " + q_show["risk_before_pct"] + " -> " + q_show["risk_after_pct"]
        )
        q_show["plan_outcome"] = q_show["plan_outcome"].map(lambda v: OUTCOME_DISPLAY.get(v, v))
        q_show = q_show.rename(columns={"risk_display": "risk_score"})[
            ["priority_rank", "student_id", "risk_band", "risk_score", "top_3_drivers", "best_plan", "plan_outcome"]
        ]
        st.dataframe(
            q_show.style.map(_style_band_cell, subset=["risk_band"]).map(_style_outcome_cell, subset=["plan_outcome"]),
            use_container_width=True,
            hide_index=True,
            column_config={c: st.column_config.Column(pretty(c)) for c in q_show.columns},
        )

    elif tool == "explain_student":
        c1, c2 = st.columns([1, 1.3])
        with c1:
            st.plotly_chart(
                make_risk_gauge(float(data["risk_score"]), threshold),
                use_container_width=True,
                key=f"chat_gauge_{turn_idx}",
            )
            st.markdown(
                f'<div style="text-align:center; margin-top:-0.5rem;">{_band_pill(data["risk_band"])}</div>',
                unsafe_allow_html=True,
            )
        with c2:
            _render_driver_and_action_cards(pd.Series(data))

    elif tool == "plan_for_student":
        out_color = COLOR_LOW if data["plan_outcome"] == "Quick win" else COLOR_HIGH
        st.markdown(
            f"""
            <div class="ui-card">
                <div style="display:flex; justify-content:space-between; align-items:center;">
                    <span style="font-weight:700;">{data['plan_actions']}</span>
                    <span style="color:{out_color}; font-size:0.85rem; font-weight:600;">{data['outcome_label']}</span>
                </div>
                <div style="font-size:1.15rem; font-weight:700; margin-top:0.25rem;">
                    Risk: {data['risk_before_pct']} &rarr; {data['risk_after_pct']}
                </div>
                <div style="font-size:0.84rem; color:{COLOR_MUTED}; margin-top:0.2rem;">{data['plan_changes']}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if data.get("approvable") and data.get("case_row") is not None:
            if st.button("Approve this plan", type="primary", key=f"chat_approve_plan_{turn_idx}"):
                case_row = data["case_row"]
                msg_text = draft_outreach(case_row, audience="mentor", raw_row=raw_df.iloc[int(data["student_id"])])
                _approve_case_entry(case_row, "mentor", msg_text)
                st.success(f"Approved plan for Student #{data['student_id']}. View in Agent Console.")

    elif tool == "draft_message":
        st.markdown(
            f'<div class="ui-card" style="border-left:3px solid {COLOR_ACCENT};">'
            f'<div style="font-size:0.8rem; color:{COLOR_MUTED}; margin-bottom:0.3rem;">Audience: {data["audience"]}</div>'
            f'<div>{data["message"]}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )
        if data.get("approvable") and data.get("case_row") is not None:
            if st.button("Approve this plan", type="primary", key=f"chat_approve_draft_{turn_idx}"):
                _approve_case_entry(data["case_row"], data["audience"], data["message"])
                st.success(f"Approved plan for Student #{data['student_id']}. View in Agent Console.")

    elif tool == "what_if":
        delta_color = COLOR_LOW if data["after_prob"] < data["before_prob"] else COLOR_HIGH
        st.markdown(
            f"""
            <div class="ui-card">
                <div style="font-size:0.85rem; color:{COLOR_MUTED};">Before &rarr; After ({data['applied_text']})</div>
                <div style="font-size:1.35rem; font-weight:700; margin-top:0.2rem;">
                    {data['before_pct']} ({data['before_band']}) &rarr;
                    <span style="color:{delta_color};">{data['after_pct']} ({data['after_band']})</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    elif tool == "fairness_summary":
        fair_disp = data.copy()
        fair_disp["attribute"] = fair_disp["attribute"].apply(pretty)
        for col in ["recall", "precision", "flag_rate"]:
            fair_disp[col] = fair_disp[col].round(4)
        st.dataframe(
            fair_disp,
            use_container_width=True,
            hide_index=True,
            column_config={c: st.column_config.Column(pretty(c)) for c in fair_disp.columns},
        )


if __name__ == "__main__":
    main()
