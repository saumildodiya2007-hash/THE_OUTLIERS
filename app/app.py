"""
Streamlit Dashboard ("Student Support Radar") for the Early Dropout & Academic Intervention Agent.

Run from the project root:
    streamlit run app/app.py
"""

import html
import json
import os
import re
import smtplib
import sys
import time
from datetime import datetime
from email.message import EmailMessage
from pathlib import Path
from urllib.parse import quote

import joblib
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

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
from src.llm_router import get_groq_settings, init_env
from src.train import predict_from_raw

init_env()


MODELS_DIR = PROJECT_ROOT / "models"

# Shared risk & accent constants (from Stitch design system)
COLOR_HIGH = "#EF4444"
COLOR_MEDIUM = "#F59E0B"
COLOR_LOW = "#22C55E"
COLOR_MUTED = "#9CA3AF"
COLOR_ACCENT = "#06B6D4"

STITCH_THEMES = {
    "light": {
        "primary": "#206777",
        "on_primary": "#EFFBFF",
        "primary_container": "#9DDEF1",
        "on_primary_container": "#00515F",
        "surface": "#F6FAFB",
        "surface_lowest": "#FFFFFF",
        "header_bg": "#FFFFFF",
        "card_bg": "#FFFFFF",
        "surface_low": "#EFF4F7",
        "surface_container": "#E8EFF2",
        "surface_high": "#E1E9EC",
        "surface_highest": "#DAE4E8",
        "on_surface": "#2B3437",
        "on_surface_variant": "#576164",
        "outline": "#737C80",
        "outline_variant": "#CBD5D9",
        "risk_high_text": "#B91A24",
        "risk_high_bg": "#FFDAD7",
        "risk_high_fg": "#410004",
        "risk_medium_text": "#855300",
        "risk_medium_bg": "#FFDDB8",
        "risk_medium_fg": "#2A1700",
        "risk_low_text": "#006E2F",
        "risk_low_bg": "#D3F9DC",
        "risk_low_fg": "#002109",
        "shadow": "0 2px 8px rgba(15, 23, 42, 0.06)",
        "active_pill_bg": "#206777",
        "active_pill_fg": "#EFFBFF",
    },
    "dark": {
        "primary": "#9ECEDC",
        "on_primary": "#114652",
        "primary_container": "#285965",
        "on_primary_container": "#BAEBF9",
        "surface": "#0A0F10",
        "surface_lowest": "#070B0C",
        "header_bg": "#0E1416",
        "card_bg": "#141B1D",
        "surface_low": "#0E1416",
        "surface_container": "#141B1D",
        "surface_high": "#192123",
        "surface_highest": "#1E272A",
        "on_surface": "#DDE7EB",
        "on_surface_variant": "#A3ADB0",
        "outline": "#6D777A",
        "outline_variant": "#2C3538",
        "risk_high_text": "#FFB3AD",
        "risk_high_bg": "#5C1418",
        "risk_high_fg": "#FFDAD7",
        "risk_medium_text": "#FFB95F",
        "risk_medium_bg": "#4E3000",
        "risk_medium_fg": "#FFDDB8",
        "risk_low_text": "#4AE176",
        "risk_low_bg": "#0B4220",
        "risk_low_fg": "#C5FFC9",
        "shadow": "0 4px 14px rgba(0, 0, 0, 0.30)",
        "active_pill_bg": "#06B6D4",
        "active_pill_fg": "#001F26",
    },
}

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
    page_title="Student Support Radar",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def _active_theme_name() -> str:
    """Return active theme ('dark' or 'light') from session state."""
    return st.session_state.get("theme", "dark")


def _theme_tokens() -> dict:
    """Return the Stitch colour palette dict for the active theme."""
    return STITCH_THEMES[_active_theme_name()]


def _doom_trigger_svg_uri(is_dark: bool) -> str:
    """Build inline SVG data URI for the circular 56px steel DR.DOOM trigger (eyes via CSS)."""
    hi = "#DCE7F1" if is_dark else "#F4F8FB"
    shade = "#8FA6BA" if is_dark else "#C9D8E4"
    visor = "#070B14" if is_dark else "#0F2233"
    stem = "#8FA6BA" if is_dark else "#9FB2C3"
    svg = (
        "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 56 56'>"
        "<defs><linearGradient id='g' x1='0' y1='0' x2='1' y2='1'>"
        f"<stop offset='0%' stop-color='{hi}'/>"
        f"<stop offset='100%' stop-color='{shade}'/>"
        "</linearGradient></defs>"
        "<circle cx='28' cy='28' r='27' fill='url(#g)'/>"
        f"<rect x='26.8' y='4' width='2.4' height='10' rx='1.2' fill='{stem}'/>"
        "<rect x='8' y='13' width='40' height='30' rx='11' fill='url(#g)' stroke='rgba(0,0,0,0.14)' stroke-width='1'/>"
        f"<rect x='11' y='18' width='34' height='20' rx='8' fill='{visor}'/>"
        "</svg>"
    )
    return "data:image/svg+xml," + quote(svg)


def _doom_small_avatar_svg(size: int, is_dark: bool) -> str:
    """Return inline mini SVG robot avatar for popup header and bot chat bubbles."""
    hi = "#DCE7F1" if is_dark else "#F4F8FB"
    shade = "#8FA6BA" if is_dark else "#C9D8E4"
    visor = "#070B14" if is_dark else "#0F2233"
    return (
        f'<svg width="{size}" height="{size}" viewBox="0 0 32 32" aria-hidden="true" style="flex-shrink:0;">'
        f'<circle cx="16" cy="16" r="15" fill="{shade}" stroke="{hi}" stroke-width="1"/>'
        f'<circle cx="16" cy="3.5" r="2.2" fill="#22E05A"/>'
        f'<rect x="15.2" y="5" width="1.6" height="4" fill="{hi}"/>'
        f'<rect x="5.5" y="9" width="21" height="15" rx="6" fill="{hi}"/>'
        f'<rect x="7.5" y="12" width="17" height="9.5" rx="4" fill="{visor}"/>'
        f'<circle cx="12.5" cy="16.8" r="2" fill="#22E05A"/>'
        f'<circle cx="19.5" cy="16.8" r="2" fill="#22E05A"/>'
        "</svg>"
    )


def inject_custom_css() -> None:
    """Inject Stitch CSS variables (colours, fonts, corner sizes) for light/dark themes."""
    t = _theme_tokens()
    is_dark = _active_theme_name() == "dark"
    doom_svg_uri = _doom_trigger_svg_uri(is_dark)
    st.markdown(
        f"""
        <link rel="preconnect" href="https://fonts.googleapis.com">
        <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
        <link href="https://fonts.googleapis.com/css2?family=Fira+Code:wght@500&family=Radio+Canada+Big:wght@400;500;600;700&family=Red+Hat+Text:wght@500;600;700&display=swap" rel="stylesheet">
        <link href="https://fonts.googleapis.com/css2?family=Material+Symbols+Outlined:opsz,wght,FILL,GRAD@24,500,0,0" rel="stylesheet">
        <style>
        :root {{
            --cyan-accent: {COLOR_ACCENT};
            --on-cyan-accent: #001F26;
            --risk-high-fill: {COLOR_HIGH};
            --risk-medium-fill: {COLOR_MEDIUM};
            --risk-low-fill: {COLOR_LOW};
            --primary: {t['primary']};
            --on-primary: {t['on_primary']};
            --primary-container: {t['primary_container']};
            --on-primary-container: {t['on_primary_container']};
            --surface: {t['surface']};
            --surface-lowest: {t['surface_lowest']};
            --header-bg: {t['header_bg']};
            --card-bg: {t['card_bg']};
            --surface-low: {t['surface_low']};
            --surface-container: {t['surface_container']};
            --surface-high: {t['surface_high']};
            --surface-highest: {t['surface_highest']};
            --on-surface: {t['on_surface']};
            --on-surface-variant: {t['on_surface_variant']};
            --outline: {t['outline']};
            --outline-variant: {t['outline_variant']};
            --risk-high-text: {t['risk_high_text']};
            --risk-high-bg: {t['risk_high_bg']};
            --risk-high-fg: {t['risk_high_fg']};
            --risk-medium-text: {t['risk_medium_text']};
            --risk-medium-bg: {t['risk_medium_bg']};
            --risk-medium-fg: {t['risk_medium_fg']};
            --risk-low-text: {t['risk_low_text']};
            --risk-low-bg: {t['risk_low_bg']};
            --risk-low-fg: {t['risk_low_fg']};
            --card-shadow: {t['shadow']};
            --active-pill-bg: {t['active_pill_bg']};
            --active-pill-fg: {t['active_pill_fg']};
            --radius-sm: 6px;
            --radius-default: 10px;
            --radius-md: 12px;
            --radius-lg: 16px;
            --radius-xl: 24px;
            --radius-full: 9999px;
            --font-display: 'Red Hat Text', -apple-system, BlinkMacSystemFont, sans-serif;
            --font-body: 'Radio Canada Big', -apple-system, BlinkMacSystemFont, sans-serif;
            --font-mono: 'Fira Code', monospace;
        }}
        html, body, .stApp, [data-testid="stAppViewContainer"] {{
            background-color: var(--surface) !important;
            color: var(--on-surface) !important;
            font-family: var(--font-body) !important;
            color-scheme: {"dark" if _active_theme_name() == "dark" else "light"};
        }}
        h1, h2, h3, .ssr-headline {{
            font-family: var(--font-display) !important;
            color: var(--on-surface) !important;
        }}
        .ssr-mono {{
            font-family: var(--font-mono) !important;
        }}
        #MainMenu, footer,
        [data-testid="stDecoration"],
        [data-testid="stAppDeployButton"],
        [data-testid="collapsedControl"],
        [data-testid="stExpandSidebarButton"] {{
            display: none !important;
        }}
        header[data-testid="stHeader"] {{
            background-color: var(--header-bg) !important;
            border-bottom: 1px solid var(--outline-variant) !important;
        }}
        header[data-testid="stHeader"] a,
        header[data-testid="stHeader"] a * {{
            border-radius: var(--radius-full) !important;
            font-family: var(--font-body) !important;
            color: var(--on-surface-variant) !important;
        }}
        header[data-testid="stHeader"] a:hover,
        header[data-testid="stHeader"] a:hover * {{
            color: var(--on-surface) !important;
            background-color: var(--surface-low) !important;
        }}
        header[data-testid="stHeader"] a[aria-current="page"],
        header[data-testid="stHeader"] [data-testid="stNavLinkContainer"] a[aria-current="page"] {{
            background-color: var(--primary-container) !important;
            color: var(--on-primary-container) !important;
            font-weight: 600 !important;
        }}
        header[data-testid="stHeader"] a[aria-current="page"] *,
        header[data-testid="stHeader"] [data-testid="stNavLinkContainer"] a[aria-current="page"] * {{
            color: var(--on-primary-container) !important;
            background-color: transparent !important;
        }}
        .block-container, [data-testid="stMainBlockContainer"] {{
            padding-top: 3.75rem !important;
            padding-bottom: 2rem !important;
            max-width: 1480px;
        }}
        .ssr-header-wrap {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            padding: 0.45rem 0 0.85rem 0;
            margin-bottom: 0.9rem;
            border-bottom: 1px solid var(--outline-variant);
        }}
        .ssr-brand {{
            display: flex;
            align-items: center;
            gap: 0.65rem;
        }}
        .ssr-logo-circle {{
            width: 40px;
            height: 40px;
            border-radius: var(--radius-full);
            background-color: var(--cyan-accent);
            color: var(--on-cyan-accent);
            display: inline-flex;
            align-items: center;
            justify-content: center;
            font-size: 20px;
        }}
        .ssr-brand-name {{
            font-family: var(--font-display);
            font-size: 1.125rem;
            font-weight: 600;
            color: var(--on-surface);
        }}
        .ssr-page-title {{
            font-family: var(--font-display);
            font-size: 2.0rem;
            font-weight: 700;
            line-height: 1.2;
            letter-spacing: -0.02em;
            color: var(--on-surface);
            margin-bottom: 0.2rem;
        }}
        .ssr-page-sub {{
            font-size: 0.98rem;
            color: var(--on-surface-variant);
            margin-bottom: 0.2rem;
        }}
        .ssr-proxy-note {{
            font-size: 0.82rem;
            color: var(--on-surface-variant);
            margin-bottom: 1.0rem;
        }}
        [data-testid="stMetric"] {{
            background-color: var(--surface-container) !important;
            border: 1px solid var(--outline-variant) !important;
            border-radius: var(--radius-lg) !important;
            padding: 0.95rem 1.15rem !important;
            box-shadow: var(--card-shadow) !important;
        }}
        [data-testid="stMetricLabel"], [data-testid="stMetricLabel"] * {{
            color: var(--on-surface-variant) !important;
        }}
        [data-testid="stMetricValue"], [data-testid="stMetricValue"] * {{
            font-family: var(--font-display) !important;
            font-size: 1.75rem !important;
            font-weight: 700 !important;
            color: var(--on-surface) !important;
        }}
        .ui-card {{
            background-color: var(--card-bg);
            border: 1px solid var(--outline-variant);
            border-radius: var(--radius-lg);
            padding: 1rem 1.15rem;
            margin-bottom: 0.7rem;
            box-shadow: var(--card-shadow);
            color: var(--on-surface);
        }}
        .ssr-kpi-card {{
            background-color: var(--card-bg);
            border: 1px solid var(--outline-variant);
            border-radius: var(--radius-lg);
            padding: 1.15rem 1.25rem;
            box-shadow: var(--card-shadow);
            height: 136px;
            box-sizing: border-box;
            display: flex;
            flex-direction: column;
            justify-content: space-between;
        }}
        .ssr-kpi-title {{
            font-size: 0.88rem;
            font-weight: 600;
            color: var(--on-surface-variant);
        }}
        .ssr-kpi-value {{
            font-family: var(--font-display);
            font-size: 1.75rem;
            font-weight: 700;
            color: var(--on-surface);
            font-variant-numeric: tabular-nums;
            line-height: 1.2;
        }}
        .badge {{
            display: inline-flex;
            align-items: center;
            gap: 0.35rem;
            padding: 0.2rem 0.65rem;
            border-radius: var(--radius-full);
            font-size: 0.78rem;
            font-weight: 600;
            white-space: nowrap;
        }}
        .aq-table-anchor, .aq-row-mark {{
            display: none !important;
        }}
        @media (max-width: 1360px) {{
            [data-testid="stHorizontalBlock"]:has(.aq-table-anchor):not(:has([data-testid="stHorizontalBlock"] .aq-table-anchor)) {{
                flex-direction: column !important;
            }}
            [data-testid="stHorizontalBlock"]:has(.aq-table-anchor):not(:has([data-testid="stHorizontalBlock"] .aq-table-anchor)) > [data-testid="stColumn"] {{
                width: 100% !important;
                min-width: 100% !important;
                flex: 1 1 100% !important;
            }}
        }}
        [data-testid="stVerticalBlock"]:has(.aq-table-anchor):not(:has([data-testid="stVerticalBlock"] .aq-table-anchor)) {{
            overflow-x: auto !important;
        }}
        [data-testid="stHorizontalBlock"]:has(.aq-row-mark) {{
            min-width: 1240px !important;
            gap: 0.4rem !important;
            align-items: center !important;
        }}
        [data-testid="stHorizontalBlock"]:has(.aq-row-mark) > [data-testid="stColumn"] {{
            min-width: 0 !important;
            overflow: hidden !important;
        }}
        [data-testid="stHorizontalBlock"]:has(.aq-row-mark) .badge {{
            font-size: 12px !important;
            padding: 0.16rem 0.42rem !important;
            gap: 0.25rem !important;
            white-space: nowrap !important;
            line-height: 1.2 !important;
        }}
        [data-testid="stHorizontalBlock"]:has(.aq-row-mark) div.stButton > button {{
            padding: 0.22rem 0.5rem !important;
            min-height: 1.95rem !important;
            font-size: 12px !important;
            white-space: nowrap !important;
        }}
        .aq-cell-text {{
            font-size: 13px;
            line-height: 1.35;
            color: var(--on-surface);
            overflow-wrap: break-word;
            word-break: normal;
        }}
        .aq-cell-mono {{
            font-family: var(--font-mono);
            font-size: 13px;
            line-height: 1.35;
            white-space: nowrap;
            color: var(--on-surface);
        }}
        .ask-panel-anchor {{
            display: none !important;
        }}
        [data-testid="stVerticalBlock"]:has(.ask-panel-anchor):not(:has([data-testid="stVerticalBlock"] .ask-panel-anchor)) {{
            max-width: 760px !important;
            width: 100% !important;
            margin: 0 auto !important;
            background-color: var(--card-bg) !important;
            border-radius: var(--radius-xl) !important;
            padding: 1.15rem 1.5rem 1.35rem 1.5rem !important;
            box-shadow: var(--card-shadow) !important;
        }}
        .ask-user-bubble {{
            margin-left: auto;
            max-width: 78%;
            background: var(--cyan-accent);
            color: var(--on-cyan-accent);
            padding: 0.65rem 0.95rem;
            border-radius: 18px 18px 4px 18px;
            font-size: 0.94rem;
            font-weight: 600;
            line-height: 1.4;
        }}
        .ask-bot-bubble {{
            max-width: 92%;
            background: var(--surface-low);
            border: 1px solid var(--outline-variant);
            color: var(--on-surface);
            padding: 0.85rem 1rem;
            border-radius: 18px 18px 18px 4px;
            font-size: 0.94rem;
            line-height: 1.5;
        }}
        .ask-result-card {{
            margin-top: 0.6rem;
            background: var(--card-bg);
            border: 1px solid var(--outline-variant);
            border-radius: var(--radius-md);
            padding: 0.85rem 1rem;
        }}
        .ask-typing-pill {{
            display: inline-flex;
            align-items: center;
            gap: 0.5rem;
            border-radius: var(--radius-full);
            background: var(--surface-low);
            border: 1px solid var(--outline-variant);
            padding: 0.35rem 0.85rem;
            font-size: 0.84rem;
            color: var(--on-surface-variant);
            margin-top: 0.35rem;
        }}
        .ask-dot {{
            width: 6px;
            height: 6px;
            border-radius: 9999px;
            background: var(--cyan-accent);
            display: inline-block;
            animation: askDotBounce 1.1s infinite ease-in-out;
        }}
        .ask-dot:nth-child(2) {{ animation-delay: 0.15s; }}
        .ask-dot:nth-child(3) {{ animation-delay: 0.3s; }}
        @keyframes askDotBounce {{
            0%, 80%, 100% {{ transform: translateY(0); opacity: 0.45; }}
            40% {{ transform: translateY(-4px); opacity: 1; }}
        }}
        @media (prefers-reduced-motion: reduce) {{
            .ask-dot {{ animation: none !important; }}
        }}
        .doom-eye-anchor, .doom-popup-anchor {{
            display: none !important;
        }}
        .st-key-doom_eye_tracker {{
            position: fixed !important;
            bottom: 0 !important;
            right: 0 !important;
            width: 0 !important;
            height: 0 !important;
            min-height: 0 !important;
            overflow: hidden !important;
            opacity: 0 !important;
            pointer-events: none !important;
            margin: 0 !important;
            padding: 0 !important;
        }}
        .st-key-doom_eye_tracker iframe {{
            height: 0 !important;
            width: 0 !important;
            border: 0 !important;
        }}
        [data-testid="stElementContainer"]:has(.doom-eye-anchor),
        [data-testid="stLayoutWrapper"]:has(> .st-key-doom_widget),
        [data-testid="stLayoutWrapper"]:has(> .st-key-doom_eye_tracker) {{
            margin: 0 !important;
            padding: 0 !important;
            min-height: 0 !important;
            height: 0 !important;
        }}
        .st-key-doom_widget {{
            position: fixed !important;
            bottom: 20px !important;
            right: 20px !important;
            z-index: 99990 !important;
            width: 56px !important;
            height: 56px !important;
            margin: 0 !important;
            padding: 0 !important;
            gap: 0 !important;
            --doom-ex: 0px;
            --doom-ey: 0px;
        }}
        .st-key-doom_widget [data-testid="stPopover"] {{
            width: 56px !important;
            height: 56px !important;
            margin: 0 !important;
            padding: 0 !important;
        }}
        .st-key-doom_widget [data-testid="stPopover"] > button,
        .st-key-doom_widget [data-testid="stPopoverButton"] {{
            width: 56px !important;
            height: 56px !important;
            min-width: 56px !important;
            min-height: 56px !important;
            max-width: 56px !important;
            padding: 0 !important;
            margin: 0 !important;
            border-radius: 9999px !important;
            background-color: transparent !important;
            background-image: url("{doom_svg_uri}") !important;
            background-size: 56px 56px !important;
            background-repeat: no-repeat !important;
            background-position: center !important;
            background-origin: border-box !important;
            border: 1.5px solid var(--outline-variant) !important;
            box-shadow: 0 8px 22px rgba(0, 0, 0, 0.34) !important;
            font-size: 0 !important;
            color: transparent !important;
            position: relative !important;
            overflow: visible !important;
            cursor: pointer !important;
        }}
        .st-key-doom_widget [data-testid="stPopoverButton"] > *,
        .st-key-doom_widget [data-testid="stPopover"] > button > * {{
            display: none !important;
        }}
        .st-key-doom_widget [data-testid="stPopoverButton"]::before,
        .st-key-doom_widget [data-testid="stPopover"] > button::before {{
            content: "";
            position: absolute;
            left: 50%;
            top: 1px;
            width: 7px;
            height: 7px;
            margin-left: -3.5px;
            border-radius: 50%;
            background: #22E05A;
            box-shadow: 0 0 8px #22E05A;
            pointer-events: none;
        }}
        .st-key-doom_widget [data-testid="stPopoverButton"]::after,
        .st-key-doom_widget [data-testid="stPopover"] > button::after {{
            content: "";
            position: absolute;
            left: 17px;
            top: 24px;
            width: 6px;
            height: 8px;
            border-radius: 50%;
            background: #22E05A;
            box-shadow: 16px 0 0 #22E05A, 0 0 8px #22E05A, 16px 0 8px #22E05A;
            transform: translate(var(--doom-ex, 0px), var(--doom-ey, 0px));
            transition: transform 0.08s ease-out;
            pointer-events: none;
        }}
        .st-key-doom_widget [data-testid="stPopoverButton"]:hover,
        .st-key-doom_widget [data-testid="stPopover"] > button:hover,
        .st-key-doom_widget [data-testid="stPopoverButton"]:focus-visible {{
            border-color: var(--cyan-accent) !important;
            box-shadow: 0 0 0 2px rgba(6, 182, 212, 0.25), 0 10px 26px rgba(0, 0, 0, 0.38) !important;
        }}
        @media (prefers-reduced-motion: reduce) {{
            .st-key-doom_widget [data-testid="stPopoverButton"]::after,
            .st-key-doom_widget [data-testid="stPopover"] > button::after {{
                transform: none !important;
                transition: none !important;
            }}
        }}
        html body [data-testid="stPopoverBody"]:has(.doom-popup-anchor) {{
            width: 380px !important;
            min-width: 300px !important;
            max-width: calc(100vw - 24px) !important;
            max-height: 70vh !important;
            background-color: var(--card-bg) !important;
            color: var(--on-surface) !important;
            border: 1px solid var(--outline-variant) !important;
            border-radius: var(--radius-lg) !important;
            box-shadow: 0 14px 36px rgba(0, 0, 0, 0.34) !important;
            padding: 0.7rem 0.8rem !important;
            overflow-y: auto !important;
            overflow-x: hidden !important;
            z-index: 99995 !important;
        }}
        .doom-pop-header {{
            display: flex;
            align-items: center;
            gap: 0.55rem;
        }}
        .doom-pop-title {{
            font-family: var(--font-display);
            font-size: 0.96rem;
            font-weight: 800;
            color: var(--risk-low-text);
            letter-spacing: 0.02em;
            line-height: 1.15;
        }}
        .doom-pop-sub {{
            font-size: 0.72rem;
            color: var(--on-surface-variant);
            line-height: 1.25;
        }}
        .doom-msg-bot-row {{
            display: flex;
            align-items: flex-end;
            gap: 0.45rem;
            margin-bottom: 0.45rem;
        }}
        .doom-msg-bot-bubble {{
            max-width: 86%;
            background: var(--surface-low);
            border: 1px solid var(--outline-variant);
            color: var(--on-surface);
            padding: 0.52rem 0.72rem;
            border-radius: 14px 14px 14px 4px;
            font-size: 0.83rem;
            line-height: 1.4;
            overflow-wrap: anywhere;
        }}
        .doom-msg-user-row {{
            display: flex;
            justify-content: flex-end;
            margin-bottom: 0.45rem;
        }}
        .doom-msg-user-bubble {{
            max-width: 82%;
            background: #06B6D4;
            color: #001F26;
            padding: 0.5rem 0.72rem;
            border-radius: 14px 14px 4px 14px;
            font-size: 0.83rem;
            font-weight: 600;
            line-height: 1.38;
            overflow-wrap: anywhere;
        }}
        @keyframes doomMsgEnter {{
            from {{ opacity: 0; transform: translateY(6px); }}
            to {{ opacity: 1; transform: translateY(0); }}
        }}
        .doom-msg-enter {{
            animation: doomMsgEnter 0.24s ease-out both;
        }}
        @media (prefers-reduced-motion: reduce) {{
            .doom-msg-enter {{ animation: none !important; }}
        }}
        [data-testid="stPopoverBody"]:has(.doom-popup-anchor) [data-testid="stPageLink-NavLink"] {{
            background: transparent !important;
            border: 1px solid var(--outline-variant) !important;
            border-radius: var(--radius-full) !important;
            padding: 0.25rem 0.65rem !important;
            min-height: 0 !important;
            font-size: 0.78rem !important;
            margin: 0.1rem 0 0.45rem 1.85rem !important;
            width: fit-content !important;
        }}
        [data-testid="stPopoverBody"]:has(.doom-popup-anchor) [data-testid="stPageLink-NavLink"] * {{
            color: var(--cyan-accent) !important;
            font-size: 0.78rem !important;
            font-weight: 600 !important;
        }}
        [data-testid="stPopoverBody"]:has(.doom-popup-anchor) div.stButton > button {{
            min-height: 2rem !important;
            padding: 0.25rem 0.6rem !important;
            font-size: 0.77rem !important;
        }}
        [data-testid="stPopoverBody"]:has(.doom-popup-anchor) [data-testid="stForm"] {{
            border: none !important;
            padding: 0 !important;
            margin: 0 !important;
        }}
        [data-testid="stPopoverBody"]:has(.doom-popup-anchor) [data-testid="InputInstructions"],
        [data-testid="stForm"] [data-testid="InputInstructions"] {{
            display: none !important;
        }}
        .tf-cards-anchor {{
            display: none !important;
        }}
        [data-testid="stHorizontalBlock"]:has(.tf-cards-anchor):not(:has([data-testid="stHorizontalBlock"] .tf-cards-anchor)) {{
            align-items: stretch !important;
        }}
        @media (max-width: 1080px) {{
            [data-testid="stHorizontalBlock"]:has(.tf-cards-anchor):not(:has([data-testid="stHorizontalBlock"] .tf-cards-anchor)) {{
                flex-direction: column !important;
            }}
            [data-testid="stHorizontalBlock"]:has(.tf-cards-anchor):not(:has([data-testid="stHorizontalBlock"] .tf-cards-anchor)) > [data-testid="stColumn"] {{
                width: 100% !important;
                min-width: 100% !important;
                flex: 1 1 100% !important;
            }}
        }}
        .tf-card {{
            background-color: var(--card-bg);
            border: 1px solid var(--outline-variant);
            border-radius: var(--radius-lg);
            padding: 1.35rem 1.4rem;
            box-shadow: var(--card-shadow);
            height: 100%;
            min-height: 430px;
            box-sizing: border-box;
            display: flex;
            flex-direction: column;
            justify-content: space-between;
            gap: 1rem;
        }}
        .tf-icon-circle {{
            width: 38px;
            height: 38px;
            border-radius: var(--radius-full);
            background: var(--primary-container);
            color: var(--on-primary-container);
            display: inline-flex;
            align-items: center;
            justify-content: center;
            flex-shrink: 0;
        }}
        .tf-bar-solid {{
            height: 100%;
            border-radius: var(--radius-full);
            background: var(--cyan-accent);
        }}
        .tf-bar-striped {{
            height: 100%;
            border-radius: var(--radius-full);
            background: repeating-linear-gradient(
                45deg,
                var(--primary),
                var(--primary) 5px,
                var(--primary-container) 5px,
                var(--primary-container) 9px
            );
        }}
        .driver-row {{
            padding: 0.4rem 0;
            border-bottom: 1px solid var(--outline-variant);
        }}
        .driver-bar-track {{
            width: 100%;
            height: 6px;
            background: var(--surface-highest);
            border-radius: var(--radius-sm);
            margin-top: 4px;
            overflow: hidden;
        }}
        html body div.stButton > button,
        html body div.stDownloadButton > button,
        html body button[data-testid="stBaseButton-secondary"] {{
            border-radius: var(--radius-full) !important;
            background-color: var(--surface-low) !important;
            color: var(--on-surface) !important;
            border: 1px solid var(--outline-variant) !important;
        }}
        html body div.stButton > button *,
        html body div.stDownloadButton > button *,
        html body button[data-testid="stBaseButton-secondary"] * {{
            color: var(--on-surface) !important;
        }}
        html body div.stButton > button[kind="primary"],
        html body div.stButton > button[data-testid="stBaseButton-primary"],
        html body button[data-testid="stBaseButton-primary"],
        html body button[data-testid="stBaseButton-primaryFormSubmit"],
        html body [data-testid="stFormSubmitButton"] button[kind="primary"],
        html body [data-testid="stLinkButton"] a[kind="primary"] {{
            background-color: var(--active-pill-bg) !important;
            color: var(--active-pill-fg) !important;
            border: 1px solid var(--active-pill-bg) !important;
            border-radius: var(--radius-full) !important;
            font-weight: 600 !important;
        }}
        html body div.stButton > button[kind="primary"] *,
        html body div.stButton > button[data-testid="stBaseButton-primary"] *,
        html body button[data-testid="stBaseButton-primary"] *,
        html body button[data-testid="stBaseButton-primaryFormSubmit"] *,
        html body [data-testid="stFormSubmitButton"] button[kind="primary"] *,
        html body [data-testid="stLinkButton"] a[kind="primary"] * {{
            color: var(--active-pill-fg) !important;
        }}
        html body div.stButton > button:hover,
        html body div.stDownloadButton > button:hover,
        html body button[data-testid="stBaseButton-secondary"]:hover {{
            border-color: var(--cyan-accent) !important;
        }}
        html body div.stButton > button[kind="primary"]:hover,
        html body div.stButton > button[data-testid="stBaseButton-primary"]:hover,
        html body button[data-testid="stBaseButton-primary"]:hover,
        html body button[data-testid="stBaseButton-primaryFormSubmit"]:hover,
        html body [data-testid="stFormSubmitButton"] button[kind="primary"]:hover {{
            background-color: var(--active-pill-bg) !important;
            color: var(--active-pill-fg) !important;
            border-color: var(--active-pill-bg) !important;
            filter: brightness(1.06);
        }}
        .stSelectbox label, .stSlider label, .stTextInput label, .stTextArea label, .stMultiSelect label {{
            color: var(--on-surface) !important;
        }}
        html body [data-testid="stTextInputRootElement"],
        html body [data-testid="stTextInputRootElement"] > div,
        html body [data-testid="stTextAreaRootElement"],
        html body [data-testid="stTextAreaRootElement"] > div,
        html body div[data-baseweb="input"],
        html body div[data-baseweb="base-input"],
        html body div[data-baseweb="textarea"] {{
            background-color: var(--card-bg) !important;
            color: var(--on-surface) !important;
            border-color: var(--outline-variant) !important;
            border-radius: var(--radius-default) !important;
        }}
        html body [data-testid="stTextInputRootElement"],
        html body [data-testid="stTextAreaRootElement"],
        html body div[data-baseweb="select"] > div {{
            border: 1px solid var(--outline-variant) !important;
            border-radius: var(--radius-default) !important;
        }}
        html body [data-testid="stTextInputField"],
        html body [data-testid="stTextInputRootElement"] input,
        html body [data-testid="stTextAreaRootElement"] textarea,
        html body div[data-baseweb="input"] input,
        html body div[data-baseweb="base-input"] input,
        html body div[data-baseweb="textarea"] textarea {{
            background-color: var(--card-bg) !important;
            color: var(--on-surface) !important;
            -webkit-text-fill-color: var(--on-surface) !important;
            caret-color: var(--on-surface) !important;
        }}
        html body [data-testid="stSelectbox"] div[data-baseweb="select"],
        html body [data-testid="stSelectbox"] div[data-baseweb="select"] > div,
        html body [data-testid="stSelectbox"] div[data-baseweb="select"] > div > div,
        html body div[data-baseweb="select"] > div,
        html body div[data-baseweb="select"] > div > div {{
            background-color: var(--card-bg) !important;
            color: var(--on-surface) !important;
        }}
        html body [data-testid="stTextInputRootElement"]:focus-within,
        html body [data-testid="stTextAreaRootElement"]:focus-within,
        html body div[data-baseweb="select"] > div:focus-within {{
            border-color: var(--cyan-accent) !important;
            box-shadow: 0 0 0 1px var(--cyan-accent) !important;
        }}
        html body div[data-baseweb="select"] span,
        html body div[data-baseweb="select"] div,
        html body div[data-baseweb="select"] input {{
            color: var(--on-surface) !important;
            -webkit-text-fill-color: var(--on-surface) !important;
        }}
        html body div[data-baseweb="select"] input {{
            background-color: transparent !important;
        }}
        html body [data-testid="stTextInputRootElement"] input::placeholder,
        html body [data-testid="stTextAreaRootElement"] textarea::placeholder {{
            color: var(--on-surface-variant) !important;
            -webkit-text-fill-color: var(--on-surface-variant) !important;
            opacity: 1 !important;
        }}
        html body div[data-testid="stSelectbox"] div:has(> input) {{
            background-color: var(--card-bg) !important;
            color: var(--on-surface) !important;
            border: 1px solid var(--outline-variant) !important;
            border-radius: var(--radius-default) !important;
        }}
        html body div[data-testid="stSelectbox"] div:has(> input):focus-within {{
            border-color: var(--cyan-accent) !important;
            box-shadow: 0 0 0 1px var(--cyan-accent) !important;
        }}
        html body div[data-testid="stSelectbox"] input {{
            background-color: transparent !important;
            color: var(--on-surface) !important;
            -webkit-text-fill-color: var(--on-surface) !important;
            caret-color: var(--on-surface) !important;
        }}
        html body div[data-testid="stSelectbox"] button,
        html body div[data-testid="stSelectbox"] button svg {{
            background-color: transparent !important;
            border: none !important;
            color: var(--on-surface-variant) !important;
        }}
        html body [data-testid="stSelectboxVirtualDropdown"],
        html body [data-testid="stSelectboxVirtualDropdown"] ul,
        html body [data-testid="stSelectboxVirtualDropdown"] [role="option"] {{
            background-color: var(--card-bg) !important;
            color: var(--on-surface) !important;
            border-color: var(--outline-variant) !important;
        }}
        html body [data-testid="stSelectboxVirtualDropdown"] [data-item-hl] {{
            color: var(--on-surface) !important;
        }}
        html body [data-testid="stSelectboxVirtualDropdown"] [data-hovered] [data-item-hl],
        html body [data-testid="stSelectboxVirtualDropdown"] [data-focused] [data-item-hl],
        html body [data-testid="stSelectboxVirtualDropdown"] [aria-selected="true"] [data-item-hl] {{
            background-color: var(--surface-container) !important;
            color: var(--on-surface) !important;
        }}
        html body [data-baseweb="select"] svg {{
            fill: var(--on-surface-variant) !important;
            color: var(--on-surface-variant) !important;
        }}
        html body [data-baseweb="popover"],
        html body [data-baseweb="popover"] > div,
        html body [data-baseweb="menu"],
        html body ul[role="listbox"],
        html body [data-testid="stSelectboxVirtualDropdown"] {{
            background-color: var(--card-bg) !important;
            color: var(--on-surface) !important;
            border-color: var(--outline-variant) !important;
        }}
        html body [data-baseweb="menu"] li,
        html body [role="option"],
        html body [role="option"] * {{
            background-color: transparent !important;
            color: var(--on-surface) !important;
        }}
        html body [role="option"]:hover,
        html body [aria-selected="true"][role="option"] {{
            background-color: var(--surface-container) !important;
        }}
        [data-testid="stExpander"] {{
            background-color: var(--surface-low) !important;
            border: 1px solid var(--outline-variant) !important;
            border-radius: var(--radius-md) !important;
            color: var(--on-surface) !important;
        }}
        [data-testid="stExpander"] summary,
        [data-testid="stExpander"] summary *,
        [data-testid="stExpanderDetails"],
        [data-testid="stExpanderDetails"] * {{
            color: var(--on-surface) !important;
        }}
        [data-testid="stAlert"] {{
            background-color: var(--surface-low) !important;
            border-color: var(--outline-variant) !important;
            color: var(--on-surface) !important;
        }}
        [data-testid="stAlert"] * {{
            color: var(--on-surface) !important;
        }}
        [data-testid="stCaptionContainer"],
        [data-testid="stCaptionContainer"] * {{
            color: var(--on-surface-variant) !important;
        }}
        [data-baseweb="tab-list"] button,
        [data-baseweb="tab-list"] button * {{
            color: var(--on-surface-variant) !important;
        }}
        [data-baseweb="tab-list"] button[aria-selected="true"],
        [data-baseweb="tab-list"] button[aria-selected="true"] * {{
            color: var(--primary) !important;
        }}
        [data-testid="stSidebar"] {{
            background-color: var(--surface-low) !important;
            border-right: 1px solid var(--outline-variant) !important;
        }}
        [data-testid="stSidebar"] * {{
            color: var(--on-surface);
        }}
        div.stButton > button:disabled,
        div.stDownloadButton > button:disabled {{
            opacity: 0.55 !important;
            cursor: not-allowed !important;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_stitch_header() -> None:
    """Recreate the Stitch header: logo & name on the left, theme toggle on the right."""
    if "theme" not in st.session_state:
        st.session_state["theme"] = "dark"

    is_dark = _active_theme_name() == "dark"
    toggle_label = "☀️ Light mode" if is_dark else "🌙 Dark mode"

    col_left, col_right = st.columns([5, 1.3], vertical_alignment="center")
    with col_left:
        st.markdown(
            """
            <div class="ssr-brand">
                <div class="ssr-logo-circle">
                    <span class="material-symbols-outlined" aria-hidden="true">radar</span>
                </div>
                <span class="ssr-brand-name">Student Support Radar</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col_right:
        if st.button(toggle_label, key="ssr_theme_toggle", use_container_width=True):
            st.session_state["theme"] = "light" if is_dark else "dark"
            st.rerun()

    st.markdown(
        '<div style="border-bottom: 1px solid var(--outline-variant); margin: 0.25rem 0 1rem 0;"></div>',
        unsafe_allow_html=True,
    )


def style_plotly_fig(fig: go.Figure, height: int = 260) -> go.Figure:
    """Apply active Stitch theme styling, no gridlines, and tight margins."""
    t = _theme_tokens()
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=t["on_surface"], family="Radio Canada Big, sans-serif", size=12),
        height=height,
        margin=dict(l=14, r=14, t=36, b=14),
    )
    fig.update_xaxes(showgrid=False, zeroline=False)
    fig.update_yaxes(showgrid=False, zeroline=False)
    return fig


def _band_color(band: str) -> str:
    """Return the shared hex colour for High / Medium / Low risk bands."""
    return {"High": COLOR_HIGH, "Medium": COLOR_MEDIUM, "Low": COLOR_LOW}.get(band, COLOR_MUTED)


ALLOWED_REASON_MAP = [
    ("Attendance", lambda r: float(r["Attendance"]) < 80, "low attendance"),
    ("Hours_Studied", lambda r: float(r["Hours_Studied"]) < 20, "few study hours"),
    ("Tutoring_Sessions", lambda r: float(r["Tutoring_Sessions"]) == 0, "no tutoring"),
    ("Access_to_Resources", lambda r: str(r["Access_to_Resources"]) == "Low", "limited resources"),
    ("Internet_Access", lambda r: str(r["Internet_Access"]) == "No", "no internet access"),
    ("Motivation_Level", lambda r: str(r["Motivation_Level"]) == "Low", "low motivation"),
    ("Parental_Involvement", lambda r: str(r["Parental_Involvement"]) == "Low", "low parental involvement"),
    ("Learning_Disabilities", lambda r: str(r["Learning_Disabilities"]) == "Yes", "learning difficulty"),
    ("Sleep_Hours", lambda r: float(r["Sleep_Hours"]) < 6, "little sleep"),
]


def format_allowed_reasons(shap_row: pd.Series, raw_row: pd.Series, max_items: int = 3) -> str:
    """Return up to 3 real reasons strictly from the allowed plain-language vocabulary."""
    ranked = sorted(
        ALLOWED_REASON_MAP,
        key=lambda item: float(shap_row.get(item[0], 0.0)),
        reverse=True,
    )
    reasons = [
        phrase
        for col, risky_fn, phrase in ranked
        if float(shap_row.get(col, 0.0)) > 0 and risky_fn(raw_row)
    ]
    if not reasons:
        reasons = [phrase for col, _, phrase in ranked if float(shap_row.get(col, 0.0)) > 0]
    if not reasons:
        reasons = [phrase for _, risky_fn, phrase in ranked if risky_fn(raw_row)]
    return ", ".join(reasons[:max_items]) if reasons else "low attendance"


ALLOWED_PLAN_MAP = {
    "Attendance counselling / mentor": "raise attendance",
    "Study-skills coaching": "add study hours",
    "Assign tutoring": "add tutoring",
    "Counselling / peer mentoring": "motivation check-in",
    "Library, device or data support": "improve access to resources",
    "Parent-teacher meeting": "motivation check-in",
    "Advisor check-in": "counsellor referral",
}


def format_allowed_plan(plan_actions: str, plan_outcome: str) -> str:
    """Map simulated plan actions strictly to the 6 allowed plain-language plan phrases."""
    items = []
    for part in str(plan_actions).split("+"):
        mapped = ALLOWED_PLAN_MAP.get(part.strip())
        if mapped and mapped not in items:
            items.append(mapped)
    if plan_outcome == "Needs intensive support" and "counsellor referral" not in items:
        items = (items[:1] + ["counsellor referral"]) if len(items) >= 2 else (items + ["counsellor referral"])
    return ", ".join(items[:2]) if items else "counsellor referral"


def _outcome_pill(outcome: str) -> str:
    """Return a Stitch-styled Expected result badge pill (Likely to improve / Needs intensive support)."""
    t = _theme_tokens()
    if outcome == "Quick win":
        bg, fg, dot, lbl = t["risk_low_bg"], t["risk_low_fg"], COLOR_LOW, "Likely to improve"
    else:
        bg, fg, dot, lbl = t["risk_high_bg"], t["risk_high_fg"], COLOR_HIGH, "Needs intensive support"
    return (
        f'<span class="badge" style="background:{bg}; color:{fg};">'
        f'<span style="width:8px; height:8px; border-radius:9999px; background:{dot}; display:inline-block;"></span>'
        f'{lbl}</span>'
    )


def _chance_progress_stacked_html(prob: float, band: str, pct_str: str) -> str:
    """Render horizontal risk progress bar with percentage on its own line underneath."""
    fill = _band_color(band)
    width = max(5, min(100, int(round(prob * 100))))
    return (
        f'<div style="display:flex; flex-direction:column; align-items:flex-start; gap:0.22rem;">'
        f'<div style="width:100%; max-width:86px; height:6px; border-radius:9999px; background:var(--surface-highest); overflow:hidden;">'
        f'<div style="width:{width}%; height:100%; border-radius:9999px; background:{fill};"></div>'
        f'</div>'
        f'<span style="font-size:13px; font-weight:600; line-height:1.2; font-variant-numeric:tabular-nums;">{pct_str}</span>'
        f'</div>'
    )


def _chance_progress_html(prob: float, band: str, pct_str: str) -> str:
    """Render Stitch horizontal risk progress bar + percentage."""
    fill = _band_color(band)
    width = max(5, min(100, int(round(prob * 100))))
    return (
        f'<div style="display:flex; align-items:center; gap:0.5rem;">'
        f'<div style="width:72px; height:6px; border-radius:9999px; background:var(--surface-highest); overflow:hidden; flex-shrink:0;">'
        f'<div style="width:{width}%; height:100%; border-radius:9999px; background:{fill};"></div>'
        f'</div>'
        f'<span style="font-weight:600; font-size:0.88rem; font-variant-numeric:tabular-nums;">{pct_str}</span>'
        f'</div>'
    )


def _band_pill(band: str, suffix: str = "") -> str:
    """Return a Stitch-styled coloured pill badge with status dot for a risk level."""
    t = _theme_tokens()
    dot = _band_color(band)
    if band == "High":
        bg, fg = t["risk_high_bg"], t["risk_high_fg"]
    elif band == "Medium":
        bg, fg = t["risk_medium_bg"], t["risk_medium_fg"]
    else:
        bg, fg = t["risk_low_bg"], t["risk_low_fg"]
    return (
        f'<span class="badge" style="background:{bg}; color:{fg};">'
        f'<span style="width:8px; height:8px; border-radius:9999px; background:{dot}; display:inline-block;"></span>'
        f'{band}{suffix}</span>'
    )


def _style_band_cell(val: str) -> str:
    """Apply risk colour to Risk level table cells."""
    return f"color: {_band_color(str(val))}; font-weight: 600;"


def _style_outcome_cell(val: str) -> str:
    """Apply risk colour to Expected result table cells."""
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


def make_risk_gauge(
    risk_score: float,
    threshold: float = 0.71,
    title_text: str = "Chance of falling behind",
    height: int = 240,
    value_font_size: int = 32,
    use_cyan_low: bool = False,
) -> go.Figure:
    """Create a Stitch-themed Plotly gauge displaying >99% / <1% at the extremes."""
    t = _theme_tokens()
    low_fill = COLOR_ACCENT if use_cyan_low else COLOR_LOW
    low_step = "rgba(6, 182, 212, 0.22)" if use_cyan_low else "rgba(34, 197, 94, 0.22)"
    bar_color = COLOR_HIGH if risk_score >= threshold else (COLOR_MEDIUM if risk_score >= 0.05 else low_fill)
    fig = go.Figure(
        go.Indicator(
            mode="gauge",
            value=round(risk_score * 100, 1),
            title={"text": title_text, "font": {"size": 14, "color": t["on_surface_variant"]}},
            gauge={
                "axis": {"range": [0, 100], "showticklabels": False, "ticks": "", "tickvals": []},
                "bar": {"color": bar_color},
                "bgcolor": t["surface_low"],
                "steps": [
                    {"range": [0, 5], "color": low_step},
                    {"range": [5, threshold * 100], "color": "rgba(245, 158, 11, 0.22)"},
                    {"range": [threshold * 100, 100], "color": "rgba(239, 68, 68, 0.25)"},
                ],
                "threshold": {
                    "line": {"color": COLOR_HIGH, "width": 3},
                    "thickness": 0.8,
                    "value": threshold * 100,
                },
            },
        )
    )
    fig.add_annotation(
        text=f"<b>{format_risk_pct(risk_score)}</b>",
        x=0.5,
        y=0.14,
        yanchor="bottom",
        xref="paper",
        yref="paper",
        showarrow=False,
        font=dict(size=value_font_size, color=t["on_surface"], family="Red Hat Text, sans-serif"),
    )
    return style_plotly_fig(fig, height=height)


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


def _render_driver_and_action_cards(student_row: pd.Series, use_cyan_only: bool = False) -> None:
    """Render top-3 drivers (with relative bar, no raw numbers) and clean action cards."""
    parsed = parse_drivers_text(str(student_row["top_3_drivers"]))
    max_abs = max((abs(d["value"]) for d in parsed), default=1.0) or 1.0
    good_color = COLOR_ACCENT if use_cyan_only else COLOR_LOW

    st.markdown(f"**{pretty('top_3_drivers')}**")
    rows_html = []
    for drv in parsed:
        if drv["is_context"]:
            rows_html.append(
                '<div class="driver-row" style="color:var(--on-surface-variant); font-size:0.88rem;">'
                f'<span>{drv["label"]}</span>'
                '<span style="float:right; font-size:0.8rem;">context only</span>'
                '</div>'
            )
        else:
            direction = "raises risk" if drv["value"] >= 0 else "lowers risk"
            bar_color = COLOR_HIGH if drv["value"] >= 0 else good_color
            pct_width = max(12, int(round(abs(drv["value"]) / max_abs * 100)))
            rows_html.append(
                '<div class="driver-row">'
                '<div style="display:flex; justify-content:space-between; font-size:0.9rem;">'
                f'<span style="color:var(--on-surface); font-weight:500;">{drv["label"]}</span>'
                f'<span style="color:{bar_color}; font-size:0.82rem; font-weight:600;">{direction}</span>'
                '</div>'
                '<div class="driver-bar-track">'
                f'<div style="width:{pct_width}%; height:100%; background:{bar_color}; border-radius:4px;"></div>'
                '</div>'
                '</div>'
            )
    st.markdown(f'<div class="ui-card">{"".join(rows_html)}</div>', unsafe_allow_html=True)

    st.markdown(f"**{pretty('recommended_actions')}**")
    actions = [a.strip() for a in str(student_row["recommended_actions"]).split("|") if a.strip()]
    for act in actions:
        reason = ACTION_REASONS.get(act, "Triggered by top actionable risk factor.")
        st.markdown(
            f'<div class="ui-card" style="padding:0.65rem 0.9rem; margin-bottom:0.45rem; border-left:3px solid var(--cyan-accent);">'
            f'<div style="font-weight:600; font-size:0.94rem;">{act}</div>'
            f'<div style="font-size:0.82rem; color:var(--on-surface-variant);">{reason}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )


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
        "approved_time": datetime.now().strftime("%H:%M:%S"),
    }
    existing = [c for c in st.session_state.get("approved_cases", []) if c["student_id"] != entry["student_id"]]
    existing.append(entry)
    st.session_state["approved_cases"] = existing


def _chat_outcome_badge(outcome: str) -> str:
    """Render an Expected result pill for Ask Assistant using cyan (not green) for positive outcomes."""
    t = _theme_tokens()
    if outcome == "Quick win":
        return (
            f'<span class="badge" style="background:{t["primary_container"]}; color:{t["on_primary_container"]};">'
            f'<span style="width:8px; height:8px; border-radius:9999px; background:{COLOR_ACCENT}; display:inline-block;"></span>'
            'Likely to improve</span>'
        )
    return _outcome_pill(outcome)


def _chat_band_pill(band: str) -> str:
    """Render a Risk level pill for Ask Assistant using cyan (not green) for Low band."""
    if band == "Low":
        t = _theme_tokens()
        return (
            f'<span class="badge" style="background:{t["primary_container"]}; color:{t["on_primary_container"]};">'
            f'<span style="width:8px; height:8px; border-radius:9999px; background:{COLOR_ACCENT}; display:inline-block;"></span>'
            'Low chance</span>'
        )
    return _band_pill(band, suffix=" chance")


def _followup_chips_for_result(payload: dict) -> list[str]:
    """Return contextual follow-up chips for an assistant reply."""
    tool = payload.get("tool", "help")
    data = payload.get("data", {})
    if "error" in payload:
        return ["Summarise the cohort", "Why is student 5515 at risk?"]
    if tool == "cohort_summary":
        return [
            "Show 5 high-risk students likely to improve",
            "Why is student 5515 at risk?",
            "Check fairness across subgroups",
        ]
    if tool == "explain_student" and isinstance(data, dict) and "student_id" in data:
        sid = int(data["student_id"])
        return [
            f"What is the plan for student {sid}?",
            f"What if {sid} attended 90%?",
            f"Draft a mentor message for student {sid}",
        ]
    if tool == "plan_for_student" and isinstance(data, dict) and "student_id" in data:
        sid = int(data["student_id"])
        return [
            f"Draft a mentor message for student {sid}",
            f"What if {sid} attended 90%?",
            f"Why is student {sid} at risk?",
        ]
    if tool == "draft_message" and isinstance(data, dict) and "student_id" in data:
        sid = int(data["student_id"])
        return [
            f"What is the plan for student {sid}?",
            f"Why is student {sid} at risk?",
            "Summarise the cohort",
        ]
    if tool == "what_if" and isinstance(data, dict) and "student_id" in data:
        sid = int(data["student_id"])
        return [
            f"What is the plan for student {sid}?",
            f"Why is student {sid} at risk?",
        ]
    if tool == "list_cases":
        return [
            "Why is student 5515 at risk?",
            "What are the model metrics?",
            "Summarise the cohort",
        ]
    if tool == "model_metrics":
        return ["Check fairness across subgroups", "Summarise the cohort"]
    if tool == "fairness_summary":
        return ["What are the model metrics?", "Summarise the cohort"]
    return ["Summarise the cohort", "Why is student 5515 at risk?"]


def _resolve_student_followup(query: str, cur_sid: int | None) -> str:
    """Attach the active student ID from session state to implicit follow-up questions."""
    if cur_sid is None:
        return query
    if re.search(r"(?:student|id)\s*#?\s*-?\d+|#-?\d+", query, flags=re.IGNORECASE):
        return query
    if re.search(r"(?:what\s*if|for|about|explain)\s+\d{2,5}\b", query, flags=re.IGNORECASE) or re.fullmatch(r"\s*#?\d{1,5}\s*\??", query):
        return query
    ql = query.lower()
    if any(
        k in ql
        for k in [
            "cohort",
            "summarise",
            "summarize",
            "fairness",
            "bias",
            "metric",
            "accuracy",
            "recall",
            "show ",
            "list ",
            "weather",
            "this site",
            "this dashboard",
            "this app",
            "this tool",
            "likely to improve",
            "needs intensive support",
            "approve",
        ]
    ):
        return query
    if any(
        k in ql
        for k in [
            "their",
            "they",
            "them",
            "this student",
            "that student",
            "his",
            "her",
            "him",
            "its",
            "attendance",
            "attended",
            "study hours",
            "tutoring",
            "plan",
            "improve",
            "draft",
            "message",
            "mentor",
            "parent",
            "reason",
            "reasons",
            "factor",
            "factors",
            "driver",
            "drivers",
            "behind",
            "why",
            "score",
            "chance",
            "recommend",
            "action",
            "what about",
        ]
    ):
        return f"{query} (student {cur_sid})"
    return query


def _render_chat_payload(
    payload: dict,
    turn_idx: int,
    threshold: float,
    raw_df: pd.DataFrame,
    key_prefix: str = "ask",
) -> None:
    """Render structured tool output cards inside an assistant chat reply (cyan palette only)."""
    if "error" in payload:
        return
    tool = payload["tool"]
    data = payload["data"]
    approved_ids = {int(c["student_id"]) for c in st.session_state.get("approved_cases", [])}

    if tool == "cohort_summary":
        st.markdown(
            f"""
            <div class="ask-result-card">
                <div style="display:grid; grid-template-columns:repeat(3,1fr); gap:0.65rem; text-align:center;">
                    <div>
                        <div style="font-size:0.76rem; color:var(--on-surface-variant);">High risk</div>
                        <div style="font-size:1.25rem; font-weight:700; color:{COLOR_HIGH}; font-variant-numeric:tabular-nums;">{data['high_count']:,}</div>
                    </div>
                    <div>
                        <div style="font-size:0.76rem; color:var(--on-surface-variant);">Likely to improve</div>
                        <div style="font-size:1.25rem; font-weight:700; color:{COLOR_ACCENT}; font-variant-numeric:tabular-nums;">{data['likely_to_improve']:,}</div>
                    </div>
                    <div>
                        <div style="font-size:0.76rem; color:var(--on-surface-variant);">Needs intensive support</div>
                        <div style="font-size:1.25rem; font-weight:700; color:{COLOR_HIGH}; font-variant-numeric:tabular-nums;">{data['needs_intensive_support']:,}</div>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    elif tool == "list_cases" and len(data) > 0:
        q_show = data[
            ["priority_rank", "student_id", "risk_band", "risk_display", "top_3_drivers", "plan_actions", "risk_before_pct", "risk_after_pct", "plan_outcome"]
        ].copy()
        q_show["top_3_drivers"] = q_show["top_3_drivers"].apply(format_drivers_for_table)
        q_show["best_plan"] = q_show.apply(
            lambda r: format_allowed_plan(str(r["plan_actions"]), str(r["plan_outcome"])) + f" ({r['risk_before_pct']} -> {r['risk_after_pct']})",
            axis=1,
        )
        q_show["plan_outcome"] = q_show["plan_outcome"].map(lambda v: OUTCOME_DISPLAY.get(v, v))
        q_show = q_show.rename(columns={"risk_display": "risk_score"})[
            ["priority_rank", "student_id", "risk_band", "risk_score", "top_3_drivers", "best_plan", "plan_outcome"]
        ]
        st.dataframe(
            q_show,
            use_container_width=True,
            hide_index=True,
            column_config={c: st.column_config.Column(pretty(c)) for c in q_show.columns},
        )

    elif tool == "explain_student":
        sid = int(data["student_id"])
        with st.container(border=True):
            st.markdown(
                f'<div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:0.35rem;">'
                f'<span class="ssr-mono" style="font-weight:700; font-size:1rem;">Student #{sid}</span>'
                f'{_chat_band_pill(str(data["risk_band"]))}'
                f'</div>',
                unsafe_allow_html=True,
            )
            c1, c2 = st.columns([0.95, 1.35])
            with c1:
                st.plotly_chart(
                    make_risk_gauge(float(data["risk_score"]), threshold, height=185, value_font_size=24, use_cyan_low=True),
                    use_container_width=True,
                    config={"displayModeBar": False},
                    key=f"{key_prefix}_gauge_{turn_idx}",
                )
            with c2:
                _render_driver_and_action_cards(pd.Series(data), use_cyan_only=True)

    elif tool == "plan_for_student":
        sid = int(data["student_id"])
        is_approved = sid in approved_ids
        with st.container(border=True):
            st.markdown(
                f'<div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:0.35rem;">'
                f'<span class="ssr-mono" style="font-weight:700; font-size:1rem;">Student #{sid}</span>'
                f'{_chat_outcome_badge(str(data["plan_outcome"]))}'
                f'</div>',
                unsafe_allow_html=True,
            )
            g1, g2 = st.columns(2)
            with g1:
                st.plotly_chart(
                    make_risk_gauge(float(data["risk_before"]), threshold, title_text="Now", height=160, value_font_size=22, use_cyan_low=True),
                    use_container_width=True,
                    config={"displayModeBar": False},
                    key=f"{key_prefix}_plan_before_{turn_idx}",
                )
            with g2:
                st.plotly_chart(
                    make_risk_gauge(float(data["risk_after"]), threshold, title_text="After plan", height=160, value_font_size=22, use_cyan_low=True),
                    use_container_width=True,
                    config={"displayModeBar": False},
                    key=f"{key_prefix}_plan_after_{turn_idx}",
                )
            for line in _build_plan_action_lines(str(data["plan_actions"]), str(data["plan_outcome"])):
                st.markdown(
                    f'<div style="display:flex; align-items:center; gap:0.45rem; margin-bottom:0.25rem;">'
                    f'<span class="material-symbols-outlined" style="font-size:17px; color:var(--cyan-accent);" aria-hidden="true">check_circle</span>'
                    f'<span style="font-size:0.88rem;">{line}</span>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
            if data.get("approvable") and data.get("case_row") is not None:
                if st.button(
                    "Approved ✓" if is_approved else "Approve this plan",
                    type="primary",
                    disabled=is_approved,
                    key=f"{key_prefix}_approve_plan_{turn_idx}",
                    use_container_width=True,
                ):
                    case_row = data["case_row"]
                    msg_text = draft_outreach(case_row, audience="mentor", raw_row=raw_df.iloc[sid])
                    _approve_case_entry(case_row, "mentor", msg_text)
                    st.rerun(scope="app")
            st.markdown(
                '<div style="font-size:0.78rem; color:var(--on-surface-variant); text-align:center; margin-top:0.2rem;">'
                'Model-estimated impact, not a guaranteed outcome.</div>',
                unsafe_allow_html=True,
            )

    elif tool == "draft_message":
        sid = int(data["student_id"])
        is_approved = sid in approved_ids
        st.markdown(
            f'<div class="ask-result-card" style="border-left:3px solid var(--cyan-accent);">'
            f'<div style="font-size:0.78rem; color:var(--on-surface-variant); margin-bottom:0.3rem;">Audience: {str(data["audience"]).capitalize()}</div>'
            f'<div style="font-size:0.9rem;">{data["message"]}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )
        if data.get("approvable") and data.get("case_row") is not None:
            if st.button(
                "Approved ✓" if is_approved else "Approve this plan",
                type="primary",
                disabled=is_approved,
                key=f"{key_prefix}_approve_draft_{turn_idx}",
                use_container_width=True,
            ):
                _approve_case_entry(data["case_row"], data["audience"], data["message"])
                st.rerun(scope="app")

    elif tool == "what_if":
        delta_color = COLOR_ACCENT if data["after_prob"] < data["before_prob"] else COLOR_HIGH
        st.markdown(
            f"""
            <div class="ask-result-card">
                <div style="font-size:0.82rem; color:var(--on-surface-variant);">Before &rarr; After ({data['applied_text']})</div>
                <div style="font-size:1.3rem; font-weight:700; margin-top:0.2rem;">
                    {data['before_pct']} ({data['before_band']}) &rarr;
                    <span style="color:{delta_color};">{data['after_pct']} ({data['after_band']})</span>
                </div>
                <div style="font-size:0.78rem; color:var(--on-surface-variant); margin-top:0.25rem;">Model-estimated impact, not a guaranteed outcome.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    elif tool == "model_metrics":
        tm = data["test"]
        bm = data["baseline"]
        st.markdown(
            f"""
            <div class="ask-result-card">
                <div style="display:grid; grid-template-columns:1fr 1fr; gap:0.75rem;">
                    <div>
                        <div style="font-size:0.78rem; font-weight:600; color:var(--cyan-accent);">{data['best_model']}</div>
                        <div style="font-size:0.86rem; margin-top:0.2rem;">Recall: <b>{tm['recall']:.3f}</b> · Precision: <b>{tm['precision']:.3f}</b></div>
                        <div style="font-size:0.86rem;">F1: <b>{tm['f1']:.3f}</b> · ROC-AUC: <b>{tm['roc_auc']:.3f}</b></div>
                    </div>
                    <div>
                        <div style="font-size:0.78rem; font-weight:600; color:var(--on-surface-variant);">Attendance &lt; 75 baseline</div>
                        <div style="font-size:0.86rem; margin-top:0.2rem;">Recall: <b>{bm['recall']:.3f}</b> · Precision: <b>{bm['precision']:.3f}</b></div>
                        <div style="font-size:0.86rem;">F1: <b>{bm['f1']:.3f}</b></div>
                    </div>
                </div>
            </div>
            <div style="font-size:0.76rem; color:var(--on-surface-variant); margin-top:0.25rem;">Based on the model's test results.</div>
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


def _render_sidebar_filters(merged_df: pd.DataFrame) -> pd.DataFrame:
    """Shared cohort filters in collapsed sidebar so all pages share filter state cleanly."""
    st.sidebar.header("Cohort Filters")
    selected_bands = st.sidebar.multiselect(
        pretty("risk_band"),
        options=["High", "Medium", "Low"],
        default=["High", "Medium", "Low"],
        key="filter_bands",
    )
    selected_schools = st.sidebar.multiselect(
        pretty("School_Type"),
        options=sorted(merged_df["School_Type"].unique().tolist()),
        default=sorted(merged_df["School_Type"].unique().tolist()),
        key="filter_schools",
    )
    selected_ld = st.sidebar.multiselect(
        pretty("Learning_Disabilities"),
        options=sorted(merged_df["Learning_Disabilities"].unique().tolist()),
        default=sorted(merged_df["Learning_Disabilities"].unique().tolist()),
        key="filter_ld",
    )
    return merged_df[
        merged_df["risk_band"].isin(selected_bands)
        & merged_df["School_Type"].isin(selected_schools)
        & merged_df["Learning_Disabilities"].isin(selected_ld)
    ].sort_values("risk_score", ascending=False)


def _page_header(title: str, subtitle: str) -> None:
    """Render consistent Stitch page title, subtitle, and subtle proxy note."""
    st.markdown(f'<div class="ssr-page-title">{title}</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="ssr-page-sub">{subtitle}</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="ssr-proxy-note">Risk is based on exam scores, an early warning sign of dropout.</div>',
        unsafe_allow_html=True,
    )


# ----------------------------------------------------------------------
# PAGES FOR st.navigation
# ----------------------------------------------------------------------
def page_overview() -> None:
    """Overview page matching Stitch overview_light / overview_dark using real src/ and models/ data."""
    raw_df, merged_df, shap_df, _ = load_dashboard_data()
    queue_df = load_case_queue()
    _render_sidebar_filters(merged_df)

    st.markdown('<div class="ssr-page-title">Who needs support right now</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="ssr-page-sub">Plain-language summary of students who may be falling behind, '
        'why it is happening, and how you can help.</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="ssr-proxy-note">Risk is based on exam scores, an early warning sign of dropout.</div>',
        unsafe_allow_html=True,
    )

    quick_win_count = int((queue_df["plan_outcome"] == "Quick win").sum())
    intensive_count = int((queue_df["plan_outcome"] == "Needs intensive support").sum())
    queue_total = len(queue_df)
    approved_count = len(st.session_state.get("approved_cases", []))

    # 4-Card Summary Strip (equal height, no Priority/Watch/Active badges)
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown(
            f"""
            <div class="ssr-kpi-card">
                <div style="display:flex; align-items:center; gap:0.5rem;">
                    <span style="width:9px; height:9px; border-radius:9999px; background:{COLOR_HIGH}; flex-shrink:0; display:inline-block;"></span>
                    <span class="ssr-kpi-title">Need intensive support</span>
                </div>
                <div class="ssr-kpi-value">{intensive_count:,}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k2:
        st.markdown(
            f"""
            <div class="ssr-kpi-card">
                <div style="display:flex; align-items:center; gap:0.5rem;">
                    <span style="width:9px; height:9px; border-radius:9999px; background:{COLOR_LOW}; flex-shrink:0; display:inline-block;"></span>
                    <span class="ssr-kpi-title">Likely to improve with support</span>
                </div>
                <div class="ssr-kpi-value">{quick_win_count:,}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k3:
        st.markdown(
            f"""
            <div class="ssr-kpi-card">
                <div style="display:flex; align-items:center; gap:0.5rem;">
                    <span class="ssr-kpi-title">In the action queue</span>
                </div>
                <div class="ssr-kpi-value">{queue_total:,}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k4:
        st.markdown(
            f"""
            <div class="ssr-kpi-card">
                <div style="display:flex; align-items:center; justify-content:space-between; gap:0.5rem;">
                    <span class="ssr-kpi-title">Plans approved</span>
                    <span class="material-symbols-outlined" style="color:var(--primary); font-size:20px;" aria-hidden="true">task_alt</span>
                </div>
                <div class="ssr-kpi-value">{approved_count:,} of {queue_total:,}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown('<div style="height: 1.25rem;"></div>', unsafe_allow_html=True)

    # Priority Student List header + All / High chance / Medium chance pill buttons
    if "overview_risk_pill" not in st.session_state:
        st.session_state["overview_risk_pill"] = "All"

    sorted_q = sort_case_queue(queue_df, "Quick wins first")
    hdr_left, hdr_right = st.columns([2.8, 2.2], vertical_alignment="center")
    with hdr_right:
        p1, p2, p3 = st.columns([0.85, 1.15, 1.3], gap="small")
        for col_btn, pill_lbl in [(p1, "All"), (p2, "High chance"), (p3, "Medium chance")]:
            is_active = st.session_state["overview_risk_pill"] == pill_lbl
            if col_btn.button(
                pill_lbl,
                key=f"ov_pill_{pill_lbl}",
                type="primary" if is_active else "secondary",
                use_container_width=True,
            ):
                st.session_state["overview_risk_pill"] = pill_lbl
                st.rerun()

    active_pill = st.session_state["overview_risk_pill"]
    if active_pill == "High chance":
        sorted_q = sorted_q[sorted_q["risk_band"] == "High"]
    elif active_pill == "Medium chance":
        sorted_q = sorted_q[sorted_q["risk_band"] == "Medium"]
    shown_q = sorted_q.head(5)

    with hdr_left:
        st.markdown(
            f'<div style="display:flex; align-items:baseline; gap:0.85rem; flex-wrap:wrap;">'
            f'<span class="ssr-headline" style="font-size:1.375rem; font-weight:600;">Students to check in with</span>'
            f'<span style="font-size:0.85rem; color:var(--on-surface-variant); font-variant-numeric:tabular-nums;">'
            f'Showing {len(shown_q)} of {len(sorted_q):,}</span>'
            f'</div>',
            unsafe_allow_html=True,
        )

    for idx_row, (_, row) in enumerate(shown_q.iterrows()):
        sid = int(row["student_id"])
        reasons_text = format_allowed_reasons(shap_df.iloc[sid], raw_df.iloc[sid], max_items=3)
        card_border = f"2px solid {COLOR_ACCENT}" if idx_row == 0 else "1px solid var(--outline-variant)"

        c_info, c_btn = st.columns([4.6, 1.8], vertical_alignment="center")
        with c_info:
            st.markdown(
                f'<div class="ui-card" style="border:{card_border}; margin-bottom:0; padding:0.95rem 1.15rem;">'
                f'<div style="display:flex; align-items:center; gap:0.55rem; flex-wrap:wrap;">'
                f'<span class="ssr-mono" style="font-weight:600; font-size:1rem;">Student #{sid}</span>'
                f'{_band_pill(str(row["risk_band"]), suffix=" chance")}'
                f'</div>'
                f'<div style="font-size:0.86rem; color:var(--on-surface-variant); margin-top:0.3rem;">{reasons_text}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )
        with c_btn:
            b_view, b_draft = st.columns([0.85, 1.25], gap="small")
            if b_view.button("View", key=f"ov_view_{sid}", type="secondary", use_container_width=True):
                st.session_state["selected_student_id"] = sid
                st.switch_page(PAGE_DETAIL)
            btn_type = "primary" if idx_row == 0 else "secondary"
            if b_draft.button("✉ Draft message", key=f"ov_draft_{sid}", type=btn_type, use_container_width=True):
                st.session_state["agent_case_select"] = sid
                st.switch_page(PAGE_QUEUE)
        st.markdown('<div style="height: 0.55rem;"></div>', unsafe_allow_html=True)


def page_students() -> None:
    """Students page matching Stitch students/light & dark using real High + Medium queue data."""
    raw_df, merged_df, shap_df, _ = load_dashboard_data()
    queue_df = load_case_queue()
    _render_sidebar_filters(merged_df)

    st.markdown('<div class="ssr-page-title">Find the students who need support</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="ssr-page-sub">Search, filter and open any student to see why they are flagged.</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="ssr-proxy-note">Risk is based on exam scores, an early warning sign of dropout.</div>',
        unsafe_allow_html=True,
    )

    # Persistent filter state across Student Detail navigation
    if "st_search_val" not in st.session_state:
        st.session_state["st_search_val"] = ""
    if "st_risk_pill" not in st.session_state:
        st.session_state["st_risk_pill"] = "All"
    if "st_outcome_pill" not in st.session_state:
        st.session_state["st_outcome_pill"] = None
    if "st_sort_val" not in st.session_state:
        st.session_state["st_sort_val"] = "Quick wins first"
    if "st_page_num" not in st.session_state:
        st.session_state["st_page_num"] = 1

    # Merge raw unrounded risk_score for accurate progress bars and CSV export
    raw_score_map = merged_df.set_index("student_id")["risk_score"]
    work = queue_df.copy()
    work["raw_risk_score"] = work["student_id"].map(raw_score_map).astype(float)

    # Row 1 Controls: Search box + Sort dropdown + Download CSV
    c_search, c_sort, c_dl = st.columns([2.5, 1.3, 1.2], vertical_alignment="center")
    with c_search:
        search_val = st.text_input(
            "Search by student number",
            value=st.session_state["st_search_val"],
            placeholder="Search by student number, for example 5515",
            label_visibility="collapsed",
            key="_w_students_search",
        )
    with c_sort:
        sort_val = st.selectbox(
            "Sort students",
            options=["Quick wins first", "Highest risk"],
            index=["Quick wins first", "Highest risk"].index(st.session_state["st_sort_val"]),
            label_visibility="collapsed",
            key="_w_students_sort",
        )

    if search_val != st.session_state["st_search_val"] or sort_val != st.session_state["st_sort_val"]:
        st.session_state["st_page_num"] = 1
    st.session_state["st_search_val"] = search_val
    st.session_state["st_sort_val"] = sort_val

    # Row 2 Controls: Pill filters (Risk level group + Expected result group)
    p_cols = st.columns([0.65, 1.0, 1.15, 0.25, 1.35, 1.55], gap="small")
    for col_obj, pill_lbl in [(p_cols[0], "All"), (p_cols[1], "High chance"), (p_cols[2], "Medium chance")]:
        active = st.session_state["st_risk_pill"] == pill_lbl
        if col_obj.button(
            pill_lbl,
            key=f"st_risk_btn_{pill_lbl}",
            type="primary" if active else "secondary",
            use_container_width=True,
        ):
            st.session_state["st_risk_pill"] = pill_lbl
            st.session_state["st_page_num"] = 1
            st.rerun()

    for col_obj, out_lbl in [
        (p_cols[4], "Likely to improve"),
        (p_cols[5], "Needs intensive support"),
    ]:
        active = st.session_state["st_outcome_pill"] == out_lbl
        if col_obj.button(
            out_lbl,
            key=f"st_out_btn_{out_lbl}",
            type="primary" if active else "secondary",
            use_container_width=True,
        ):
            st.session_state["st_outcome_pill"] = None if active else out_lbl
            st.session_state["st_page_num"] = 1
            st.rerun()

    # Apply sort & filters (High and Medium queue only)
    work = sort_case_queue(work, sort_val)
    work["raw_risk_score"] = work["student_id"].map(raw_score_map).astype(float)

    clean_q = search_val.strip().lstrip("#")
    not_a_student_num = clean_q.isdigit() and int(clean_q) not in raw_df.index

    if clean_q:
        work = work[work["student_id"].astype(str).str.contains(clean_q, regex=False)]
    if st.session_state["st_risk_pill"] == "High chance":
        work = work[work["risk_band"] == "High"]
    elif st.session_state["st_risk_pill"] == "Medium chance":
        work = work[work["risk_band"] == "Medium"]
    if st.session_state["st_outcome_pill"] == "Likely to improve":
        work = work[work["plan_outcome"] == "Quick win"]
    elif st.session_state["st_outcome_pill"] == "Needs intensive support":
        work = work[work["plan_outcome"] == "Needs intensive support"]

    # CSV download preserves exact raw column names
    display_cols = ["student_id", "risk_score", "risk_band", "top_3_drivers", "recommended_actions"]
    csv_ids = work["student_id"].tolist()
    csv_df = merged_df.set_index("student_id").loc[csv_ids].reset_index()[display_cols] if csv_ids else merged_df.iloc[0:0][display_cols]
    with c_dl:
        st.download_button(
            label="Download list (CSV)",
            data=csv_df.to_csv(index=False).encode("utf-8"),
            file_name="filtered_at_risk_students.csv",
            mime="text/csv",
            type="secondary",
            use_container_width=True,
        )

    st.markdown('<div style="height: 0.4rem;"></div>', unsafe_allow_html=True)

    # Empty / Not-found states
    total_rows = len(work)
    if total_rows == 0:
        if not_a_student_num:
            st.warning(f"We could not find student {clean_q}. Check the number and try again.")
        else:
            st.markdown(
                '<div class="ui-card" style="text-align:center; padding:2rem 1rem;">'
                '<div style="font-size:1rem; color:var(--on-surface-variant);">No students match these filters.</div>'
                '</div>',
                unsafe_allow_html=True,
            )
        if st.button("Clear filters", key="students_clear_filters", type="primary"):
            st.session_state["st_search_val"] = ""
            st.session_state["st_risk_pill"] = "All"
            st.session_state["st_outcome_pill"] = None
            st.session_state["st_page_num"] = 1
            st.rerun()
        return

    # 8 rows per page pagination
    page_size = 8
    max_page = max(1, (total_rows - 1) // page_size + 1)
    cur_page = max(1, min(int(st.session_state["st_page_num"]), max_page))
    st.session_state["st_page_num"] = cur_page
    start = (cur_page - 1) * page_size
    page_df = work.iloc[start : start + page_size]

    # Table Header
    col_widths = [1.05, 1.3, 1.05, 2.05, 1.75, 1.45, 0.7]
    h_cols = st.columns(col_widths, vertical_alignment="center")
    headers = [
        "Student",
        "Chance of falling behind",
        "Risk level",
        "Main reasons",
        "Suggested plan",
        "Expected result",
        "",
    ]
    for col_obj, hdr in zip(h_cols, headers):
        col_obj.markdown(
            f'<span style="font-size:0.78rem; font-weight:600; color:var(--on-surface-variant);">{hdr}</span>',
            unsafe_allow_html=True,
        )
    st.markdown('<div style="border-bottom:1px solid var(--outline-variant); margin:0.2rem 0 0.45rem 0;"></div>', unsafe_allow_html=True)

    for _, row in page_df.iterrows():
        sid = int(row["student_id"])
        raw_prob = float(row["raw_risk_score"])
        pct_str = format_risk_pct(raw_prob)
        band = str(row["risk_band"])
        reasons_txt = format_allowed_reasons(shap_df.iloc[sid], raw_df.iloc[sid], max_items=3)
        plan_txt = format_allowed_plan(str(row["plan_actions"]), str(row["plan_outcome"]))
        out_raw = str(row["plan_outcome"])

        c1, c2, c3, c4, c5, c6, c7 = st.columns(col_widths, vertical_alignment="center")
        c1.markdown(f'<span class="ssr-mono" style="font-size:0.88rem; font-weight:500;">Student #{sid}</span>', unsafe_allow_html=True)
        c2.markdown(_chance_progress_html(raw_prob, band, pct_str), unsafe_allow_html=True)
        c3.markdown(_band_pill(band, suffix=" chance"), unsafe_allow_html=True)
        c4.markdown(f'<span style="font-size:0.86rem;">{reasons_txt}</span>', unsafe_allow_html=True)
        c5.markdown(f'<span style="font-size:0.86rem;">{plan_txt}</span>', unsafe_allow_html=True)
        c6.markdown(_outcome_pill(out_raw), unsafe_allow_html=True)
        if c7.button("View", key=f"view_student_{sid}", use_container_width=True):
            st.session_state["selected_student_id"] = sid
            st.switch_page(PAGE_DETAIL)
        st.markdown('<div style="border-bottom:1px solid var(--outline-variant); margin:0.35rem 0; opacity:0.5;"></div>', unsafe_allow_html=True)

    # Pagination Footer: "Showing 8 of 2,040" + Previous / Next
    f_left, f_prev, f_next = st.columns([4.5, 0.9, 0.9], vertical_alignment="center")
    with f_left:
        st.markdown(
            f'<span style="font-size:0.84rem; color:var(--on-surface-variant); font-variant-numeric:tabular-nums;">'
            f'Showing {len(page_df)} of {total_rows:,}</span>',
            unsafe_allow_html=True,
        )
    with f_prev:
        if st.button("Previous", disabled=(cur_page <= 1), key="students_prev_btn", use_container_width=True):
            st.session_state["st_page_num"] = cur_page - 1
            st.rerun()
    with f_next:
        if st.button("Next", disabled=(cur_page >= max_page), key="students_next_btn", use_container_width=True):
            st.session_state["st_page_num"] = cur_page + 1
            st.rerun()


PLAN_CARD_DESCRIPTIONS = {
    "raise attendance": "Attendance coaching and weekly check-ins to rebuild consistent class presence.",
    "add study hours": "Structured weekly study schedule and study-skills coaching.",
    "add tutoring": "Scheduled subject tutoring sessions for extra guided practice.",
    "motivation check-in": "Peer mentoring and regular advisor/family goal check-ins.",
    "improve access to resources": "Library study space, device, or internet access support.",
    "counsellor referral": "One-to-one student counsellor referral and coordinated support plan.",
}


def _detail_top_reasons(shap_row: pd.Series, raw_row: pd.Series, max_items: int = 4) -> list[tuple[str, int]]:
    """Return [(allowed_reason_phrase, relative_pct_width)] from real grouped SHAP without raw numbers."""
    ranked = sorted(
        ALLOWED_REASON_MAP,
        key=lambda item: float(shap_row.get(item[0], 0.0)),
        reverse=True,
    )
    items = [
        (phrase, float(shap_row.get(col, 0.0)))
        for col, risky_fn, phrase in ranked
        if float(shap_row.get(col, 0.0)) > 0 and risky_fn(raw_row)
    ]
    if not items:
        items = [
            (phrase, float(shap_row.get(col, 0.0)))
            for col, _, phrase in ranked
            if float(shap_row.get(col, 0.0)) > 0
        ]
    items = items[:max_items]
    if not items:
        return []
    max_val = max(v for _, v in items) or 1.0
    return [(phrase, max(14, int(round(val / max_val * 100)))) for phrase, val in items]


def _detail_allowed_actions(rec_actions_str: str, plan_actions_str: str, plan_outcome: str) -> list[str]:
    """Map existing recommendation / plan actions strictly to the 6 allowed plan phrases."""
    actions = []
    combined = f"{plan_actions_str} | {rec_actions_str}".replace("+", "|")
    for part in combined.split("|"):
        mapped = ALLOWED_PLAN_MAP.get(part.strip())
        if mapped and mapped not in actions:
            actions.append(mapped)
    if plan_outcome == "Needs intensive support" and "counsellor referral" not in actions:
        actions = actions[:2] + ["counsellor referral"]
    return actions[:3] if actions else ["counsellor referral"]


def page_student_detail() -> None:
    """Student Detail view matching Stitch Student Detail (light and dark) with real src/ & models/ data."""
    model, metrics = load_model_and_metrics()
    threshold = float(metrics["chosen_threshold"])
    raw_df, merged_df, shap_df, _ = load_dashboard_data()
    queue_df = load_case_queue()
    _render_sidebar_filters(merged_df)

    if st.button("← Back to students", key="detail_back_students", type="secondary"):
        st.switch_page(PAGE_STUDENTS)

    default_sid = int(sort_case_queue(queue_df, "Quick wins first").iloc[0]["student_id"])
    raw_sid = st.session_state.get("selected_student_id", default_sid)

    try:
        sid = int(raw_sid)
    except (TypeError, ValueError):
        sid = -1

    if sid not in raw_df.index:
        st.warning(f"We could not find student {raw_sid}. Check the number and try again.")
        if st.button("Return to Students list", key="detail_err_back", type="primary"):
            st.switch_page(PAGE_STUDENTS)
        return

    st.session_state["selected_student_id"] = sid
    student_row = merged_df[merged_df["student_id"] == sid].iloc[0]
    raw_row = raw_df.iloc[sid]
    shap_row = shap_df.iloc[sid]

    queue_match = queue_df[queue_df["student_id"] == sid]
    if queue_match.empty:
        outcome = "Quick win"
        plan_actions_str = "Advisor check-in"
        case_row = pd.Series(
            {
                "priority_rank": 0,
                "student_id": sid,
                "risk_band": str(student_row["risk_band"]),
                "risk_before": round(float(student_row["risk_score"]), 2),
                "risk_after": round(float(student_row["risk_score"]), 2),
                "log_odds": 0.0,
                "log_odds_after": 0.0,
                "log_odds_drop": 0.0,
                "plan_actions": plan_actions_str,
                "plan_outcome": outcome,
            }
        )
    else:
        case_row = queue_match.iloc[0]
        outcome = str(case_row["plan_outcome"])
        plan_actions_str = str(case_row["plan_actions"])

    band = str(student_row["risk_band"])
    risk_prob = float(student_row["risk_score"])

    if outcome == "Needs intensive support":
        headline_sentence = "This student needs one-to-one help and a counsellor."
    elif band == "High":
        headline_sentence = "This student has a very high chance of falling behind, but a few changes could help a lot."
    elif band == "Medium":
        headline_sentence = "This student has a moderate chance of falling behind, and a few changes could help."
    else:
        headline_sentence = "This student is currently on track with a low chance of falling behind."

    outcome_badge = (
        _outcome_pill(outcome)
        if not queue_match.empty
        else f'<span class="badge" style="background:var(--surface-high); color:var(--on-surface-variant);">Routine monitoring</span>'
    )

    st.markdown(
        f'<div style="display:flex; align-items:center; gap:0.65rem; flex-wrap:wrap; margin-top:0.35rem;">'
        f'<span class="ssr-mono" style="font-size:1.75rem; font-weight:700;">Student #{sid}</span>'
        f'{_band_pill(band, suffix=" chance")}'
        f'{outcome_badge}'
        f'</div>',
        unsafe_allow_html=True,
    )
    st.markdown(f'<div class="ssr-page-sub" style="margin-top:0.3rem;">{headline_sentence}</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="ssr-proxy-note">Risk is based on exam scores, an early warning sign of dropout.</div>',
        unsafe_allow_html=True,
    )

    left_col, right_col = st.columns([1.0, 1.15], gap="large")

    # LEFT COLUMN: 1. Gauge, 2. Why flagged, 3. Recommended actions
    with left_col:
        st.markdown("#### Chance of falling behind")
        st.plotly_chart(
            make_risk_gauge(risk_prob, threshold, title_text="Chance of falling behind", height=230),
            use_container_width=True,
            key=f"detail_gauge_now_{sid}",
        )

        st.markdown("#### Why this student is flagged")
        top_reasons = _detail_top_reasons(shap_row, raw_row, max_items=4)
        if top_reasons:
            bars_html = []
            for phrase, width_pct in top_reasons:
                bars_html.append(
                    f'<div class="driver-row">'
                    f'<div style="display:flex; justify-content:space-between; font-size:0.9rem;">'
                    f'<span style="font-weight:500; color:var(--on-surface);">{phrase}</span>'
                    f'</div>'
                    f'<div class="driver-bar-track">'
                    f'<div style="width:{width_pct}%; height:100%; background:{COLOR_HIGH}; border-radius:4px;"></div>'
                    f'</div>'
                    f'</div>'
                )
            st.markdown(f'<div class="ui-card">{"".join(bars_html)}</div>', unsafe_allow_html=True)
        else:
            st.markdown(
                '<div class="ui-card" style="color:var(--on-surface-variant);">No major actionable risk factors flagged.</div>',
                unsafe_allow_html=True,
            )
        st.caption("Other factors are shown for context only and never drive recommendations.")

        st.markdown("#### Recommended actions")
        action_list = _detail_allowed_actions(str(student_row["recommended_actions"]), plan_actions_str, outcome)
        for act_phrase in action_list:
            desc = PLAN_CARD_DESCRIPTIONS.get(act_phrase, "Recommended based on this student's top factors.")
            st.markdown(
                f'<div class="ui-card" style="padding:0.75rem 1rem; margin-bottom:0.5rem; border-left:3px solid var(--cyan-accent);">'
                f'<div style="font-weight:600; font-size:0.95rem;">{act_phrase}</div>'
                f'<div style="font-size:0.82rem; color:var(--on-surface-variant); margin-top:0.15rem;">{desc}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

    # RIGHT COLUMN: 4. What if? (3 sliders + After changes gauge), 5. Message + Approve plan
    with right_col:
        st.markdown("#### What if?")
        new_att = st.slider("Attendance", 0, 100, int(raw_row["Attendance"]), key=f"wf_att_{sid}")
        new_hours = st.slider("Hours studied per week", 0, 44, int(raw_row["Hours_Studied"]), key=f"wf_hrs_{sid}")
        new_tut = st.slider("Tutoring sessions", 0, 8, int(raw_row["Tutoring_Sessions"]), key=f"wf_tut_{sid}")

        whatif_df = pd.DataFrame([raw_row.copy()])
        whatif_df["Attendance"] = new_att
        whatif_df["Hours_Studied"] = new_hours
        whatif_df["Tutoring_Sessions"] = new_tut
        after_pred = predict_from_raw(whatif_df, model=model, threshold=threshold).iloc[0]
        after_prob = float(after_pred["risk_score"])

        st.plotly_chart(
            make_risk_gauge(after_prob, threshold, title_text="After changes", height=225),
            use_container_width=True,
            key=f"detail_gauge_after_{sid}",
        )
        st.caption("Model-estimated impact, not a guaranteed outcome.")
        if after_prob > 0.99:
            st.info("Small changes alone are unlikely to be enough.")

        st.markdown("#### Message")
        tab_m, tab_s, tab_p = st.tabs(["Mentor", "Student", "Parent"])
        edited_msgs = {}
        for tab_obj, aud in [(tab_m, "mentor"), (tab_s, "student"), (tab_p, "parent")]:
            with tab_obj:
                msg_key = f"detail_draft_{sid}_{aud}"
                if msg_key not in st.session_state:
                    st.session_state[msg_key] = draft_outreach(case_row, audience=aud, raw_row=raw_row)
                txt = st.text_area(
                    f"{aud.capitalize()} message",
                    value=st.session_state[msg_key],
                    height=135,
                    label_visibility="collapsed",
                    key=f"detail_ta_{sid}_{aud}",
                )
                st.session_state[msg_key] = txt
                edited_msgs[aud] = txt

        if "approved_cases" not in st.session_state:
            st.session_state["approved_cases"] = []
        already_approved = any(c["student_id"] == sid for c in st.session_state["approved_cases"])
        btn_label = "Approved ✓" if already_approved else "Approve plan"

        if st.button(
            btn_label,
            key=f"detail_approve_{sid}",
            type="primary",
            disabled=already_approved,
            use_container_width=True,
        ):
            _approve_case_entry(case_row, "mentor", edited_msgs["mentor"])
            st.rerun()
        st.caption("Advisor approves every action.")


PLAN_ACTION_LINES = {
    "Attendance counselling / mentor": "Raise attendance by 10 points",
    "Study-skills coaching": "Add 5 study hours a week",
    "Assign tutoring": "Add 2 tutoring sessions",
    "Counselling / peer mentoring": "Motivation check-in",
    "Library, device or data support": "Improve access to resources",
    "Parent-teacher meeting": "Motivation check-in",
    "Advisor check-in": "Counsellor referral",
}


def _build_plan_action_lines(plan_actions: str, plan_outcome: str) -> list[str]:
    """Build concise action lines strictly from the simulator's actions."""
    lines = []
    for part in str(plan_actions).split("+"):
        line = PLAN_ACTION_LINES.get(part.strip())
        if line and line not in lines:
            lines.append(line)
    if plan_outcome == "Needs intensive support":
        if "Counsellor referral" not in lines:
            lines.append("Counsellor referral")
    return lines[:3] if lines else ["Counsellor referral"]


def page_action_queue() -> None:
    """Action Queue page matching Stitch action_queue (light & dark) using real queue data."""
    model, metrics = load_model_and_metrics()
    threshold = float(metrics["chosen_threshold"])
    raw_df, merged_df, shap_df, _ = load_dashboard_data()
    _render_sidebar_filters(merged_df)
    queue_df = load_case_queue()

    if "approved_cases" not in st.session_state:
        st.session_state["approved_cases"] = []
    if "aq_audience" not in st.session_state:
        st.session_state["aq_audience"] = "mentor"

    toast_sid = st.session_state.pop("aq_approval_toast_sid", None)
    if toast_sid is not None:
        st.toast(f"Plan approved for Student #{toast_sid}")

    # Page intro (headline + badge inline, subline, caveat)
    st.markdown(
        """
        <div style="display:flex; flex-wrap:wrap; align-items:center; gap:0.85rem;">
            <div class="ssr-page-title" style="margin:0;">Who to help first</div>
            <span class="badge" style="background:var(--primary-container); color:var(--on-primary-container);">
                <span class="material-symbols-outlined" style="font-size:15px;" aria-hidden="true">verified_user</span>
                Advisor approves every action
            </span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="ssr-page-sub" style="margin-top:0.25rem;">'
        'Students are ranked so the biggest wins come first. You approve every plan.'
        '</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="ssr-proxy-note">Risk is based on exam scores, an early warning sign of dropout.</div>',
        unsafe_allow_html=True,
    )

    quick_win_count = int((queue_df["plan_outcome"] == "Quick win").sum())
    intensive_count = int((queue_df["plan_outcome"] == "Needs intensive support").sum())

    # Two summary cards from build_case_queue
    c_card1, c_card2 = st.columns(2)
    with c_card1:
        st.markdown(
            f"""
            <div class="ssr-kpi-card" style="min-height:112px;">
                <div style="display:flex; align-items:center; justify-content:space-between; gap:0.5rem;">
                    <div style="display:flex; align-items:center; gap:0.5rem;">
                        <span style="width:10px; height:10px; border-radius:9999px; background:{COLOR_LOW}; display:inline-block; flex-shrink:0;"></span>
                        <span style="font-size:0.95rem; font-weight:600; color:var(--on-surface);">Likely to improve with support</span>
                    </div>
                    <span style="font-size:1.75rem; font-weight:700; color:var(--on-surface); font-variant-numeric:tabular-nums;">{quick_win_count:,}</span>
                </div>
                <div style="font-size:0.86rem; color:var(--on-surface-variant);">A few changes could lower their risk.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c_card2:
        st.markdown(
            f"""
            <div class="ssr-kpi-card" style="min-height:112px;">
                <div style="display:flex; align-items:center; justify-content:space-between; gap:0.5rem;">
                    <div style="display:flex; align-items:center; gap:0.5rem;">
                        <span style="width:10px; height:10px; border-radius:9999px; background:{COLOR_HIGH}; display:inline-block; flex-shrink:0;"></span>
                        <span style="font-size:0.95rem; font-weight:600; color:var(--on-surface);">Needs intensive support</span>
                    </div>
                    <span style="font-size:1.75rem; font-weight:700; color:var(--on-surface); font-variant-numeric:tabular-nums;">{intensive_count:,}</span>
                </div>
                <div style="font-size:0.86rem; color:var(--on-surface-variant);">They need one-to-one help and a counsellor.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown('<div style="height: 0.75rem;"></div>', unsafe_allow_html=True)

    # Sort control + "Showing top 50 of N"
    s_left, _, s_right = st.columns([1.4, 2.5, 1.3], vertical_alignment="center")
    with s_left:
        sort_mode = st.selectbox(
            "Sort action queue",
            options=["Quick wins first", "Highest risk", "Needs intensive support"],
            index=0,
            label_visibility="collapsed",
            key="agent_sort_mode",
        )
    sorted_queue = sort_case_queue(queue_df, sort_mode)
    total_sorted = len(sorted_queue)
    queue_view = sorted_queue.head(50)
    with s_right:
        st.markdown(
            f'<div style="text-align:right; font-size:0.88rem; color:var(--on-surface-variant); font-variant-numeric:tabular-nums;">'
            f'Showing top {len(queue_view):,} of {total_sorted:,}</div>',
            unsafe_allow_html=True,
        )

    if len(queue_view) == 0:
        st.info("No students in this queue view.")
        return

    # Default selection: first row unless valid selection already active
    view_ids = [int(x) for x in queue_view["student_id"].tolist()]
    sel_id = st.session_state.get("agent_case_select")
    if sel_id not in view_ids:
        sel_id = view_ids[0]
        st.session_state["agent_case_select"] = sel_id
    sel_id = int(sel_id)

    raw_score_map = merged_df.set_index("student_id")["risk_score"]

    # Main Split: Priority Table (Left) + Selected Student Plan Card (Right)
    col_left, col_right = st.columns([2.2, 1.0], gap="large")

    with col_left:
        with st.container(height=740, border=True):
            st.markdown('<span class="aq-table-anchor"></span>', unsafe_allow_html=True)
            q_widths = [0.6, 1.3, 1.4, 1.4, 2.6, 2.4, 1.8, 0.9]
            h_cols = st.columns(q_widths, vertical_alignment="center")
            q_headers = [
                '<span class="aq-row-mark"></span>#',
                "Student",
                "Risk level",
                "Chance of<br>falling behind",
                "Main reasons",
                "Suggested plan",
                "Expected result",
                "",
            ]
            for col_obj, hdr in zip(h_cols, q_headers):
                col_obj.markdown(
                    f'<div style="font-size:12px; font-weight:600; line-height:1.2; color:var(--on-surface-variant);">{hdr}</div>',
                    unsafe_allow_html=True,
                )
            st.markdown(
                '<div style="border-bottom:1px solid var(--outline-variant); margin:0.2rem 0 0.45rem 0;"></div>',
                unsafe_allow_html=True,
            )

            for _, row in queue_view.iterrows():
                sid = int(row["student_id"])
                rank = int(row["priority_rank"])
                is_sel = sid == sel_id
                band = str(row["risk_band"])
                raw_prob = float(raw_score_map.get(sid, row["risk_before"]))
                pct_str = format_risk_pct(raw_prob)
                reasons_txt = format_allowed_reasons(shap_df.iloc[sid], raw_df.iloc[sid], max_items=3)
                plan_txt = format_allowed_plan(str(row["plan_actions"]), str(row["plan_outcome"]))
                out_raw = str(row["plan_outcome"])

                rank_bg = "var(--active-pill-bg)" if is_sel else "var(--surface-high)"
                rank_fg = "var(--active-pill-fg)" if is_sel else "var(--on-surface)"

                r1, r2, r3, r4, r5, r6, r7, r8 = st.columns(q_widths, vertical_alignment="center")
                r1.markdown(
                    f'<span class="aq-row-mark"></span>'
                    f'<span style="display:inline-flex; align-items:center; justify-content:center; '
                    f'width:26px; height:26px; border-radius:9999px; background:{rank_bg}; color:{rank_fg}; '
                    f'font-size:13px; font-weight:700; font-variant-numeric:tabular-nums;">{rank}</span>',
                    unsafe_allow_html=True,
                )
                r2.markdown(
                    f'<span class="aq-cell-mono" style="font-weight:{"700" if is_sel else "500"};">'
                    f'Student #{sid}</span>',
                    unsafe_allow_html=True,
                )
                r3.markdown(_band_pill(band, suffix=" chance"), unsafe_allow_html=True)
                r4.markdown(_chance_progress_stacked_html(raw_prob, band, pct_str), unsafe_allow_html=True)
                r5.markdown(f'<div class="aq-cell-text">{reasons_txt}</div>', unsafe_allow_html=True)
                r6.markdown(f'<div class="aq-cell-text">{plan_txt}</div>', unsafe_allow_html=True)
                r7.markdown(_outcome_pill(out_raw), unsafe_allow_html=True)
                if r8.button(
                    "Select",
                    key=f"aq_sel_{sid}",
                    type="primary" if is_sel else "secondary",
                    use_container_width=True,
                ):
                    st.session_state["agent_case_select"] = sid
                    st.rerun()
                st.markdown(
                    '<div style="min-width:1240px; border-bottom:1px solid var(--outline-variant); margin:0.35rem 0; opacity:0.5;"></div>',
                    unsafe_allow_html=True,
                )

    case_row = queue_view[queue_view["student_id"] == sel_id].iloc[0]
    case_raw = raw_df.iloc[sel_id]
    case_outcome = str(case_row["plan_outcome"])
    before_prob = float(case_row["risk_before"])
    after_prob = float(case_row["risk_after"])

    with col_right:
        with st.container(border=True):
            # Card Header: Student #ID + Expected result pill
            st.markdown(
                f"""
                <div style="display:flex; justify-content:space-between; align-items:center; gap:0.5rem; margin-bottom:0.5rem;">
                    <span class="ssr-mono" style="font-size:1.1rem; font-weight:700; color:var(--on-surface);">Student #{sel_id}</span>
                    {_outcome_pill(case_outcome)}
                </div>
                """,
                unsafe_allow_html=True,
            )

            # 1. Before and after gauges (real values from simulation)
            st.markdown(
                '<div style="font-size:0.88rem; font-weight:600; color:var(--on-surface-variant); margin-bottom:0.2rem;">Before and after</div>',
                unsafe_allow_html=True,
            )
            g_now, g_after = st.columns(2)
            with g_now:
                st.plotly_chart(
                    make_risk_gauge(before_prob, threshold, title_text="Now", height=165, value_font_size=22),
                    use_container_width=True,
                    config={"displayModeBar": False},
                    key=f"aq_gauge_now_{sel_id}",
                )
            with g_after:
                st.plotly_chart(
                    make_risk_gauge(after_prob, threshold, title_text="After plan", height=165, value_font_size=22),
                    use_container_width=True,
                    config={"displayModeBar": False},
                    key=f"aq_gauge_after_{sel_id}",
                )

            if case_outcome == "Needs intensive support":
                st.info("Small changes alone are unlikely to be enough.")

            # 2. Plan as short action lines
            st.markdown(
                '<div style="font-size:0.88rem; font-weight:600; color:var(--on-surface-variant); margin:0.35rem 0 0.3rem 0;">Plan</div>',
                unsafe_allow_html=True,
            )
            for line in _build_plan_action_lines(str(case_row["plan_actions"]), case_outcome):
                st.markdown(
                    f'<div style="display:flex; align-items:flex-start; gap:0.45rem; margin-bottom:0.3rem;">'
                    f'<span class="material-symbols-outlined" style="font-size:18px; color:var(--cyan-accent); flex-shrink:0;" aria-hidden="true">check_circle</span>'
                    f'<span style="font-size:0.88rem; color:var(--on-surface);">{line}</span>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

            # 3. Message for tabs (Mentor, Student, Parent) + editable draft
            st.markdown(
                '<div style="font-size:0.88rem; font-weight:600; color:var(--on-surface-variant); margin:0.6rem 0 0.3rem 0;">Message for</div>',
                unsafe_allow_html=True,
            )
            aud_cols = st.columns(3, gap="small")
            for col_obj, aud_val, aud_lbl in [
                (aud_cols[0], "mentor", "Mentor"),
                (aud_cols[1], "student", "Student"),
                (aud_cols[2], "parent", "Parent"),
            ]:
                is_aud = st.session_state["aq_audience"] == aud_val
                if col_obj.button(
                    aud_lbl,
                    key=f"aq_aud_btn_{aud_val}",
                    type="primary" if is_aud else "secondary",
                    use_container_width=True,
                ):
                    st.session_state["aq_audience"] = aud_val
                    st.rerun()

            active_aud = st.session_state["aq_audience"]
            msg_key = f"aq_draft_{sel_id}_{active_aud}"
            if msg_key not in st.session_state:
                st.session_state[msg_key] = draft_outreach(case_row, audience=active_aud, raw_row=case_raw)

            draft_text = st.text_area(
                "Editable message draft",
                value=st.session_state[msg_key],
                height=145,
                label_visibility="collapsed",
                key=f"aq_ta_{sel_id}_{active_aud}",
            )
            st.session_state[msg_key] = draft_text

            # 4. Large Approve plan button + model note
            already_approved = any(c["student_id"] == sel_id for c in st.session_state["approved_cases"])
            approve_label = "Approved ✓" if already_approved else "Approve plan"
            if st.button(
                approve_label,
                key=f"aq_approve_btn_{sel_id}",
                type="primary",
                disabled=already_approved,
                use_container_width=True,
            ):
                _approve_case_entry(case_row, active_aud, draft_text)
                st.session_state["aq_approval_toast_sid"] = sel_id
                st.rerun()
            st.markdown(
                '<div style="font-size:0.78rem; color:var(--on-surface-variant); text-align:center; margin-top:0.2rem;">'
                'Model-estimated impact, not a guaranteed outcome.</div>',
                unsafe_allow_html=True,
            )

    # Below: Approved plans table + Download CSV + Empty state
    st.markdown('<div style="height: 1.25rem;"></div>', unsafe_allow_html=True)
    approved_list = st.session_state.get("approved_cases", [])

    with st.container(border=True):
        ah_left, ah_right = st.columns([3.2, 1.5], vertical_alignment="center")
        with ah_left:
            st.markdown(
                '<div style="font-size:1.25rem; font-weight:700; color:var(--on-surface);">Approved plans</div>',
                unsafe_allow_html=True,
            )
        with ah_right:
            csv_bytes = pd.DataFrame(approved_list).to_csv(index=False).encode("utf-8") if approved_list else b""
            st.download_button(
                label="Download approved plans (CSV)",
                data=csv_bytes,
                file_name="approved_intervention_cases.csv",
                mime="text/csv",
                type="secondary",
                disabled=not bool(approved_list),
                use_container_width=True,
            )

        st.markdown(
            '<div style="border-bottom:1px solid var(--outline-variant); margin:0.5rem 0;"></div>',
            unsafe_allow_html=True,
        )

        if not approved_list:
            st.markdown(
                '<div style="text-align:center; padding:1.75rem 1rem; color:var(--on-surface-variant); font-size:0.92rem;">'
                'No approved plans yet. Approve a plan to see it here.'
                '</div>',
                unsafe_allow_html=True,
            )
        else:
            ap_widths = [1.0, 2.2, 0.9, 0.9]
            ah_cols = st.columns(ap_widths, vertical_alignment="center")
            for col_obj, hdr in zip(ah_cols, ["Student", "Plan", "Audience", "Approved time"]):
                col_obj.markdown(
                    f'<span style="font-size:0.78rem; font-weight:600; color:var(--on-surface-variant);">{hdr}</span>',
                    unsafe_allow_html=True,
                )
            st.markdown(
                '<div style="border-bottom:1px solid var(--outline-variant); margin:0.2rem 0 0.4rem 0;"></div>',
                unsafe_allow_html=True,
            )
            for item in approved_list:
                a_sid = int(item["student_id"])
                a_plan = format_allowed_plan(str(item.get("plan_actions", "")), str(item.get("plan_outcome", "")))
                a_aud = str(item.get("audience", "mentor")).capitalize()
                a_time = str(item.get("approved_time", "Just now"))
                ac1, ac2, ac3, ac4 = st.columns(ap_widths, vertical_alignment="center")
                ac1.markdown(f'<span class="ssr-mono" style="font-size:0.86rem; font-weight:500;">Student #{a_sid}</span>', unsafe_allow_html=True)
                ac2.markdown(f'<span style="font-size:0.86rem;">{a_plan}</span>', unsafe_allow_html=True)
                ac3.markdown(f'<span style="font-size:0.86rem;">{a_aud}</span>', unsafe_allow_html=True)
                ac4.markdown(f'<span style="font-size:0.86rem; font-variant-numeric:tabular-nums;">{a_time}</span>', unsafe_allow_html=True)
                st.markdown(
                    '<div style="border-bottom:1px solid var(--outline-variant); margin:0.3rem 0; opacity:0.4;"></div>',
                    unsafe_allow_html=True,
                )


def _render_dr_doom_robot(is_dark: bool) -> None:
    """Render the interactive DR.DOOM mascot (steel head, dark visor, green eyes/antenna) following the cursor."""
    bot_hi = "#DCE7F1" if is_dark else "#F4F8FB"
    bot_shade = "#8FA6BA" if is_dark else "#C9D8E4"
    visor_bg = "#070B14" if is_dark else "#0F2233"
    html_code = f"""
    <!DOCTYPE html>
    <html>
    <head>
    <meta charset="utf-8">
    <style>
      html, body {{
        margin: 0;
        padding: 0;
        background: transparent;
        overflow: hidden;
      }}
      .stage {{
        width: 100%;
        height: 142px;
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: flex-end;
        padding-bottom: 4px;
      }}
      .botwrap {{
        width: 120px;
        perspective: 520px;
        pointer-events: none;
      }}
      .head {{
        position: relative;
        width: 112px;
        height: 88px;
        margin: 0 auto;
        border-radius: 34px 34px 28px 28px;
        background: linear-gradient(160deg, {bot_hi}, {bot_shade});
        box-shadow: 0 8px 18px rgba(0,0,0,0.24), inset 0 -6px 0 rgba(0,0,0,0.10);
        transform-style: preserve-3d;
        transition: transform 0.14s ease-out;
      }}
      .ear {{
        position: absolute;
        top: 30px;
        width: 12px;
        height: 26px;
        border-radius: 8px;
        background: #1F6B3A;
      }}
      .ear.l {{ left: -9px; }}
      .ear.r {{ right: -9px; }}
      .antenna {{
        position: absolute;
        left: 50%;
        top: -24px;
        width: 4px;
        height: 26px;
        margin-left: -2px;
        background: {bot_shade};
        border-radius: 2px;
        transform-origin: bottom center;
        transition: transform 0.5s ease-out;
      }}
      .antenna::after {{
        content: "";
        position: absolute;
        left: 50%;
        top: -9px;
        width: 14px;
        height: 14px;
        margin-left: -7px;
        border-radius: 50%;
        background: #22E05A;
        box-shadow: 0 0 14px #22E05A;
        animation: glow 2.2s ease-in-out infinite;
      }}
      @keyframes glow {{
        50% {{ box-shadow: 0 0 4px #22E05A; opacity: 0.7; }}
      }}
      .visor {{
        position: absolute;
        left: 12px;
        right: 12px;
        top: 18px;
        height: 50px;
        border-radius: 22px;
        background: {visor_bg};
        transition: transform 0.12s ease-out;
        overflow: hidden;
      }}
      .eyes {{
        position: absolute;
        inset: 0;
        display: flex;
        align-items: center;
        justify-content: center;
        gap: 20px;
        transition: transform 0.08s ease-out;
      }}
      .eye {{
        width: 18px;
        height: 22px;
        border-radius: 50%;
        background: #22E05A;
        box-shadow: 0 0 14px #22E05A;
        transition: transform 0.12s;
      }}
      .blink .eye {{ transform: scaleY(0.08); }}
      .shoulders {{
        width: 84px;
        height: 16px;
        margin: -4px auto 0;
        border-radius: 0 0 18px 18px;
        background: {bot_shade};
      }}
      @media (prefers-reduced-motion: reduce) {{
        .head, .visor, .eyes, .antenna {{ transition: none !important; }}
        .antenna::after {{ animation: none !important; }}
      }}
    </style>
    </head>
    <body>
      <div class="stage">
        <div class="botwrap" aria-hidden="true">
          <div class="head" id="head">
            <div class="antenna" id="antenna"></div>
            <div class="ear l"></div>
            <div class="ear r"></div>
            <div class="visor" id="visor">
              <div class="eyes" id="eyes">
                <div class="eye"></div>
                <div class="eye"></div>
              </div>
            </div>
          </div>
          <div class="shoulders"></div>
        </div>
      </div>
      <script>
        (function() {{
          var reduced = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
          var head = document.getElementById('head');
          var visor = document.getElementById('visor');
          var eyes = document.getElementById('eyes');
          var ant = document.getElementById('antenna');
          if (reduced) return;

          function look(px, py, w, h) {{
            var r = head.getBoundingClientRect();
            var offX = 0, offY = 0;
            try {{
              if (window.frameElement) {{
                var fr = window.frameElement.getBoundingClientRect();
                offX = fr.left;
                offY = fr.top;
              }}
            }} catch (e) {{}}
            var cx = offX + r.left + r.width / 2;
            var cy = offY + r.top + r.height / 2;
            var dx = Math.max(-1, Math.min(1, (px - cx) / (w * 0.45)));
            var dy = Math.max(-1, Math.min(1, (py - cy) / (h * 0.45)));
            head.style.transform = 'translate(' + (dx * 6) + 'px,' + (dy * 4) + 'px) rotateY(' + (dx * 24) + 'deg) rotateX(' + (-dy * 18) + 'deg) rotateZ(' + (dx * 4) + 'deg)';
            visor.style.transform = 'translate(' + (dx * 6) + 'px,' + (dy * 3) + 'px)';
            eyes.style.transform = 'translate(' + (dx * 9) + 'px,' + (dy * 7) + 'px)';
            ant.style.transform = 'rotate(' + (-dx * 14) + 'deg)';
          }}

          try {{
            if (window.parent && window.parent.document) {{
              window.parent.document.addEventListener('pointermove', function(e) {{
                look(e.clientX, e.clientY, window.parent.innerWidth || 1200, window.parent.innerHeight || 800);
              }});
            }}
          }} catch (e) {{}}

          window.addEventListener('pointermove', function(e) {{
            var offX = 0, offY = 0;
            try {{
              if (window.frameElement) {{
                var fr = window.frameElement.getBoundingClientRect();
                offX = fr.left;
                offY = fr.top;
              }}
            }} catch (err) {{}}
            look(offX + e.clientX, offY + e.clientY, window.innerWidth || 600, window.innerHeight || 200);
          }});

          (function blink() {{
            setTimeout(function() {{
              visor.classList.add('blink');
              setTimeout(function() {{
                visor.classList.remove('blink');
                blink();
              }}, 140);
            }}, 2400 + Math.random() * 2600);
          }})();
        }})();
      </script>
    </body>
    </html>
    """
    components.html(html_code, height=146)


ASK_STARTER_QUESTIONS = [
    "Summarise the cohort",
    "Why is student 5515 at risk?",
    "What is the plan for student 5515?",
    "Draft a mentor message for student 1101",
]


def _render_doom_chat_body(key_prefix: str = "ask", include_minimise: bool = False) -> None:
    """Shared DR.DOOM chat UI used by both Ask Assistant page and the floating popup dialog."""
    model, metrics = load_model_and_metrics()
    threshold = float(metrics["chosen_threshold"])
    raw_df, merged_df, _, fairness_df = load_dashboard_data()
    queue_df = load_case_queue()
    t = _theme_tokens()
    is_dark = _active_theme_name() == "dark"

    chat_ctx = {
        "model": model,
        "metrics": metrics,
        "threshold": threshold,
        "raw_df": raw_df,
        "recs_df": merged_df,
        "fairness_df": fairness_df,
        "queue_df": queue_df,
    }

    if "chat_history" not in st.session_state:
        st.session_state["chat_history"] = []
    if "approved_cases" not in st.session_state:
        st.session_state["approved_cases"] = []
    if "chat_current_student" not in st.session_state:
        st.session_state["chat_current_student"] = None

    intensive_count = int((queue_df["plan_outcome"] == "Needs intensive support").sum())

    if include_minimise:
        _, min_col = st.columns([4.2, 1.3], vertical_alignment="center")
        if min_col.button("– Minimise", key=f"{key_prefix}_minimise_btn", use_container_width=True):
            st.session_state["doom_dialog_open"] = False
            st.rerun(scope="app")

    # DR.DOOM robot + bold green name (the only green parts)
    _render_dr_doom_robot(is_dark)
    st.markdown(
        f'<div style="text-align:center; font-family:var(--font-display); font-size:1.35rem; font-weight:800; '
        f'color:{t["risk_low_text"]}; letter-spacing:0.03em; margin-top:-0.25rem; margin-bottom:0.65rem;">DR.DOOM</div>',
        unsafe_allow_html=True,
    )

    # Opening message + subline + caveat
    st.markdown(
        f"""
        <div style="text-align:center; margin-bottom:1rem;">
            <div style="font-family:var(--font-display); font-size:1.45rem; font-weight:700; line-height:1.25; color:var(--on-surface);">
                {intensive_count:,} students need intensive support right now.
            </div>
            <div style="font-size:0.96rem; color:var(--on-surface-variant); margin-top:0.25rem;">
                Where shall we start?
            </div>
            <div style="font-size:0.78rem; color:var(--on-surface-variant); margin-top:0.35rem;">
                Risk is based on exam scores, an early warning sign of dropout.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 4 starter cards in a 2x2 grid
    clicked_starter = None
    sr1_c1, sr1_c2 = st.columns(2, gap="small")
    sr2_c1, sr2_c2 = st.columns(2, gap="small")
    for col_obj, idx, q_text in [
        (sr1_c1, 0, ASK_STARTER_QUESTIONS[0]),
        (sr1_c2, 1, ASK_STARTER_QUESTIONS[1]),
        (sr2_c1, 2, ASK_STARTER_QUESTIONS[2]),
        (sr2_c2, 3, ASK_STARTER_QUESTIONS[3]),
    ]:
        if col_obj.button(q_text, key=f"{key_prefix}_starter_{idx}", use_container_width=True):
            clicked_starter = q_text

    st.markdown(
        '<div style="border-bottom:1px solid var(--outline-variant); margin:0.85rem 0;"></div>',
        unsafe_allow_html=True,
    )

    # Shared conversation history (persists across page navigation and popup <-> page)
    anim_turn = st.session_state.pop("doom_animate_turn", -1)
    clicked_followup = None
    for turn_idx, msg in enumerate(st.session_state["chat_history"]):
        anim_cls = " doom-msg-enter" if turn_idx == anim_turn else ""
        if msg["role"] == "user":
            safe_txt = html.escape(str(msg["content"]))
            st.markdown(
                f'<div class="{anim_cls.strip()}" style="display:flex; justify-content:flex-end; margin-bottom:0.65rem;">'
                f'<div class="ask-user-bubble">{safe_txt}</div></div>',
                unsafe_allow_html=True,
            )
        else:
            safe_ans = html.escape(str(msg["content"])).replace("\n", "<br>")
            st.markdown(
                f'<div class="{anim_cls.strip()}" style="display:flex; justify-content:flex-start; margin-bottom:0.35rem;">'
                f'<div class="ask-bot-bubble">{safe_ans}</div></div>',
                unsafe_allow_html=True,
            )
            if "payload" in msg:
                _render_chat_payload(
                    msg["payload"],
                    turn_idx=turn_idx,
                    threshold=threshold,
                    raw_df=raw_df,
                    key_prefix=key_prefix,
                )
                chips = _followup_chips_for_result(msg["payload"])
                if chips:
                    f_cols = st.columns(len(chips), gap="small")
                    for c_idx, chip_txt in enumerate(chips):
                        if f_cols[c_idx].button(
                            chip_txt,
                            key=f"{key_prefix}_fu_{turn_idx}_{c_idx}",
                            type="secondary",
                            use_container_width=True,
                        ):
                            clicked_followup = chip_txt
            st.markdown('<div style="height:0.55rem;"></div>', unsafe_allow_html=True)

    live_user_slot = st.empty()
    typing_slot = st.empty()

    # Bottom input + Send button + Footer
    st.markdown(
        '<div style="border-top:1px solid var(--outline-variant); margin:0.45rem 0 0.75rem 0;"></div>',
        unsafe_allow_html=True,
    )
    with st.form(key=f"{key_prefix}_chat_form", clear_on_submit=True):
        in_col, send_col = st.columns([5.8, 1.15], gap="small", vertical_alignment="center")
        with in_col:
            typed_q = st.text_input(
                "Ask about a student or the cohort",
                placeholder="Ask about a student or the cohort",
                label_visibility="collapsed",
                key=f"{key_prefix}_text_input",
            )
        with send_col:
            submitted = st.form_submit_button("Send", type="primary", use_container_width=True)

    st.markdown(
        '<div style="text-align:center; font-size:0.78rem; color:var(--on-surface-variant); margin-top:0.15rem;">'
        'Answers come from your data. You approve every action.</div>',
        unsafe_allow_html=True,
    )

    pending_query = clicked_starter or clicked_followup or (typed_q.strip() if submitted and typed_q.strip() else None)
    if pending_query:
        safe_q = html.escape(pending_query)
        live_user_slot.markdown(
            f'<div class="doom-msg-enter" style="display:flex; justify-content:flex-end; margin-bottom:0.65rem;">'
            f'<div class="ask-user-bubble">{safe_q}</div></div>',
            unsafe_allow_html=True,
        )
        typing_slot.markdown(
            '<div class="ask-typing-pill doom-msg-enter">'
            '<span style="display:inline-flex; gap:4px;" aria-hidden="true">'
            '<span class="ask-dot"></span><span class="ask-dot"></span><span class="ask-dot"></span>'
            '</span><span>Reading student data</span></div>',
            unsafe_allow_html=True,
        )
        t0 = time.perf_counter()
        _dispatch_chat_query(pending_query, chat_ctx)
        dt = time.perf_counter() - t0
        if dt < 0.25:
            time.sleep(0.25 - dt)
        st.session_state["doom_animate_turn"] = len(st.session_state["chat_history"]) - 1
        live_user_slot.empty()
        typing_slot.empty()
        st.rerun(scope="app")


POPUP_SUGGESTIONS = [
    "Summarise the cohort",
    "Who needs help first?",
    "How do I approve a plan?",
]
POPUP_LINK_TOOLS = {"list_cases", "explain_student", "plan_for_student", "draft_message", "fairness_summary"}


def _get_shared_chat_context() -> tuple[dict, int]:
    """Build the shared chat engine context and intensive-support student count."""
    model, metrics = load_model_and_metrics()
    threshold = float(metrics["chosen_threshold"])
    raw_df, merged_df, _, fairness_df = load_dashboard_data()
    queue_df = load_case_queue()
    chat_ctx = {
        "model": model,
        "metrics": metrics,
        "threshold": threshold,
        "raw_df": raw_df,
        "recs_df": merged_df,
        "fairness_df": fairness_df,
        "queue_df": queue_df,
    }
    intensive_count = int((queue_df["plan_outcome"] == "Needs intensive support").sum())
    return chat_ctx, intensive_count


def _dispatch_chat_query(pending_query: str, chat_ctx: dict) -> dict:
    """Shared chat execution used by both Ask Assistant and the floating DR.DOOM popup."""
    if "chat_history" not in st.session_state:
        st.session_state["chat_history"] = []
    if "approved_cases" not in st.session_state:
        st.session_state["approved_cases"] = []
    if "chat_current_student" not in st.session_state:
        st.session_state["chat_current_student"] = None

    resolved_query = _resolve_student_followup(pending_query, st.session_state.get("chat_current_student"))
    recent_history = st.session_state["chat_history"][-2:]
    resp = ask_agent(resolved_query, chat_ctx, use_llm=True, history=recent_history)
    res_data = resp["result"].get("data", {})
    if isinstance(res_data, dict) and "student_id" in res_data and "error" not in resp["result"]:
        st.session_state["chat_current_student"] = int(res_data["student_id"])

    st.session_state["chat_history"].append({"role": "user", "content": pending_query})
    st.session_state["chat_history"].append(
        {
            "role": "assistant",
            "content": resp["answer_text"],
            "payload": resp["result"],
            "router_used": resp["router_used"],
            "router_label": resp.get("router_label", "Rule-based mode"),
        }
    )
    return resp


def _render_doom_eye_tracker() -> None:
    """Attach cursor tracking on parent document to update --doom-ex/--doom-ey on launcher."""
    tracker_html = """
    <script>
      (function() {
        try {
          var pWin = window.parent;
          var pDoc = pWin && pWin.document;
          if (!pDoc) return;
          var reduced = pWin.matchMedia && pWin.matchMedia('(prefers-reduced-motion: reduce)').matches;
          if (!pWin.__doomPopupEyeTracker) {
            pWin.__doomPopupEyeTracker = true;
            if (!reduced) {
              pDoc.addEventListener('mousemove', function(e) {
                var widget = pDoc.querySelector('.st-key-doom_widget');
                if (!widget) return;
                var rect = widget.getBoundingClientRect();
                var cx = rect.left + rect.width / 2;
                var cy = rect.top + rect.height / 2;
                var w = pWin.innerWidth || 1200;
                var h = pWin.innerHeight || 800;
                var dx = Math.max(-1, Math.min(1, (e.clientX - cx) / (w * 0.4)));
                var dy = Math.max(-1, Math.min(1, (e.clientY - cy) / (h * 0.4)));
                widget.style.setProperty('--doom-ex', (dx * 4.5).toFixed(2) + 'px');
                widget.style.setProperty('--doom-ey', (dy * 3.0).toFixed(2) + 'px');
              }, { passive: true });
            }
          }
          if (!pWin.__doomPopupAutoScrollV2 && typeof pWin.MutationObserver !== 'undefined') {
            pWin.__doomPopupAutoScrollV2 = true;
            var scrollBottom = function() {
              var marker = pDoc.querySelector('[data-testid="stPopoverBody"]:has(.doom-popup-anchor) .doom-scroll-bottom');
              if (!marker) return;
              try { marker.scrollIntoView({ block: 'end' }); } catch (e) {}
              var el = marker.parentElement;
              while (el && el !== pDoc.body) {
                var cs = pWin.getComputedStyle(el);
                if ((cs.overflowY === 'auto' || cs.overflowY === 'scroll') && el.scrollHeight > el.clientHeight + 2) {
                  el.scrollTop = el.scrollHeight;
                  break;
                }
                el = el.parentElement;
              }
            };
            var scheduleScroll = function() {
              pWin.requestAnimationFrame(scrollBottom);
              pWin.setTimeout(scrollBottom, 60);
            };
            var obs = new pWin.MutationObserver(scheduleScroll);
            obs.observe(pDoc.body, { childList: true, subtree: true });
            scheduleScroll();
          }
        } catch (err) {}
      })();
    </script>
    """
    with st.container(key="doom_eye_tracker"):
        st.markdown('<span class="doom-eye-anchor"></span>', unsafe_allow_html=True)
        components.html(tracker_html, height=0)


def render_floating_doom() -> None:
    """Render the fixed 56px DR.DOOM popover launcher, eye-tracking helper, and chat popup."""
    if "chat_history" not in st.session_state:
        st.session_state["chat_history"] = []
    if "approved_cases" not in st.session_state:
        st.session_state["approved_cases"] = []
    if "chat_current_student" not in st.session_state:
        st.session_state["chat_current_student"] = None

    is_dark = _active_theme_name() == "dark"
    chat_ctx, intensive_count = _get_shared_chat_context()

    _render_doom_eye_tracker()

    with st.container(key="doom_widget"):
        with st.popover("DR.DOOM", help="Ask DR.DOOM", key="doom_popover"):
            st.markdown('<span class="doom-popup-anchor"></span>', unsafe_allow_html=True)
            header_svg = _doom_small_avatar_svg(30, is_dark)
            st.markdown(
                f"""
                <div class="doom-pop-header">
                    {header_svg}
                    <div class="doom-pop-title">DR.DOOM</div>
                </div>
                <div style="border-bottom:1px solid var(--outline-variant); margin:0.5rem 0 0.55rem 0;"></div>
                """,
                unsafe_allow_html=True,
            )

            bot_avatar = _doom_small_avatar_svg(22, is_dark)
            anim_turn = st.session_state.pop("doom_animate_turn", -1)
            history = st.session_state["chat_history"]
            scroll_height = 285 if history else 230
            with st.container(height=scroll_height, border=False, autoscroll=True):
                if not history:
                    welcome = html.escape(
                        f"{intensive_count:,} students need intensive support right now. "
                        "Ask about a cohort summary, flagged students, or how to approve a plan."
                    )
                    st.markdown(
                        f'<div class="doom-msg-bot-row">{bot_avatar}'
                        f'<div class="doom-msg-bot-bubble">{welcome}</div></div>',
                        unsafe_allow_html=True,
                    )
                else:
                    for turn_idx, msg in enumerate(history):
                        anim_cls = " doom-msg-enter" if turn_idx == anim_turn else ""
                        if msg.get("role") == "user":
                            safe_u = html.escape(str(msg.get("content", "")))
                            st.markdown(
                                f'<div class="doom-msg-user-row{anim_cls}">'
                                f'<div class="doom-msg-user-bubble">{safe_u}</div></div>',
                                unsafe_allow_html=True,
                            )
                        else:
                            safe_b = html.escape(str(msg.get("content", ""))).replace("\n", "<br>")
                            st.markdown(
                                f'<div class="doom-msg-bot-row{anim_cls}">{bot_avatar}'
                                f'<div class="doom-msg-bot-bubble">{safe_b}</div></div>',
                                unsafe_allow_html=True,
                            )
                            payload = msg.get("payload") or {}
                            if payload.get("tool") in POPUP_LINK_TOOLS and "error" not in payload:
                                st.page_link(PAGE_ASSISTANT, label="Open in Ask Assistant")
                live_user_slot = st.empty()
                live_typing_slot = st.empty()
                st.markdown('<span class="doom-scroll-bottom" style="display:block; height:1px;"></span>', unsafe_allow_html=True)

            st.markdown(
                '<div style="border-top:1px solid var(--outline-variant); margin:0.45rem 0 0.45rem 0;"></div>',
                unsafe_allow_html=True,
            )

            clicked_chip = None
            if not history:
                c1, c2 = st.columns(2, gap="small")
                if c1.button(POPUP_SUGGESTIONS[0], key="doom_pop_chip_0", type="secondary", use_container_width=True):
                    clicked_chip = POPUP_SUGGESTIONS[0]
                if c2.button(POPUP_SUGGESTIONS[1], key="doom_pop_chip_1", type="secondary", use_container_width=True):
                    clicked_chip = POPUP_SUGGESTIONS[1]
                if st.button(POPUP_SUGGESTIONS[2], key="doom_pop_chip_2", type="secondary", use_container_width=True):
                    clicked_chip = POPUP_SUGGESTIONS[2]

            with st.form(key="doom_popup_form", clear_on_submit=True):
                in_col, send_col = st.columns([3.8, 1.2], gap="small", vertical_alignment="center")
                with in_col:
                    popup_q = st.text_input(
                        "Ask DR.DOOM",
                        placeholder="Ask about students or the site...",
                        label_visibility="collapsed",
                        key="doom_popup_text",
                    )
                with send_col:
                    popup_sent = st.form_submit_button("Send", type="primary", use_container_width=True)

            # Bottom muted router status badge
            badge_label = "Rule-based mode"
            for prev_msg in reversed(st.session_state["chat_history"]):
                if prev_msg.get("role") == "assistant":
                    badge_label = str(prev_msg.get("router_label") or "Rule-based mode")
                    break
            st.markdown(
                f'<div style="font-size:0.72rem; color:var(--on-surface-variant); text-align:right; margin-top:0.25rem;">'
                f'{html.escape(badge_label)}</div>',
                unsafe_allow_html=True,
            )

            pending = clicked_chip or (popup_q.strip() if popup_sent and popup_q.strip() else None)
            if pending:
                safe_q = html.escape(pending)
                live_user_slot.markdown(
                    f'<div class="doom-msg-user-row doom-msg-enter">'
                    f'<div class="doom-msg-user-bubble">{safe_q}</div></div>',
                    unsafe_allow_html=True,
                )
                live_typing_slot.markdown(
                    f'<div class="doom-msg-bot-row doom-msg-enter">{bot_avatar}'
                    '<div class="doom-msg-bot-bubble">'
                    '<span style="display:inline-flex; align-items:center; gap:5px;">'
                    '<span class="ask-dot"></span><span class="ask-dot"></span><span class="ask-dot"></span>'
                    '<span style="margin-left:3px; color:var(--on-surface-variant);">Thinking...</span>'
                    '</span></div></div>',
                    unsafe_allow_html=True,
                )
                t0 = time.perf_counter()
                _dispatch_chat_query(pending, chat_ctx)
                dt = time.perf_counter() - t0
                if dt < 0.25:
                    time.sleep(0.25 - dt)
                st.session_state["doom_animate_turn"] = len(st.session_state["chat_history"]) - 1
                live_user_slot.empty()
                live_typing_slot.empty()
                st.rerun(scope="app")


def page_ask_assistant() -> None:
    """Ask Assistant page matching Stitch ask_assistant (light & dark) with DR.DOOM mascot."""
    st.session_state["_current_page_name"] = "ask-assistant"
    _, merged_df, _, _ = load_dashboard_data()
    _render_sidebar_filters(merged_df)

    # Centered ~760px chat panel
    with st.container(border=True):
        st.markdown('<span class="ask-panel-anchor"></span>', unsafe_allow_html=True)
        _render_doom_chat_body(key_prefix="ask", include_minimise=False)


def _load_trust_artifacts():
    """Safely load metrics.json and fairness_oof.csv for Trust & Fairness."""
    metrics_path = MODELS_DIR / "metrics.json"
    fairness_path = MODELS_DIR / "fairness_oof.csv"
    if not metrics_path.exists() or not fairness_path.exists():
        return None, None
    try:
        with open(metrics_path, encoding="utf-8") as f:
            metrics = json.load(f)
        fairness_df = pd.read_csv(fairness_path)
    except Exception:
        return None, None
    return metrics, fairness_df


def _fairness_bar_row(label: str, val: float, striped: bool = False) -> str:
    """Render one labelled horizontal bar (pattern + colour + percentage, not colour alone)."""
    pct = max(0.0, min(100.0, float(val) * 100.0))
    fill_cls = "tf-bar-striped" if striped else "tf-bar-solid"
    return (
        '<div style="display:flex; align-items:center; gap:0.55rem;">'
        f'<span style="width:58px; font-size:0.82rem; color:var(--on-surface-variant); flex-shrink:0;">{label}</span>'
        '<div style="flex:1; height:10px; border-radius:9999px; background:var(--surface-highest); overflow:hidden;">'
        f'<div class="{fill_cls}" style="width:{pct:.1f}%;"></div>'
        '</div>'
        f'<span style="width:46px; text-align:right; font-size:0.82rem; font-weight:600; color:var(--on-surface); font-variant-numeric:tabular-nums;">{pct:.1f}%</span>'
        '</div>'
    )


def page_trust_fairness() -> None:
    """Trust & Fairness page matching Stitch trust_fairness (light & dark) in plain English."""
    st.markdown('<div class="ssr-page-title">Can you trust these results?</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="ssr-page-sub">Here is how accurate the tool is, whether it treats students fairly, and what it cannot do.</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="ssr-proxy-note">Risk is based on exam scores, an early warning sign of dropout.</div>',
        unsafe_allow_html=True,
    )

    metrics, fairness_df = _load_trust_artifacts()
    if metrics is None or fairness_df is None:
        st.info("Results are not available yet. Run the training step first.")
        return

    try:
        tm = metrics["test_metrics"]
        bl = metrics["trivial_baseline_test"]
        x_catch = round(float(tm["recall"]) * 100)
        y_right = round(float(tm["precision"]) * 100)
        n_test = int(sum(sum(row) for row in tm["confusion_matrix"]))
        b_catch = round(float(bl["recall"]) * 100)
        b_right = round(float(bl["precision"]) * 100)

        def _rate(attr: str, sub: str) -> float:
            sub_rows = fairness_df[(fairness_df["attribute"] == attr) & (fairness_df["subgroup"] == sub)]
            if sub_rows.empty:
                raise KeyError(f"Missing subgroup {attr}={sub}")
            return float(sub_rows.iloc[0]["recall"])

        f_rate = _rate("Gender", "Female")
        m_rate = _rate("Gender", "Male")
        priv_rate = _rate("School_Type", "Private")
        pub_rate = _rate("School_Type", "Public")
        ld_no_rate = _rate("Learning_Disabilities", "No")
        ld_yes_rate = _rate("Learning_Disabilities", "Yes")
    except Exception:
        st.info("Results are not available yet. Run the training step first.")
        return

    f_whole = round(f_rate * 100)
    m_whole = round(m_rate * 100)
    if f_whole == m_whole:
        gender_sentence = f"Boys and girls who are at risk are caught at almost the same rate ({m_whole}% each)."
    else:
        gender_sentence = f"Boys and girls who are at risk are caught at almost the same rate ({m_whole}% vs {f_whole}%)."

    # Three Cards in a Row (stack on narrow screens)
    c1, c2, c3 = st.columns(3, gap="large")

    with c1:
        st.markdown(
            f"""
            <div class="tf-card">
                <span class="tf-cards-anchor"></span>
                <div style="display:flex; flex-direction:column; gap:0.85rem;">
                    <div style="display:flex; align-items:center; gap:0.65rem;">
                        <div class="tf-icon-circle">
                            <span class="material-symbols-outlined" style="font-size:20px;" aria-hidden="true">verified</span>
                        </div>
                        <div style="font-family:var(--font-display); font-size:1.25rem; font-weight:700; color:var(--on-surface);">How accurate is it?</div>
                    </div>
                    <div style="font-family:var(--font-display); font-size:1.12rem; font-weight:600; line-height:1.35; color:var(--on-surface);">
                        It catches about {x_catch} of every 100 students who fall behind.
                    </div>
                    <div style="font-size:0.94rem; color:var(--on-surface-variant);">
                        When it flags a student, it is right about {y_right} times out of 100.
                    </div>
                    <div style="font-size:0.86rem; color:var(--on-surface-variant);">
                        Checked on {n_test:,} students the tool had never seen.
                    </div>
                </div>
                <div style="background:var(--surface-low); border:1px solid var(--outline-variant); border-radius:var(--radius-md); padding:0.85rem 1rem;">
                    <div style="font-size:0.85rem; line-height:1.45; color:var(--on-surface-variant);">
                        A simple rule (attendance below 75%) catches {b_catch} of 100 but is right only {b_right} times out of 100.
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with c2:
        bars_html = (
            '<div style="background:var(--surface-low); border:1px solid var(--outline-variant); border-radius:var(--radius-md); padding:0.85rem 1rem; display:flex; flex-direction:column; gap:0.75rem;">'
            '<div style="display:flex; flex-direction:column; gap:0.25rem;">'
            '<div style="font-size:0.78rem; font-weight:600; color:var(--on-surface);">Gender</div>'
            + _fairness_bar_row("Female", f_rate, striped=False)
            + _fairness_bar_row("Male", m_rate, striped=True)
            + '</div>'
            '<div style="display:flex; flex-direction:column; gap:0.25rem;">'
            '<div style="font-size:0.78rem; font-weight:600; color:var(--on-surface);">School type</div>'
            + _fairness_bar_row("Private", priv_rate, striped=False)
            + _fairness_bar_row("Public", pub_rate, striped=True)
            + '</div>'
            '<div style="display:flex; flex-direction:column; gap:0.25rem;">'
            '<div style="font-size:0.78rem; font-weight:600; color:var(--on-surface);">Learning disability</div>'
            + _fairness_bar_row("No", ld_no_rate, striped=False)
            + _fairness_bar_row("Yes", ld_yes_rate, striped=True)
            + '</div>'
            '</div>'
        )
        st.markdown(
            f"""
            <div class="tf-card">
                <div style="display:flex; flex-direction:column; gap:0.75rem;">
                    <div style="display:flex; align-items:center; gap:0.65rem;">
                        <div class="tf-icon-circle">
                            <span class="material-symbols-outlined" style="font-size:20px;" aria-hidden="true">balance</span>
                        </div>
                        <div style="font-family:var(--font-display); font-size:1.25rem; font-weight:700; color:var(--on-surface);">Is it fair?</div>
                    </div>
                    <div style="font-size:0.92rem; color:var(--on-surface);">{gender_sentence}</div>
                    {bars_html}
                </div>
                <div style="font-size:0.83rem; line-height:1.45; color:var(--on-surface-variant);">
                    Gender, family income, school type, distance from home and parental education never drive recommendations; learning disability only triggers special-education support.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with c3:
        st.markdown(
            """
            <div class="tf-card">
                <div style="display:flex; flex-direction:column; gap:1rem;">
                    <div style="display:flex; align-items:center; gap:0.65rem;">
                        <div class="tf-icon-circle">
                            <span class="material-symbols-outlined" style="font-size:20px;" aria-hidden="true">info</span>
                        </div>
                        <div style="font-family:var(--font-display); font-size:1.25rem; font-weight:700; color:var(--on-surface);">What it cannot do</div>
                    </div>
                    <div style="display:flex; align-items:flex-start; gap:0.6rem;">
                        <span class="material-symbols-outlined" style="font-size:20px; color:var(--cyan-accent); margin-top:2px; flex-shrink:0;" aria-hidden="true">warning</span>
                        <div style="font-size:0.94rem; line-height:1.45; color:var(--on-surface);">
                            It does not know who will actually drop out. It uses exam scores as an early warning sign.
                        </div>
                    </div>
                    <div style="display:flex; align-items:flex-start; gap:0.6rem;">
                        <span class="material-symbols-outlined" style="font-size:20px; color:var(--cyan-accent); margin-top:2px; flex-shrink:0;" aria-hidden="true">science</span>
                        <div style="font-size:0.94rem; line-height:1.45; color:var(--on-surface);">
                            The data we tested on is cleaner than real schools, so results may be lower in practice.
                        </div>
                    </div>
                    <div style="display:flex; align-items:flex-start; gap:0.6rem;">
                        <span class="material-symbols-outlined" style="font-size:20px; color:var(--cyan-accent); margin-top:2px; flex-shrink:0;" aria-hidden="true">how_to_reg</span>
                        <div style="font-size:0.94rem; line-height:1.45; color:var(--on-surface);">
                            It suggests actions. A person approves every one.
                        </div>
                    </div>
                </div>
                <div></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown('<div style="height: 1.5rem;"></div>', unsafe_allow_html=True)
    st.markdown(
        '<div style="font-family:var(--font-display); font-size:1.25rem; font-weight:700; color:var(--on-surface); margin-bottom:0.6rem;">Plain-English glossary</div>',
        unsafe_allow_html=True,
    )
    with st.expander("Chance of falling behind", expanded=True):
        st.write(
            "An estimate of how likely a student is to struggle on upcoming exams based on their "
            "attendance, study habits, and support access."
        )
    with st.expander("Quick win", expanded=False):
        st.write(
            "A student whose risk is expected to drop sharply with a few practical changes, such as "
            "raising attendance, adding study hours, or starting tutoring."
        )
    with st.expander("Needs intensive support", expanded=False):
        st.write(
            "A student who is unlikely to improve from small habit changes alone and should be paired "
            "with one-to-one help or a counsellor referral."
        )


FEEDBACK_RECIPIENT = "rajanm8851@gmail.com"
FEEDBACK_LOG_PATH = PROJECT_ROOT / "reports" / "feedback_submissions.jsonl"


def _get_smtp_config() -> dict | None:
    """Read optional SMTP credentials from st.secrets or environment variables."""
    keys = ["SMTP_HOST", "SMTP_PORT", "SMTP_USER", "SMTP_PASSWORD"]
    cfg = {}
    for k in keys:
        val = os.environ.get(k)
        if not val:
            try:
                val = st.secrets.get(k)
            except Exception:
                val = None
        if val:
            cfg[k] = str(val).strip()
    if cfg.get("SMTP_HOST") and cfg.get("SMTP_USER") and cfg.get("SMTP_PASSWORD"):
        cfg.setdefault("SMTP_PORT", "587")
        return cfg
    return None


def _format_feedback_body(entry: dict) -> str:
    """Build a clean plain-text email body from a feedback form entry."""
    return (
        f"Role: {entry['role']}\n"
        f"Type: {entry['feedback_type']}\n"
        f"Page / Area: {entry['page_area']}\n"
        f"Contact Email: {entry['sender_email'] or 'Not provided'}\n"
        f"Submitted At: {entry['submitted_at']}\n\n"
        f"Subject: {entry['subject']}\n\n"
        f"Details:\n{entry['details']}\n"
    )


def _build_feedback_gmail_url(entry: dict) -> str:
    """Build a direct Gmail web-compose URL addressed to rajanm8851@gmail.com."""
    subj = f"[Student Support Radar - {entry['feedback_type']}] {entry['subject']}"
    body = _format_feedback_body(entry)
    return (
        f"https://mail.google.com/mail/?view=cm&fs=1"
        f"&to={quote(FEEDBACK_RECIPIENT)}&su={quote(subj)}&body={quote(body)}"
    )


def _build_feedback_mailto(entry: dict) -> str:
    """Build a pre-filled mailto: URL addressed to rajanm8851@gmail.com."""
    subj = f"[Student Support Radar - {entry['feedback_type']}] {entry['subject']}"
    body = _format_feedback_body(entry)
    return f"mailto:{FEEDBACK_RECIPIENT}?subject={quote(subj)}&body={quote(body)}"


def _send_feedback_email(entry: dict) -> tuple[bool, str]:
    """Send feedback to rajanm8851@gmail.com via SMTP if configured."""
    cfg = _get_smtp_config()
    if cfg is None:
        return False, "SMTP not configured"

    msg = EmailMessage()
    msg["From"] = cfg["SMTP_USER"]
    msg["To"] = FEEDBACK_RECIPIENT
    msg["Subject"] = f"[Student Support Radar - {entry['feedback_type']}] {entry['subject']}"
    if entry.get("sender_email") and "@" in entry["sender_email"]:
        msg["Reply-To"] = entry["sender_email"]
    msg.set_content(_format_feedback_body(entry))

    try:
        port = int(cfg.get("SMTP_PORT", "587"))
        with smtplib.SMTP(cfg["SMTP_HOST"], port, timeout=10) as server:
            server.starttls()
            server.login(cfg["SMTP_USER"], cfg["SMTP_PASSWORD"])
            server.send_message(msg)
        return True, "sent"
    except Exception as exc:
        return False, str(exc)


def page_feedback() -> None:
    """Feedback & Bug Report page for mentors and advisors beside Trust & Fairness."""
    st.markdown('<div class="ssr-page-title">Share feedback or report a bug</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="ssr-page-sub">Mentors and advisors can report bugs, suggest improvements, or share notes directly with the team.</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="ssr-proxy-note">Risk is based on exam scores, an early warning sign of dropout.</div>',
        unsafe_allow_html=True,
    )

    if "feedback_submissions" not in st.session_state:
        st.session_state["feedback_submissions"] = []

    smtp_ready = _get_smtp_config() is not None
    col_form, col_info = st.columns([1.45, 1.0], gap="large")

    with col_form:
        with st.form("advisor_feedback_form", clear_on_submit=False):
            r_col1, r_col2 = st.columns(2, gap="small")
            with r_col1:
                role = st.selectbox(
                    "Your role",
                    options=["Mentor", "Advisor", "Faculty / Coordinator", "Other"],
                    index=0,
                    key="fb_role",
                )
            with r_col2:
                feedback_type = st.selectbox(
                    "Feedback type",
                    options=["Bug Report", "Site / UI Feedback", "Feature Suggestion", "Intervention / Model Question"],
                    index=0,
                    key="fb_type",
                )

            page_area = st.selectbox(
                "Page or area",
                options=["Overall Site", "Overview", "Students", "Student Detail", "Action Queue", "Ask Assistant", "Trust & Fairness"],
                index=0,
                key="fb_area",
            )
            subject = st.text_input(
                "Short summary",
                placeholder="e.g., Button contrast issue on Students page",
                key="fb_subject",
            )
            sender_email = st.text_input(
                "Your email (optional, if you would like a reply)",
                placeholder="mentor@school.edu",
                key="fb_email",
            )
            details = st.text_area(
                "Details or steps to reproduce",
                placeholder="Share what happened, what you expected, or suggestions to help mentors/advisors. Please avoid entering student names or private details.",
                height=155,
                key="fb_details",
            )
            submitted = st.form_submit_button("Submit feedback", type="primary", use_container_width=True)

        if submitted:
            if not subject.strip() or not details.strip():
                st.warning("Please enter both a short summary and details before submitting.")
            else:
                entry = {
                    "role": role,
                    "feedback_type": feedback_type,
                    "page_area": page_area,
                    "subject": subject.strip(),
                    "sender_email": sender_email.strip(),
                    "details": details.strip(),
                    "submitted_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "recipient": FEEDBACK_RECIPIENT,
                }
                FEEDBACK_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
                with open(FEEDBACK_LOG_PATH, "a", encoding="utf-8") as f:
                    f.write(json.dumps(entry) + "\n")

                sent_ok, status_msg = _send_feedback_email(entry)
                entry["delivery_status"] = "Sent by email" if sent_ok else "Ready in email app / saved locally"
                st.session_state["feedback_submissions"].insert(0, entry)
                st.session_state["fb_last_entry"] = entry
                st.session_state["fb_last_sent"] = sent_ok
                st.session_state["fb_last_status"] = status_msg

                if sent_ok:
                    st.success(f"Feedback sent to {FEEDBACK_RECIPIENT}.")
                elif status_msg == "SMTP not configured":
                    st.info(
                        f"Feedback saved locally. Click **Open Gmail Compose** on the right to send directly to **{FEEDBACK_RECIPIENT}**."
                    )
                else:
                    st.warning(
                        f"Automatic email delivery failed ({status_msg}). Your note was saved locally—use **Open Gmail Compose** on the right to send to **{FEEDBACK_RECIPIENT}**."
                    )

    with col_info:
        st.markdown(
            f"""
            <div class="ui-card">
                <div style="font-family:var(--font-display); font-size:1.05rem; font-weight:700; color:var(--on-surface); margin-bottom:0.35rem;">
                    Where feedback goes
                </div>
                <div style="font-size:0.88rem; color:var(--on-surface-variant); line-height:1.45;">
                    All bug reports and mentor/advisor feedback are directed to
                    <span class="ssr-mono" style="color:var(--on-surface); font-weight:600;">{FEEDBACK_RECIPIENT}</span>.
                </div>
                <div style="font-size:0.8rem; color:var(--on-surface-variant); margin-top:0.45rem;">
                    Delivery mode: <b>{"Automatic SMTP enabled" if smtp_ready else "Email app link + local log"}</b>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        last_entry = st.session_state.get("fb_last_entry")
        if last_entry is not None:
            gmail_url = _build_feedback_gmail_url(last_entry)
            mailto_url = _build_feedback_mailto(last_entry)
            st.link_button(
                f"Open Gmail Compose (Send to {FEEDBACK_RECIPIENT})",
                gmail_url,
                type="primary" if not st.session_state.get("fb_last_sent") else "secondary",
                use_container_width=True,
            )
            st.link_button(
                "Open Default Mail App (mailto)",
                mailto_url,
                type="secondary",
                use_container_width=True,
            )
            with st.expander("Copy formatted message", expanded=False):
                st.code(_format_feedback_body(last_entry), language="text")

        if st.session_state["feedback_submissions"]:
            st.markdown(
                '<div style="font-size:0.9rem; font-weight:600; color:var(--on-surface); margin:0.6rem 0 0.35rem 0;">Submitted in this session</div>',
                unsafe_allow_html=True,
            )
            for item in st.session_state["feedback_submissions"][:5]:
                safe_subj = str(item["subject"]).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
                st.markdown(
                    f"""
                    <div class="ui-card" style="padding:0.75rem 0.9rem; margin-bottom:0.45rem;">
                        <div style="display:flex; justify-content:space-between; font-size:0.78rem; color:var(--on-surface-variant);">
                            <span>{item['feedback_type']} · {item['page_area']}</span>
                            <span>{item['submitted_at']}</span>
                        </div>
                        <div style="font-size:0.9rem; font-weight:600; color:var(--on-surface); margin-top:0.15rem;">{safe_subj}</div>
                        <div style="font-size:0.78rem; color:var(--on-surface-variant); margin-top:0.15rem;">{item['delivery_status']}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        with st.expander("Optional: enable direct background email (SMTP)", expanded=False):
            st.caption(
                "Add `SMTP_HOST`, `SMTP_PORT` (`587`), `SMTP_USER`, and `SMTP_PASSWORD` "
                "(e.g. Gmail App Password) to `.streamlit/secrets.toml` or environment variables."
            )


# Top-level navigation pages (Student Detail is hidden and opened via "View" in Students)
PAGE_OVERVIEW = st.Page(page_overview, title="Overview", url_path="overview", default=True)
PAGE_STUDENTS = st.Page(page_students, title="Students", url_path="students")
PAGE_DETAIL = st.Page(page_student_detail, title="Student Detail", url_path="student-detail", visibility="hidden")
PAGE_QUEUE = st.Page(page_action_queue, title="Action Queue", url_path="action-queue")
PAGE_ASSISTANT = st.Page(page_ask_assistant, title="Ask Assistant", url_path="ask-assistant")
PAGE_TRUST = st.Page(page_trust_fairness, title="Trust & Fairness", url_path="trust-fairness")
PAGE_FEEDBACK = st.Page(page_feedback, title="Feedback", url_path="feedback")


def main() -> None:
    """Render shared Stitch header, CSS theme variables, and top st.navigation."""
    if "theme" not in st.session_state:
        st.session_state["theme"] = "dark"
    st.session_state["_current_page_name"] = ""

    inject_custom_css()
    render_stitch_header()

    pg = st.navigation(
        [PAGE_OVERVIEW, PAGE_STUDENTS, PAGE_DETAIL, PAGE_QUEUE, PAGE_ASSISTANT, PAGE_TRUST, PAGE_FEEDBACK],
        position="top",
    )
    pg.run()

    if pg is not PAGE_ASSISTANT and st.session_state.get("_current_page_name") != "ask-assistant":
        render_floating_doom()


if __name__ == "__main__":
    main()
