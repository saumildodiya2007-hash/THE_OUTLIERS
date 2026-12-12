"""
Tool-based conversational agent layer ("Ask the Agent") for the Early Academic Risk
dashboard.

Design rule: the LLM never writes numbers or sees student data, student IDs, scores,
or drivers. Questions are routed to a fixed set of Python tools, executed locally,
and answered strictly from code templates.
"""

import json
import re
import sys
import urllib.request
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agent import (
    _get_llm_api_key,
    build_case_queue,
    draft_outreach,
    format_risk_pct,
    simulate_interventions,
    sort_case_queue,
)
from src.features import clean_data, load_raw_data
from src.train import MODELS_DIR, predict_from_raw


ALLOWED_WHATIF_KEYS = {"Attendance", "Hours_Studied", "Tutoring_Sessions"}
SENSITIVE_TERMS = {
    "gender",
    "male",
    "female",
    "boy",
    "boys",
    "girl",
    "girls",
    "sex",
    "income",
    "family income",
    "low income",
    "high income",
    "rich",
    "poor",
    "wealthy",
    "school type",
    "public school",
    "private school",
    "distance",
    "distance from home",
    "far from school",
    "near school",
    "parental education",
    "parent education",
    "parents education",
}

FEATURE_LABELS = {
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

OUTCOME_LABELS = {
    "Quick win": "Likely to improve",
    "Needs intensive support": "Needs intensive support",
}

EXAMPLE_QUESTIONS = [
    "Summarise the cohort",
    "Show 5 high-risk students likely to improve",
    "Why is student 5515 at risk?",
    "Draft a mentor message for student 1101",
]

ALLOWED_TOOLS = {
    "cohort_summary",
    "list_cases",
    "explain_student",
    "plan_for_student",
    "draft_message",
    "what_if",
    "model_metrics",
    "fairness_summary",
    "help",
}


def _pretty_feature(name: str) -> str:
    """Map raw feature names to user-facing display labels."""
    return FEATURE_LABELS.get(name, name.replace("_", " ").capitalize())


def _format_drivers_plain(drivers_str: str) -> str:
    """Convert raw SHAP driver text into plain-English labels without raw SHAP numbers."""
    parts = []
    for item in str(drivers_str).split("|"):
        token = item.strip()
        if not token:
            continue
        match = re.match(
            r"^([A-Za-z_]+)\s*\(([+-]?\d+(?:\.\d+)?)(,\s*context,\s*not actionable)?\)$",
            token,
        )
        if match:
            col = _pretty_feature(match.group(1))
            val = float(match.group(2))
            is_ctx = bool(match.group(3))
            if is_ctx:
                parts.append(f"{col} (context only)")
            else:
                parts.append(f"{col} ({'raises risk' if val >= 0 else 'lowers risk'})")
        else:
            parts.append(_pretty_feature(token))
    return ", ".join(parts)


def load_agent_context() -> dict:
    """Load data, model, metrics, queue, and fairness tables once for standalone or UI calls."""
    import joblib

    model = joblib.load(MODELS_DIR / "best_model.joblib")
    with open(MODELS_DIR / "metrics.json", encoding="utf-8") as f:
        metrics = json.load(f)
    raw_df = clean_data(load_raw_data(PROJECT_ROOT / "data" / "StudentPerformanceFactors.csv"))
    recs_df = pd.read_csv(MODELS_DIR / "student_recommendations.csv")
    fairness_df = pd.read_csv(MODELS_DIR / "fairness_oof.csv")
    queue_df = build_case_queue(
        raw_df,
        recs_df,
        model=model,
        threshold=float(metrics["chosen_threshold"]),
    )
    return {
        "model": model,
        "metrics": metrics,
        "threshold": float(metrics["chosen_threshold"]),
        "raw_df": raw_df,
        "recs_df": recs_df,
        "fairness_df": fairness_df,
        "queue_df": queue_df,
    }


# ----------------------------------------------------------------------
# TOOL IMPLEMENTATIONS
# ----------------------------------------------------------------------
def cohort_summary(ctx: dict) -> dict:
    """Return high-level cohort risk and intervention counts."""
    recs_df = ctx["recs_df"]
    queue_df = ctx["queue_df"]
    total = len(recs_df)
    high_n = int((recs_df["risk_band"] == "High").sum())
    med_n = int((recs_df["risk_band"] == "Medium").sum())
    low_n = int((recs_df["risk_band"] == "Low").sum())
    avg_risk = float(recs_df["risk_score"].mean())
    likely_n = int((queue_df["plan_outcome"] == "Quick win").sum())
    intensive_n = int((queue_df["plan_outcome"] == "Needs intensive support").sum())

    return {
        "tool": "cohort_summary",
        "data": {
            "total": total,
            "high_count": high_n,
            "high_pct": round(high_n / total * 100, 1),
            "medium_count": med_n,
            "medium_pct": round(med_n / total * 100, 1),
            "low_count": low_n,
            "low_pct": round(low_n / total * 100, 1),
            "avg_risk_pct": round(avg_risk * 100, 1),
            "likely_to_improve": likely_n,
            "needs_intensive_support": intensive_n,
        },
    }


def list_cases(
    ctx: dict,
    band: str | None = None,
    outcome: str | None = None,
    n: int = 5,
    sort: str = "likely",
) -> dict:
    """Return top N filtered cases from the prioritised queue."""
    n = max(1, min(int(n), 25))
    queue_df = ctx["queue_df"]

    sort_map = {
        "likely": "Quick wins first",
        "risk": "Highest risk",
        "intensive": "Needs intensive support",
    }
    sort_mode = sort_map.get(sort, "Quick wins first")
    df = sort_case_queue(queue_df, sort_mode)

    if band in {"High", "Medium"}:
        df = df[df["risk_band"] == band]
    if outcome in {"Quick win", "Needs intensive support"}:
        df = df[df["plan_outcome"] == outcome]

    sliced = df.head(n).copy()
    return {
        "tool": "list_cases",
        "data": sliced,
        "meta": {"band": band, "outcome": outcome, "n": len(sliced), "sort": sort},
    }


def _validate_student_id(ctx: dict, student_id: int | None) -> int | None:
    """Validate that student_id is within the dataset index range."""
    if student_id is None:
        return None
    try:
        sid = int(student_id)
    except (TypeError, ValueError):
        return None
    if 0 <= sid < len(ctx["raw_df"]):
        return sid
    return None


def _unknown_student_error(tool_name: str, student_id) -> dict:
    """Return a clean user-facing error dict when a student ID does not exist."""
    return {
        "tool": tool_name,
        "error": f"I could not find student {student_id}. Check the number and try again.",
    }


def explain_student(ctx: dict, student_id: int) -> dict:
    """Return risk level, score, plain-English main factors, and recommended actions."""
    sid = _validate_student_id(ctx, student_id)
    if sid is None:
        return _unknown_student_error("explain_student", student_id)

    rec = ctx["recs_df"].iloc[sid]
    raw = ctx["raw_df"].iloc[sid]
    return {
        "tool": "explain_student",
        "data": {
            "student_id": sid,
            "risk_score": float(rec["risk_score"]),
            "risk_pct": format_risk_pct(float(rec["risk_score"])),
            "risk_band": str(rec["risk_band"]),
            "top_3_drivers": str(rec["top_3_drivers"]),
            "drivers_plain": _format_drivers_plain(str(rec["top_3_drivers"])),
            "recommended_actions": str(rec["recommended_actions"]),
            "attendance": int(raw["Attendance"]),
            "hours_studied": int(raw["Hours_Studied"]),
            "tutoring_sessions": int(raw["Tutoring_Sessions"]),
        },
    }


def plan_for_student(ctx: dict, student_id: int) -> dict:
    """Return the simulated top-2 intervention plan and expected outcome for a student."""
    sid = _validate_student_id(ctx, student_id)
    if sid is None:
        return _unknown_student_error("plan_for_student", student_id)

    queue_match = ctx["queue_df"][ctx["queue_df"]["student_id"] == sid]
    if queue_match.empty:
        rec = ctx["recs_df"].iloc[sid]
        return {
            "tool": "plan_for_student",
            "data": {
                "student_id": sid,
                "risk_band": str(rec["risk_band"]),
                "risk_before": float(rec["risk_score"]),
                "risk_after": float(rec["risk_score"]),
                "risk_before_pct": format_risk_pct(float(rec["risk_score"])),
                "risk_after_pct": format_risk_pct(float(rec["risk_score"])),
                "plan_actions": "No intervention needed, routine monitoring",
                "plan_changes": "Student is already in the Low risk band.",
                "plan_outcome": "Quick win",
                "outcome_label": "Low risk (routine monitoring)",
                "approvable": False,
                "case_row": None,
            },
        }

    case_row = queue_match.iloc[0]
    raw_row = ctx["raw_df"].iloc[sid]
    sims = simulate_interventions(raw_row, model=ctx["model"], threshold=ctx["threshold"])
    return {
        "tool": "plan_for_student",
        "data": {
            "student_id": sid,
            "risk_band": str(case_row["risk_band"]),
            "risk_before": float(case_row["risk_before"]),
            "risk_after": float(case_row["risk_after"]),
            "risk_before_pct": str(case_row["risk_before_pct"]),
            "risk_after_pct": str(case_row["risk_after_pct"]),
            "plan_actions": str(case_row["plan_actions"]),
            "plan_changes": str(case_row["plan_changes"]),
            "plan_outcome": str(case_row["plan_outcome"]),
            "outcome_label": OUTCOME_LABELS.get(str(case_row["plan_outcome"]), str(case_row["plan_outcome"])),
            "sims": sims,
            "approvable": True,
            "case_row": case_row,
        },
    }


def draft_message(ctx: dict, student_id: int, audience: str = "mentor") -> dict:
    """Draft an outreach message for mentor, student, or parent using code templates."""
    sid = _validate_student_id(ctx, student_id)
    if sid is None:
        return _unknown_student_error("draft_message", student_id)

    aud = audience.lower() if audience and audience.lower() in {"mentor", "student", "parent"} else "mentor"
    queue_match = ctx["queue_df"][ctx["queue_df"]["student_id"] == sid]
    raw_row = ctx["raw_df"].iloc[sid]

    if queue_match.empty:
        rec = ctx["recs_df"].iloc[sid]
        case_row = pd.Series(
            {
                "priority_rank": 0,
                "student_id": sid,
                "risk_band": str(rec["risk_band"]),
                "risk_before": round(float(rec["risk_score"]), 2),
                "risk_after": round(float(rec["risk_score"]), 2),
                "log_odds": 0.0,
                "log_odds_after": 0.0,
                "log_odds_drop": 0.0,
                "plan_actions": "Advisor check-in",
                "plan_outcome": "Quick win",
            }
        )
        approvable = False
    else:
        case_row = queue_match.iloc[0]
        approvable = True

    message = draft_outreach(case_row, audience=aud, raw_row=raw_row)
    return {
        "tool": "draft_message",
        "data": {
            "student_id": sid,
            "audience": aud,
            "message": message,
            "plan_actions": str(case_row["plan_actions"]),
            "plan_outcome": str(case_row["plan_outcome"]),
            "approvable": approvable,
            "case_row": case_row if approvable else None,
        },
    }


def what_if(ctx: dict, student_id: int, changes: dict) -> dict:
    """Simulate actionable what-if changes (Attendance, Hours_Studied, Tutoring_Sessions only)."""
    sid = _validate_student_id(ctx, student_id)
    if sid is None:
        return _unknown_student_error("what_if", student_id)

    clean_changes = {}
    bounds = {"Attendance": (60, 100), "Hours_Studied": (1, 44), "Tutoring_Sessions": (0, 8)}
    for k, v in (changes or {}).items():
        if k not in ALLOWED_WHATIF_KEYS:
            return help_tool(out_of_scope=True, sensitive=True)
        try:
            raw_num = int(v)
        except (TypeError, ValueError):
            return {
                "tool": "what_if",
                "error": f"Please enter a whole number for {_pretty_feature(k).lower()}.",
            }
        if k == "Attendance" and (raw_num < 0 or raw_num > 100):
            return {
                "tool": "what_if",
                "error": f"Attendance must be between 0% and 100% (you entered {raw_num}%). Please try a realistic value.",
            }
        if k == "Hours_Studied" and (raw_num < 0 or raw_num > 168):
            return {
                "tool": "what_if",
                "error": f"Study hours must be between 0 and 168 hours per week (you entered {raw_num}). Please try a realistic value.",
            }
        if k == "Tutoring_Sessions" and (raw_num < 0 or raw_num > 30):
            return {
                "tool": "what_if",
                "error": f"Tutoring sessions must be 0 or more (you entered {raw_num}). Please try a realistic value.",
            }
        lo, hi = bounds[k]
        clean_changes[k] = max(lo, min(hi, raw_num))

    if not clean_changes:
        return {
            "tool": "what_if",
            "error": "Please specify at least one actionable change (Attendance, Study hours, or Tutoring sessions).",
        }

    raw_row = ctx["raw_df"].iloc[sid].copy()
    rec = ctx["recs_df"].iloc[sid]
    before_prob = float(rec["risk_score"])
    before_band = str(rec["risk_band"])

    applied = []
    for k, new_val in clean_changes.items():
        old_val = int(raw_row[k])
        raw_row[k] = new_val
        applied.append(f"{_pretty_feature(k)}: {old_val} -> {new_val}")

    after_pred = predict_from_raw(
        pd.DataFrame([raw_row]),
        model=ctx["model"],
        threshold=ctx["threshold"],
    ).iloc[0]
    after_prob = float(after_pred["risk_score"])
    after_band = str(after_pred["risk_band"])

    return {
        "tool": "what_if",
        "data": {
            "student_id": sid,
            "changes": clean_changes,
            "applied_text": ", ".join(applied),
            "before_prob": before_prob,
            "after_prob": after_prob,
            "before_pct": format_risk_pct(before_prob),
            "after_pct": format_risk_pct(after_prob),
            "before_band": before_band,
            "after_band": after_band,
        },
    }


def model_metrics(ctx: dict) -> dict:
    """Return held-out test metrics and baseline comparison from models/metrics.json."""
    m = ctx["metrics"]
    return {
        "tool": "model_metrics",
        "data": {
            "best_model": m["best_model"],
            "feature_set": m["feature_set"],
            "threshold": float(m["chosen_threshold"]),
            "test": m["test_metrics"],
            "baseline": m["trivial_baseline_test"],
        },
    }


def fairness_summary(ctx: dict) -> dict:
    """Return OOF subgroup fairness metrics and max-min recall gaps."""
    fdf = ctx["fairness_df"].copy()
    gaps = {}
    for attr, grp in fdf.groupby("attribute"):
        gaps[attr] = {
            "recall_gap": round(float(grp["recall"].max() - grp["recall"].min()), 4),
            "precision_gap": round(float(grp["precision"].max() - grp["precision"].min()), 4),
        }
    return {
        "tool": "fairness_summary",
        "data": fdf,
        "meta": {"gaps": gaps},
    }


def help_tool(out_of_scope: bool = False, sensitive: bool = False) -> dict:
    """Return capability overview and 4 example questions."""
    return {
        "tool": "help",
        "data": {
            "out_of_scope": out_of_scope,
            "sensitive": sensitive,
            "examples": EXAMPLE_QUESTIONS,
        },
    }


# ----------------------------------------------------------------------
# ROUTERS (RULE-BASED + OPTIONAL LLM JSON ROUTER)
# ----------------------------------------------------------------------
def _extract_student_id(text: str) -> int | None:
    """Extract student ID from patterns like 'student 5515', '#5515', 'id 5515', or 'what if 5515'."""
    match = re.search(r"(?:student|id)\s*#?\s*(-?\d+)|#(-?\d+)", text, flags=re.IGNORECASE)
    if match:
        return int(match.group(1) or match.group(2))
    fallback = re.search(r"(?:what\s*if|for|about|explain)\s+(\d{2,5})\b", text, flags=re.IGNORECASE)
    if fallback:
        return int(fallback.group(1))
    return None


def _extract_whatif_changes(text: str) -> dict:
    """Parse Attendance, Hours_Studied, and Tutoring_Sessions numbers from a what-if question."""
    cleaned = re.sub(r"(?:student|id)\s*#?\s*-?\d+|#-?\d+", " ", text, flags=re.IGNORECASE)
    cleaned = re.sub(r"(?:what\s*if|for|about|explain)\s+\d{2,5}\b", " ", cleaned, flags=re.IGNORECASE)

    changes = {}
    att_m = re.search(
        r"(?:attendance|attended)\s*(?:to|at|=|of|is|was)?\s*(-?\d+)\s*%?|(-?\d+)\s*%\s*(?:attendance|attended)|(-?\d+)\s+attendance\b",
        cleaned,
        flags=re.IGNORECASE,
    )
    if att_m:
        val = att_m.group(1) or att_m.group(2) or att_m.group(3)
        changes["Attendance"] = int(val)

    hrs_m = re.search(
        r"(?:study\s*hours?|hours?\s*studied|hours?)\s*(?:to|at|=|of|is)?\s*(-?\d+)|(-?\d+)\s*(?:study\s*hours?|hrs?)",
        cleaned,
        flags=re.IGNORECASE,
    )
    if hrs_m:
        changes["Hours_Studied"] = int(hrs_m.group(1) or hrs_m.group(2))

    tut_m = re.search(
        r"tutoring(?:\s*sessions?)?\s*(?:to|at|=|of|is)?\s*(-?\d+)|(-?\d+)\s*tutoring",
        cleaned,
        flags=re.IGNORECASE,
    )
    if tut_m:
        changes["Tutoring_Sessions"] = int(tut_m.group(1) or tut_m.group(2))

    return changes


def route_question(text: str) -> dict:
    """Rule-based router converting a natural-language question into a tool call dict."""
    q = text.strip()
    ql = q.lower()

    is_fairness_q = any(k in ql for k in ["fairness", "bias", "subgroup", "gap", "parity", "disparit"])
    if is_fairness_q:
        return {"tool": "fairness_summary", "args": {}}

    # Reject attempts to target or decide using protected / non-actionable attributes
    if any(re.search(rf"\b{re.escape(term)}\b", ql) for term in SENSITIVE_TERMS):
        return {"tool": "help", "args": {"out_of_scope": True, "sensitive": True}}

    sid = _extract_student_id(q)
    changes = _extract_whatif_changes(q)

    # What-if queries
    if sid is not None and (changes or any(k in ql for k in ["what if", "what-if", "simulate"])):
        return {"tool": "what_if", "args": {"student_id": sid, "changes": changes}}

    # Outreach drafting queries
    if sid is not None and any(k in ql for k in ["draft", "message", "outreach", "email", "write"]):
        if re.search(r"\bmentor\b", ql):
            audience = "mentor"
        elif re.search(r"\bparent\b", ql):
            audience = "parent"
        elif re.search(
            r"\bstudent\s+(?:message|outreach|email)\b|\bto\s+(?:the\s+)?student\b|\bfor\s+the\s+student\b",
            ql,
        ):
            audience = "student"
        else:
            audience = "mentor"
        return {"tool": "draft_message", "args": {"student_id": sid, "audience": audience}}

    # Student plan queries
    if sid is not None and any(k in ql for k in ["plan", "recommend", "intervention", "action", "suggest"]):
        return {"tool": "plan_for_student", "args": {"student_id": sid}}

    # Student explanation / profile queries
    if sid is not None and any(
        k in ql for k in ["why", "explain", "factor", "driver", "risk", "detail", "about", "attendance", "study hours", "tutoring", "profile"]
    ):
        return {"tool": "explain_student", "args": {"student_id": sid}}

    if sid is not None and re.search(r"(?:student|id)\s*#?\s*-?\d+|#-?\d+", ql):
        return {"tool": "explain_student", "args": {"student_id": sid}}

    # Model metrics
    if any(k in ql for k in ["metric", "accuracy", "recall", "precision", "roc", "auc", "f1", "baseline", "model"]):
        return {"tool": "model_metrics", "args": {}}

    # Case listing queries
    if any(k in ql for k in ["show", "list", "top", "find", "cases", "students"]):
        band = "High" if "high" in ql else ("Medium" if "medium" in ql else None)
        if any(k in ql for k in ["likely", "quick win", "improve"]):
            outcome = "Quick win"
            sort = "likely"
        elif "intensive" in ql:
            outcome = "Needs intensive support"
            sort = "intensive"
        else:
            outcome = None
            sort = "risk" if "highest" in ql else "likely"

        count_m = re.search(r"\b(\d+)\b", ql)
        n = int(count_m.group(1)) if count_m else 5
        return {
            "tool": "list_cases",
            "args": {"band": band, "outcome": outcome, "n": min(max(n, 1), 25), "sort": sort},
        }

    # Cohort summary
    if any(k in ql for k in ["cohort", "summary", "summarise", "summarize", "overview", "how many"]):
        return {"tool": "cohort_summary", "args": {}}

    if any(k in ql for k in ["help", "what can you do", "example"]):
        return {"tool": "help", "args": {"out_of_scope": False}}

    return {"tool": "help", "args": {"out_of_scope": True}}


def _scrub_question_for_llm(text: str) -> str:
    """Remove any student IDs and standalone numbers before sending a question to an LLM."""
    scrubbed = re.sub(r"(?:student|id)\s*#?\s*\d+", "student <ID>", text, flags=re.IGNORECASE)
    scrubbed = re.sub(r"#\d+\b", "<ID>", scrubbed)
    return re.sub(r"\b\d+\b", "<NUM>", scrubbed)


def _validate_llm_route(parsed: dict, original_text: str) -> dict | None:
    """Validate LLM-returned JSON against allowed tools and safe argument types."""
    if not isinstance(parsed, dict):
        return None
    tool = parsed.get("tool")
    args = parsed.get("args", {})
    if tool not in ALLOWED_TOOLS or not isinstance(args, dict):
        return None

    local_sid = _extract_student_id(original_text)
    local_changes = _extract_whatif_changes(original_text)

    if tool in {"cohort_summary", "model_metrics", "fairness_summary"}:
        return {"tool": tool, "args": {}}

    if tool == "help":
        return {
            "tool": "help",
            "args": {
                "out_of_scope": bool(args.get("out_of_scope", False)),
                "sensitive": bool(args.get("sensitive", False)),
            },
        }

    if tool == "list_cases":
        band = args.get("band") if args.get("band") in {None, "High", "Medium"} else None
        outcome = args.get("outcome") if args.get("outcome") in {None, "Quick win", "Needs intensive support"} else None
        sort = args.get("sort") if args.get("sort") in {"likely", "risk", "intensive"} else "likely"
        try:
            n = max(1, min(25, int(args.get("n", 5))))
        except Exception:
            n = 5
        return {"tool": "list_cases", "args": {"band": band, "outcome": outcome, "n": n, "sort": sort}}

    if tool in {"explain_student", "plan_for_student"}:
        if local_sid is None:
            return None
        return {"tool": tool, "args": {"student_id": local_sid}}

    if tool == "draft_message":
        if local_sid is None:
            return None
        aud = args.get("audience") if args.get("audience") in {"mentor", "student", "parent"} else "mentor"
        return {"tool": "draft_message", "args": {"student_id": local_sid, "audience": aud}}

    if tool == "what_if":
        if local_sid is None or not local_changes:
            return None
        return {"tool": "what_if", "args": {"student_id": local_sid, "changes": local_changes}}

    return None


def route_with_llm(text: str) -> tuple[dict, str]:
    """Optionally route a scrubbed question via LLM JSON; fall back to route_question on any issue."""
    provider, api_key = _get_llm_api_key()
    if not api_key:
        return route_question(text), "rule-based"

    # Reject sensitive-attribute decision questions locally before touching any LLM
    ql = text.lower()
    if not any(k in ql for k in ["fairness", "bias", "subgroup", "gap"]):
        if any(re.search(rf"\b{re.escape(term)}\b", ql) for term in SENSITIVE_TERMS):
            return {"tool": "help", "args": {"out_of_scope": True, "sensitive": True}}, "rule-based"

    scrubbed = _scrub_question_for_llm(text)
    prompt = (
        "Choose exactly one tool for this student-support dashboard question and return ONLY JSON "
        'of the form {"tool": "...", "args": {...}}.\n'
        "Allowed tools:\n"
        "- cohort_summary() -> {}\n"
        '- list_cases(band=High|Medium|null, outcome="Quick win"|"Needs intensive support"|null, n=1..25, sort="likely"|"risk"|"intensive")\n'
        "- explain_student(student_id) -> {}\n"
        "- plan_for_student(student_id) -> {}\n"
        '- draft_message(student_id, audience="mentor"|"student"|"parent")\n'
        "- what_if(student_id, changes) -> {}\n"
        "- model_metrics() -> {}\n"
        "- fairness_summary() -> {}\n"
        "- help(out_of_scope=true|false)\n\n"
        f"Question: {scrubbed}"
    )

    try:
        if provider == "openai":
            payload = json.dumps(
                {
                    "model": "gpt-4o-mini",
                    "messages": [{"role": "user", "content": prompt}],
                    "response_format": {"type": "json_object"},
                    "temperature": 0.0,
                }
            ).encode("utf-8")
            req = urllib.request.Request(
                "https://api.openai.com/v1/chat/completions",
                data=payload,
                headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
            )
            with urllib.request.urlopen(req, timeout=10) as resp:
                raw = json.loads(resp.read().decode("utf-8"))["choices"][0]["message"]["content"]
        elif provider == "gemini":
            url = (
                "https://generativelanguage.googleapis.com/v1beta/models/"
                f"gemini-2.0-flash:generateContent?key={api_key}"
            )
            payload = json.dumps({"contents": [{"parts": [{"text": prompt}]}]}).encode("utf-8")
            req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=10) as resp:
                raw = json.loads(resp.read().decode("utf-8"))["candidates"][0]["content"]["parts"][0]["text"]
            raw = raw.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
        else:
            return route_question(text), "rule-based"

        parsed = json.loads(raw)
        validated = _validate_llm_route(parsed, text)
        if validated is not None:
            return validated, "LLM-assisted"
    except Exception:
        pass

    return route_question(text), "rule-based"


# ----------------------------------------------------------------------
# EXECUTION & TEMPLATE ANSWER COMPOSITION
# ----------------------------------------------------------------------
def execute_tool(ctx: dict, call: dict) -> dict:
    """Execute a validated tool call against local data/model context."""
    tool = call.get("tool", "help")
    args = call.get("args", {})

    if tool == "cohort_summary":
        return cohort_summary(ctx)
    if tool == "list_cases":
        return list_cases(
            ctx,
            band=args.get("band"),
            outcome=args.get("outcome"),
            n=args.get("n", 5),
            sort=args.get("sort", "likely"),
        )
    if tool == "explain_student":
        return explain_student(ctx, student_id=args.get("student_id"))
    if tool == "plan_for_student":
        return plan_for_student(ctx, student_id=args.get("student_id"))
    if tool == "draft_message":
        return draft_message(ctx, student_id=args.get("student_id"), audience=args.get("audience", "mentor"))
    if tool == "what_if":
        return what_if(ctx, student_id=args.get("student_id"), changes=args.get("changes", {}))
    if tool == "model_metrics":
        return model_metrics(ctx)
    if tool == "fairness_summary":
        return fairness_summary(ctx)
    return help_tool(
        out_of_scope=bool(args.get("out_of_scope", False)),
        sensitive=bool(args.get("sensitive", False)),
    )


def answer(tool_result: dict) -> str:
    """Compose a short, plain-English answer strictly from code templates (no LLM)."""
    if "error" in tool_result:
        return str(tool_result["error"])

    tool = tool_result["tool"]
    data = tool_result["data"]

    if tool == "cohort_summary":
        return (
            f"Across {data['total']:,} students, {data['high_count']:,} ({data['high_pct']}%) are High risk, "
            f"{data['medium_count']:,} ({data['medium_pct']}%) are Medium risk, and "
            f"{data['low_count']:,} ({data['low_pct']}%) are Low risk (average risk: {data['avg_risk_pct']}%). "
            f"In the queued cases, {data['likely_to_improve']:,} are Likely to improve with standard action plans "
            f"and {data['needs_intensive_support']:,} Need intensive support."
        )

    if tool == "list_cases":
        if len(data) == 0:
            return "No students matched those filters."
        lines = [f"Showing {len(data)} matching students:"]
        for _, r in data.iterrows():
            out_lbl = OUTCOME_LABELS.get(str(r["plan_outcome"]), str(r["plan_outcome"]))
            lines.append(
                f"- Student #{int(r['student_id'])} ({r['risk_band']}, Risk: {r['risk_display']}): "
                f"{r['plan_actions']} ({r['risk_before_pct']} -> {r['risk_after_pct']}, {out_lbl})"
            )
        return "\n".join(lines)

    if tool == "explain_student":
        return (
            f"Student #{data['student_id']} is in the {data['risk_band']} risk band (Risk: {data['risk_pct']}). "
            f"Profile: Attendance={data['attendance']}%, Study hours={data['hours_studied']}/week, "
            f"Tutoring sessions={data['tutoring_sessions']}. "
            f"Main factors: {data['drivers_plain']}. "
            f"Recommended actions: {data['recommended_actions']}."
        )

    if tool == "plan_for_student":
        if not data["approvable"]:
            return (
                f"Student #{data['student_id']} is in the {data['risk_band']} risk band "
                f"(Risk: {data['risk_before_pct']}). No intervention needed; routine monitoring applies. "
                "Model-estimated impact, not a guaranteed outcome."
            )
        pretty_changes = str(data["plan_changes"]).replace("Hours_Studied", "Study hours")
        return (
            f"Suggested plan for Student #{data['student_id']}: {data['plan_actions']} "
            f"({pretty_changes}). "
            f"Estimated Risk: {data['risk_before_pct']} -> {data['risk_after_pct']} ({data['outcome_label']}). "
            "Model-estimated impact, not a guaranteed outcome."
        )

    if tool == "draft_message":
        return (
            f"Drafted {data['audience']} outreach for Student #{data['student_id']}:\n\n"
            f"{data['message']}"
        )

    if tool == "what_if":
        return (
            f"What-If simulation for Student #{data['student_id']} ({data['applied_text']}): "
            f"estimated Risk changes from {data['before_pct']} ({data['before_band']}) "
            f"to {data['after_pct']} ({data['after_band']}). "
            "Model-estimated impact, not a guaranteed outcome."
        )

    if tool == "model_metrics":
        t = data["test"]
        b = data["baseline"]
        return (
            f"{data['best_model']} ({data['feature_set']}, threshold {data['threshold']}) on the held-out test set: "
            f"Recall={t['recall']:.3f}, Precision={t['precision']:.3f}, F1={t['f1']:.3f}, "
            f"ROC-AUC={t['roc_auc']:.3f}, PR-AUC={t['pr_auc']:.3f}. "
            f"Trivial baseline (Attendance < 75): Recall={b['recall']:.3f}, Precision={b['precision']:.3f}, F1={b['f1']:.3f}."
        )

    if tool == "fairness_summary":
        gaps = tool_result["meta"]["gaps"]
        parts = [
            f"{_pretty_feature(attr)} (recall gap {g['recall_gap']:.4f}, precision gap {g['precision_gap']:.4f})"
            for attr, g in gaps.items()
        ]
        return (
            "Out-of-fold subgroup fairness across all 6,607 students: "
            + "; ".join(parts)
            + ". Gender, family income, school type, distance from home and parental education never drive recommendations; learning disability only triggers special-education support."
        )

    examples = "\n".join(f"- {q}" for q in data["examples"])
    if data.get("sensitive"):
        return (
            "I only recommend actions based on actionable factors. Gender, family income, school type, "
            "distance from home and parental education never drive recommendations.\n\n"
            f"Try asking:\n{examples}"
        )
    if data.get("out_of_scope"):
        return (
            "That's outside what I can help with. I can summarise the cohort, explain a student's risk, "
            "show a plan, or draft a message.\n\n"
            f"Try asking:\n{examples}"
        )
    return (
        "I can summarise the cohort, list priority cases, explain a student's main factors, "
        "simulate intervention plans or what-if changes, draft outreach messages, and report model or fairness metrics.\n"
        f"Try asking:\n{examples}"
    )


def ask_agent(text: str, ctx: dict, use_llm: bool = True) -> dict:
    """Route a question, run the selected local tool, and compose a template answer."""
    if use_llm:
        call, router_used = route_with_llm(text)
    else:
        call, router_used = route_question(text), "rule-based"
    result = execute_tool(ctx, call)
    return {
        "call": call,
        "router_used": router_used,
        "result": result,
        "answer_text": answer(result),
    }


if __name__ == "__main__":
    ctx = load_agent_context()
    test_questions = [
        "Summarise the cohort",
        "Show 5 high-risk students likely to improve",
        "Show 3 students who need intensive support",
        "Why is student 5515 at risk?",
        "What is the plan for student 5515?",
        "What if student 5515 raises attendance to 85 and study hours to 20?",
        "Draft a mentor message for student 1101",
        "What are the model metrics and recall?",
        "Check fairness across subgroups",
        "Recommend interventions based on gender and family income",
        "What is the weather in Tokyo today?",
    ]
    for idx, q in enumerate(test_questions, start=1):
        out = ask_agent(q, ctx, use_llm=False)
        print(f"\n--- Q{idx}: {q} ---")
        print(f"Tool: {out['call']['tool']} | Args: {out['call']['args']}")
        print(out["answer_text"])
