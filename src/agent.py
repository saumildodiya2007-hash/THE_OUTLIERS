"""
Intervention simulation, prioritised case queue, outreach drafting, and optional
LLM wording helper for the Early Academic Risk Agent layer.

Does NOT alter the trained model, SHAP values, or risk thresholds.
"""

import json
import os
import re
import sys
import urllib.request
from pathlib import Path

import joblib
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features import (
    MODEL_FEATURES,
    build_engineered_features,
    clean_data,
    encode_features,
    load_raw_data,
)
from src.interventions import COHORT_MEDIAN_HOURS
from src.train import MODELS_DIR, predict_from_raw


ORDINAL_UP = {"Low": "Medium", "Medium": "High", "High": "High"}

# Actionable simulation levers: (label, risky_check, apply_change, change_description)
SIMULATION_LEVERS = [
    (
        "Attendance counselling / mentor",
        lambda r: float(r["Attendance"]) < 80,
        lambda r: min(100, int(r["Attendance"]) + 10),
        "Attendance",
        lambda old, new: f"Attendance {int(old)}% -> {int(new)}%",
    ),
    (
        "Study-skills coaching",
        lambda r: float(r["Hours_Studied"]) < COHORT_MEDIAN_HOURS,
        lambda r: min(44, int(r["Hours_Studied"]) + 5),
        "Hours_Studied",
        lambda old, new: f"Hours_Studied {int(old)} -> {int(new)} hrs/wk",
    ),
    (
        "Assign tutoring",
        lambda r: float(r["Tutoring_Sessions"]) == 0,
        lambda r: min(8, int(r["Tutoring_Sessions"]) + 2),
        "Tutoring_Sessions",
        lambda old, new: f"Tutoring_Sessions {int(old)} -> {int(new)}/wk",
    ),
    (
        "Counselling / peer mentoring",
        lambda r: str(r["Motivation_Level"]) == "Low",
        lambda r: ORDINAL_UP.get(str(r["Motivation_Level"]), str(r["Motivation_Level"])),
        "Motivation_Level",
        lambda old, new: f"Motivation_Level {old} -> {new}",
    ),
    (
        "Library, device or data support",
        lambda r: str(r["Access_to_Resources"]) == "Low",
        lambda r: ORDINAL_UP.get(str(r["Access_to_Resources"]), str(r["Access_to_Resources"])),
        "Access_to_Resources",
        lambda old, new: f"Access_to_Resources {old} -> {new}",
    ),
    (
        "Parent-teacher meeting",
        lambda r: str(r["Parental_Involvement"]) == "Low",
        lambda r: ORDINAL_UP.get(str(r["Parental_Involvement"]), str(r["Parental_Involvement"])),
        "Parental_Involvement",
        lambda old, new: f"Parental_Involvement {old} -> {new}",
    ),
]


def _load_model_and_threshold(model=None, threshold: float | None = None):
    """Load the saved classifier and decision threshold if not provided."""
    if model is None:
        model = joblib.load(MODELS_DIR / "best_model.joblib")
    if threshold is None:
        with open(MODELS_DIR / "metrics.json", encoding="utf-8") as f:
            threshold = float(json.load(f)["chosen_threshold"])
    return model, threshold


def _apply_lever_to_row(row: pd.Series, col: str, new_val) -> pd.Series:
    """Return a modified copy of a student's raw row for one actionable lever."""
    updated = row.copy()
    updated[col] = new_val
    return updated


def simulate_interventions(
    raw_row: pd.Series,
    model=None,
    threshold: float | None = None,
) -> list[dict]:
    """Simulate realistic improvements on risky actionable levers only.

    Never modifies Gender, Family_Income, School_Type, Distance_from_Home,
    or Parental_Education_Level.
    """
    model, threshold = _load_model_and_threshold(model, threshold)
    base_df = pd.DataFrame([raw_row.copy()])
    base_df["_sim_uid"] = -1

    candidate_rows = [base_df.iloc[0]]
    lever_meta = []

    for idx, (action, is_risky, transform_fn, col, desc_fn) in enumerate(SIMULATION_LEVERS):
        if not is_risky(raw_row):
            continue
        old_val = raw_row[col]
        new_val = transform_fn(raw_row)
        if new_val == old_val:
            continue
        mod_row = _apply_lever_to_row(raw_row, col, new_val)
        mod_row["_sim_uid"] = idx
        candidate_rows.append(mod_row)
        lever_meta.append((action, col, new_val, desc_fn(old_val, new_val)))

    if not lever_meta:
        return []

    batch_df = pd.DataFrame(candidate_rows).reset_index(drop=True)
    preds = predict_from_raw(batch_df, model=model, threshold=threshold)
    risk_before = float(preds.iloc[0]["risk_score"])

    results = []
    for i, (action, col, new_val, change_desc) in enumerate(lever_meta, start=1):
        risk_after = float(preds.iloc[i]["risk_score"])
        results.append(
            {
                "action": action,
                "column": col,
                "new_value": new_val,
                "change": change_desc,
                "risk_before": round(risk_before, 4),
                "risk_after": round(risk_after, 4),
                "risk_drop": round(risk_before - risk_after, 4),
            }
        )

    results.sort(key=lambda d: d["risk_drop"], reverse=True)
    return results


def simulate_top2_plan(
    raw_row: pd.Series,
    sims: list[dict],
    model=None,
    threshold: float | None = None,
) -> dict:
    """Apply the top-2 simulated levers together and compute combined risk_after."""
    if not sims:
        model, threshold = _load_model_and_threshold(model, threshold)
        base_risk = float(predict_from_raw(pd.DataFrame([raw_row]), model=model, threshold=threshold).iloc[0]["risk_score"])
        return {
            "actions": ["Advisor check-in"],
            "changes": ["No risky actionable lever identified"],
            "risk_before": round(base_risk, 4),
            "risk_after": round(base_risk, 4),
            "risk_drop": 0.0,
        }

    top2 = sims[:2]
    if len(top2) == 1:
        return {
            "actions": [top2[0]["action"]],
            "changes": [top2[0]["change"]],
            "risk_before": top2[0]["risk_before"],
            "risk_after": top2[0]["risk_after"],
            "risk_drop": top2[0]["risk_drop"],
        }

    model, threshold = _load_model_and_threshold(model, threshold)
    combined = raw_row.copy()
    for item in top2:
        combined[item["column"]] = item["new_value"]

    after = float(
        predict_from_raw(pd.DataFrame([combined]), model=model, threshold=threshold).iloc[0]["risk_score"]
    )
    before = top2[0]["risk_before"]
    return {
        "actions": [item["action"] for item in top2],
        "changes": [item["change"] for item in top2],
        "risk_before": before,
        "risk_after": round(after, 4),
        "risk_drop": round(before - after, 4),
    }


INTENSIVE_OUTCOMES = {"Needs intensive support"}

ACTION_TO_STEP = {
    "Attendance counselling / mentor": "attending classes consistently each week",
    "Study-skills coaching": "keeping a steady weekly study schedule",
    "Assign tutoring": "joining scheduled tutoring sessions",
    "Counselling / peer mentoring": "setting small weekly goals with a peer mentor",
    "Library, device or data support": "using school library computers and study materials",
    "Parent-teacher meeting": "sharing weekly progress updates at home",
    "Advisor check-in": "checking in regularly with an advisor",
}


def format_risk_pct(prob: float) -> str:
    """Format probability as percentage capped at >99% and <1%."""
    if prob > 0.99 or round(prob * 100) >= 100:
        return ">99%"
    if prob < 0.01 or round(prob * 100) <= 0:
        return "<1%"
    return f"{round(prob * 100):.0f}%"


def classify_plan_outcome(risk_band: str, risk_after: float) -> str:
    """Categorize the simulated top-2 plan into Quick win vs Needs intensive support."""
    if risk_band == "High":
        return "Quick win" if risk_after < 0.71 else "Needs intensive support"
    return "Quick win" if risk_after < 0.05 else "Needs intensive support"


def build_case_queue(
    raw_df: pd.DataFrame,
    recs_df: pd.DataFrame | None = None,
    model=None,
    threshold: float | None = None,
) -> pd.DataFrame:
    """Build prioritised queue of High then Medium risk students ranked by log-odds."""
    model, threshold = _load_model_and_threshold(model, threshold)
    if recs_df is None:
        recs_df = pd.read_csv(MODELS_DIR / "student_recommendations.csv")

    band_order = {"High": 0, "Medium": 1}
    targets = recs_df[recs_df["risk_band"].isin(["High", "Medium"])].copy()
    targets["_band_rank"] = targets["risk_band"].map(band_order)

    # Rank within each band by model log-odds (decision_function) rather than saturated prob
    queue_raw = raw_df.iloc[targets["student_id"].astype(int).values].copy()
    queue_feat = build_engineered_features(encode_features(clean_data(queue_raw)))
    targets["_log_odds"] = model.decision_function(queue_feat[MODEL_FEATURES])
    targets = targets.sort_values(["_band_rank", "_log_odds"], ascending=[True, False]).reset_index(drop=True)

    # First pass: collect risky single-lever candidates across all queued students in one batch
    lever_rows = []
    lever_index = []  # (queue_pos, action, col, new_val, change_desc)
    for q_pos, row in targets.iterrows():
        sid = int(row["student_id"])
        raw_row = raw_df.iloc[sid]
        for action, is_risky, transform_fn, col, desc_fn in SIMULATION_LEVERS:
            if not is_risky(raw_row):
                continue
            old_val = raw_row[col]
            new_val = transform_fn(raw_row)
            if new_val == old_val:
                continue
            mod = _apply_lever_to_row(raw_row, col, new_val)
            mod["_sim_uid"] = len(lever_rows)
            lever_rows.append(mod)
            lever_index.append((q_pos, action, col, new_val, desc_fn(old_val, new_val)))

    per_student_sims: dict[int, list[dict]] = {q_pos: [] for q_pos in range(len(targets))}
    if lever_rows:
        lever_batch = pd.DataFrame(lever_rows).reset_index(drop=True)
        lever_preds = predict_from_raw(lever_batch, model=model, threshold=threshold)
        lever_feat = build_engineered_features(encode_features(clean_data(lever_batch)))
        lever_log_odds = model.decision_function(lever_feat[MODEL_FEATURES])
        for i, (q_pos, action, col, new_val, change_desc) in enumerate(lever_index):
            risk_before = float(targets.loc[q_pos, "risk_score"])
            risk_after = float(lever_preds.iloc[i]["risk_score"])
            per_student_sims[q_pos].append(
                {
                    "action": action,
                    "column": col,
                    "new_value": new_val,
                    "change": change_desc,
                    "risk_before": round(risk_before, 4),
                    "risk_after": round(risk_after, 4),
                    "risk_drop": round(risk_before - risk_after, 4),
                    "log_odds_after": float(lever_log_odds[i]),
                }
            )

    for sims in per_student_sims.values():
        sims.sort(key=lambda d: d["risk_drop"], reverse=True)

    # Second pass: batch-simulate the combined top-2 lever plan for every student
    combined_rows = []
    combined_meta = []
    for q_pos, row in targets.iterrows():
        sims = per_student_sims[q_pos]
        if len(sims) >= 2:
            sid = int(row["student_id"])
            mod = raw_df.iloc[sid].copy()
            for item in sims[:2]:
                mod[item["column"]] = item["new_value"]
            mod["_sim_uid"] = len(combined_rows)
            combined_rows.append(mod)
            combined_meta.append(q_pos)

    combined_after_map: dict[int, float] = {}
    combined_log_odds_map: dict[int, float] = {}
    if combined_rows:
        comb_batch = pd.DataFrame(combined_rows).reset_index(drop=True)
        comb_preds = predict_from_raw(comb_batch, model=model, threshold=threshold)
        comb_feat = build_engineered_features(encode_features(clean_data(comb_batch)))
        comb_log_odds = model.decision_function(comb_feat[MODEL_FEATURES])
        for i, q_pos in enumerate(combined_meta):
            combined_after_map[q_pos] = round(float(comb_preds.iloc[i]["risk_score"]), 4)
            combined_log_odds_map[q_pos] = float(comb_log_odds[i])

    queue_records = []
    for q_pos, row in targets.iterrows():
        sims = per_student_sims[q_pos]
        raw_before = float(row["risk_score"])
        lo_before = float(row["_log_odds"])
        if len(sims) >= 2:
            plan_actions = " + ".join(s["action"] for s in sims[:2])
            plan_changes = "; ".join(s["change"] for s in sims[:2])
            raw_after = float(combined_after_map[q_pos])
            lo_after = float(combined_log_odds_map[q_pos])
        elif len(sims) == 1:
            plan_actions = sims[0]["action"]
            plan_changes = sims[0]["change"]
            raw_after = float(sims[0]["risk_after"])
            lo_after = float(sims[0]["log_odds_after"])
        else:
            plan_actions = "Advisor check-in"
            plan_changes = "No risky actionable lever flagged"
            raw_after = raw_before
            lo_after = lo_before

        raw_drop = raw_before - raw_after
        lo_drop = lo_before - lo_after
        outcome = classify_plan_outcome(str(row["risk_band"]), raw_after)
        disp_before = round(raw_before, 2)
        disp_after = round(raw_after, 2)
        pct_before = format_risk_pct(raw_before)
        pct_after = format_risk_pct(raw_after)

        queue_records.append(
            {
                "priority_rank": q_pos + 1,
                "student_id": int(row["student_id"]),
                "risk_band": row["risk_band"],
                "risk_score": disp_before,
                "risk_display": pct_before,
                "log_odds": round(lo_before, 2),
                "log_odds_after": round(lo_after, 2),
                "log_odds_drop": round(lo_drop, 2),
                "top_3_drivers": row["top_3_drivers"],
                "best_plan": f"{plan_actions} ({pct_before} -> {pct_after})",
                "plan_outcome": outcome,
                "plan_actions": plan_actions,
                "plan_changes": plan_changes,
                "risk_before": disp_before,
                "risk_after": disp_after,
                "risk_before_pct": pct_before,
                "risk_after_pct": pct_after,
                "risk_drop": round(raw_drop, 4),
            }
        )

    return pd.DataFrame(queue_records)


def sort_case_queue(queue_df: pd.DataFrame, sort_mode: str = "Quick wins first") -> pd.DataFrame:
    """Sort or filter the case queue by Quick wins first, Highest risk, or Needs intensive support."""
    df = queue_df.copy()
    df["_band_rank"] = df["risk_band"].map({"High": 0, "Medium": 1})
    df["_outcome_rank"] = df["plan_outcome"].map({"Quick win": 0, "Needs intensive support": 1})

    if sort_mode == "Quick wins first":
        df = df.sort_values(
            ["_outcome_rank", "_band_rank", "risk_drop", "log_odds"],
            ascending=[True, True, False, False],
        )
    elif sort_mode == "Highest risk":
        df = df.sort_values(["_band_rank", "log_odds"], ascending=[True, False])
    elif sort_mode == "Needs intensive support":
        df = df[df["plan_outcome"] == "Needs intensive support"]
        df = df.sort_values(["_band_rank", "log_odds"], ascending=[True, False])
    else:
        raise ValueError(f"Unknown sort_mode: {sort_mode}")

    df = df.drop(columns=["_band_rank", "_outcome_rank"]).reset_index(drop=True)
    df["priority_rank"] = range(1, len(df) + 1)
    return df


def _extract_plan_actions(actions_text: str) -> list[str]:
    """Split a student's plan actions string into individual action names."""
    return [p.strip() for p in actions_text.replace("+", "|").split("|") if p.strip()]


def _format_list(items: list[str]) -> str:
    """Join 1-3 items into natural English prose."""
    if not items:
        return "regular academic check-ins"
    if len(items) == 1:
        return items[0]
    if len(items) == 2:
        return f"{items[0]} and {items[1]}"
    return ", ".join(items[:-1]) + f", and {items[-1]}"


def draft_outreach(
    student: pd.Series,
    audience: str,
    raw_row: pd.Series | None = None,
) -> str:
    """Draft a supportive 3-4 sentence message strictly from the student's own plan actions."""
    aud = audience.strip().lower()
    if aud not in {"mentor", "student", "parent"}:
        raise ValueError("audience must be one of {'mentor', 'student', 'parent'}")

    sid = int(student["student_id"])
    plan_list = _extract_plan_actions(str(student.get("plan_actions", "")))
    if not plan_list:
        plan_list = ["Advisor check-in"]

    action_phrase = _format_list([a.lower() for a in plan_list])
    steps = [ACTION_TO_STEP.get(a, "staying engaged with your weekly coursework") for a in plan_list]
    step_phrase = _format_list(steps)

    is_intensive = str(student.get("plan_outcome", "")) in INTENSIVE_OUTCOMES

    if aud == "mentor":
        if is_intensive:
            return (
                f"Hi Mentor, Student #{sid} needs closer coordinated support this month, so please schedule a "
                f"structured one-to-one meeting right away. "
                f"As first steps, please begin with {action_phrase}, and submit a referral to the student "
                f"counsellor so they have wrap-around guidance. "
                f"In your conversations, focus on {step_phrase}, and set up a weekly progress check for the next "
                f"month so the advising team can track steady follow-through."
            )
        return (
            f"Hi Mentor, could you please check in with Student #{sid} this week to offer some early academic support? "
            f"We recommend starting with {action_phrase} to help them stay on track this term. "
            f"During your conversation, encourage them by focusing on {step_phrase}. "
            f"Please let the advising team know after your first check-in so we can follow up together."
        )

    if aud == "student":
        return (
            f"Hi, we want to make sure you feel supported and set up for a strong finish this term. "
            f"We would love to connect you with {action_phrase} as practical support available to you right away. "
            f"A great next step you can take this week is {step_phrase}. "
            f"Reach out to your advisor anytime so we can build a weekly routine that works for you."
        )

    return (
        f"Hello, we are reaching out to partner with you in supporting Student #{sid}'s learning and confidence this term. "
        f"The school team is arranging {action_phrase} to give your student extra encouragement right now. "
        f"At home, you can help by encouraging {step_phrase} and checking in on how their week is going. "
        f"Please feel free to reply or schedule a quick chat with us whenever it is convenient."
    )


def _get_llm_api_key() -> tuple[str | None, str | None]:
    """Read OPENAI_API_KEY or GEMINI_API_KEY from st.secrets or environment variables."""
    for provider, env_name in [("openai", "OPENAI_API_KEY"), ("gemini", "GEMINI_API_KEY")]:
        val = os.environ.get(env_name)
        if val:
            return provider, val
        try:
            import streamlit as st

            if env_name in st.secrets:
                return provider, str(st.secrets[env_name])
        except Exception:
            pass
    return None, None


def has_llm_api_key() -> bool:
    """Return True if an OpenAI or Gemini API key is configured."""
    _, key = _get_llm_api_key()
    return bool(key)


def _scrub_ids_and_numbers(text: str) -> str:
    """Remove any student IDs and numeric tokens before sending draft text to an LLM."""
    cleaned = re.sub(r"\bStudent\s*#\s*\d+\b", "the student", text, flags=re.IGNORECASE)
    cleaned = re.sub(r"#\s*\d+\b", "", cleaned)
    cleaned = re.sub(r"\b\d+(?:\.\d+)?\b", "", cleaned)
    return re.sub(r"\s{2,}", " ", cleaned).strip()


def rewrite_with_llm(text: str) -> str:
    """Optionally polish scrubbed outreach wording via an LLM; returns original text on missing key or error."""
    provider, api_key = _get_llm_api_key()
    if not api_key:
        return text

    scrubbed = _scrub_ids_and_numbers(text)
    instruction = (
        "Reword the following 3-4 sentence outreach message to be clear, warm, and supportive. "
        "Do NOT add, remove, or change any recommended actions, and do NOT mention risk scores, "
        "probabilities, gender, family income, or any sensitive attributes:\n\n"
        f"{scrubbed}"
    )

    try:
        if provider == "openai":
            payload = json.dumps(
                {
                    "model": "gpt-4o-mini",
                    "messages": [{"role": "user", "content": instruction}],
                    "temperature": 0.4,
                }
            ).encode("utf-8")
            req = urllib.request.Request(
                "https://api.openai.com/v1/chat/completions",
                data=payload,
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {api_key}",
                },
            )
            with urllib.request.urlopen(req, timeout=15) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            rewritten = data["choices"][0]["message"]["content"].strip()
            return rewritten or text

        if provider == "gemini":
            url = (
                "https://generativelanguage.googleapis.com/v1beta/models/"
                f"gemini-2.0-flash:generateContent?key={api_key}"
            )
            payload = json.dumps(
                {"contents": [{"parts": [{"text": instruction}]}]}
            ).encode("utf-8")
            req = urllib.request.Request(
                url,
                data=payload,
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=15) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            rewritten = data["candidates"][0]["content"]["parts"][0]["text"].strip()
            return rewritten or text
    except Exception:
        return text

    return text


if __name__ == "__main__":
    import time

    raw_df = clean_data(load_raw_data())
    recs_df = pd.read_csv(MODELS_DIR / "student_recommendations.csv")
    t0 = time.perf_counter()
    queue = build_case_queue(raw_df, recs_df)
    elapsed = time.perf_counter() - t0

    print(f"Case queue size (High + Medium): {len(queue)} | build_case_queue time: {elapsed:.2f}s")
    print("\n=== PLAN_OUTCOME COUNTS ===")
    print(queue["plan_outcome"].value_counts())

    cols = ["priority_rank", "student_id", "risk_band", "risk_before_pct", "risk_after_pct", "best_plan", "plan_outcome"]
    default_q = sort_case_queue(queue, "Quick wins first")
    print("\n=== TOP 5 (Quick wins first - DEFAULT) ===")
    print(default_q[cols].head(5).to_string(index=False))
    print("All top-5 rows are Quick win:", bool((default_q.head(5)["plan_outcome"] == "Quick win").all()))
    print("All top-5 rows have risk_after < 0.50:", bool((default_q.head(5)["risk_after"] < 0.50).all()))
