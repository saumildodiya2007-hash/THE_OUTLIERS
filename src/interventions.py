"""
SHAP explainability, grouped driver attribution, rule-based academic interventions,
OOF fairness checks, and demographic ablation for the Early Academic Risk project.

Run from the project root:
    python src/interventions.py
"""

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.metrics import precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate, train_test_split
from sklearn.pipeline import Pipeline

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features import MODEL_FEATURES, RAW_FEATURES, clean_data, load_raw_data
from src.train import RANDOM_STATE, build_pipeline, predict_from_raw


DATA_PROCESSED = PROJECT_ROOT / "data" / "processed_students.csv"
MODELS_DIR = PROJECT_ROOT / "models"
MEDIUM_CUTOFF = 0.05  # Gives Medium band ~9.1% (closest to 10-20% target)
COHORT_MEDIAN_HOURS = 20.0

# Map each engineered feature equally back to the raw input columns it was built from.
COMPOSITE_ATTRIBUTION = {
    "low_attendance": ["Attendance"],
    "study_efficiency": ["Previous_Scores", "Hours_Studied"],
    "effort_index": ["Hours_Studied", "Attendance"],
    "attendance_x_hours": ["Attendance", "Hours_Studied"],
    "home_support_index": ["Parental_Involvement", "Parental_Education_Level"],
    "resource_index": ["Access_to_Resources", "Internet_Access", "Teacher_Quality"],
    "has_tutoring": ["Tutoring_Sessions"],
    "prev_score_band": ["Previous_Scores"],
    "risk_flag_count": [
        "Attendance",
        "Hours_Studied",
        "Sleep_Hours",
        "Motivation_Level",
        "Access_to_Resources",
        "Internet_Access",
        "Parental_Involvement",
    ],
}

# Only actionable drivers are mapped to interventions.
# Protected / non-actionable attributes (Gender, Family_Income, School_Type,
# Distance_from_Home, Parental_Education_Level) are intentionally excluded.
ACTION_RULES = {
    "Attendance": (
        lambda r: float(r["Attendance"]) < 80,
        "Attendance counselling / mentor",
    ),
    "Hours_Studied": (
        lambda r: float(r["Hours_Studied"]) < COHORT_MEDIAN_HOURS,
        "Study-skills coaching",
    ),
    "Tutoring_Sessions": (
        lambda r: float(r["Tutoring_Sessions"]) == 0,
        "Assign tutoring",
    ),
    "Access_to_Resources": (
        lambda r: str(r["Access_to_Resources"]) == "Low",
        "Library, device or data support",
    ),
    "Internet_Access": (
        lambda r: str(r["Internet_Access"]) == "No",
        "Library, device or data support",
    ),
    "Motivation_Level": (
        lambda r: str(r["Motivation_Level"]) == "Low",
        "Counselling / peer mentoring",
    ),
    "Parental_Involvement": (
        lambda r: str(r["Parental_Involvement"]) == "Low",
        "Parent-teacher meeting",
    ),
    "Learning_Disabilities": (
        lambda r: str(r["Learning_Disabilities"]) == "Yes",
        "Special-education support",
    ),
    "Sleep_Hours": (
        lambda r: float(r["Sleep_Hours"]) < 6,
        "Wellbeing / sleep hygiene guidance",
    ),
}

ACTIONABLE_DRIVERS = set(ACTION_RULES.keys())


def build_explainer(model: Pipeline, X_train: pd.DataFrame) -> shap.LinearExplainer:
    """Create a SHAP LinearExplainer on preprocessed training features."""
    preprocessor = Pipeline(model.steps[:-1])
    X_train_proc = preprocessor.transform(X_train[MODEL_FEATURES])
    lr_model = model.named_steps["model"]
    return shap.LinearExplainer(lr_model, X_train_proc)


def compute_grouped_shap(
    model: Pipeline,
    explainer: shap.LinearExplainer,
    X: pd.DataFrame,
) -> pd.DataFrame:
    """Compute per-student SHAP values and aggregate composite features back to raw drivers."""
    preprocessor = Pipeline(model.steps[:-1])
    X_proc = preprocessor.transform(X[MODEL_FEATURES])
    raw_shap = np.asarray(explainer.shap_values(X_proc))

    shap_df = pd.DataFrame(raw_shap, columns=MODEL_FEATURES, index=X.index)
    grouped = pd.DataFrame(0.0, index=X.index, columns=RAW_FEATURES)

    for col in MODEL_FEATURES:
        if col in RAW_FEATURES:
            grouped[col] += shap_df[col]
        elif col in COMPOSITE_ATTRIBUTION:
            sources = COMPOSITE_ATTRIBUTION[col]
            share = 1.0 / len(sources)
            for src in sources:
                grouped[src] += shap_df[col] * share

    return grouped


def format_driver_label(col: str, val: float) -> str:
    """Format a driver with its grouped SHAP value and note non-actionable context drivers."""
    if col in ACTIONABLE_DRIVERS:
        return f"{col} ({val:+.2f})"
    return f"{col} ({val:+.2f}, context, not actionable)"


def recommend_for_student(
    raw_row: pd.Series,
    grouped_shap_row: pd.Series,
    risk_band: str,
) -> tuple[list[str], list[str]]:
    """Return (top_3_drivers, up_to_3_actions) for a single student.

    Low-risk students receive no intervention actions.
    """
    sorted_drivers = grouped_shap_row.sort_values(ascending=False)
    positive_drivers = sorted_drivers[sorted_drivers > 0]
    top_source = positive_drivers if len(positive_drivers) >= 3 else sorted_drivers
    top_3 = [format_driver_label(col, float(val)) for col, val in top_source.head(3).items()]

    if risk_band == "Low":
        return top_3, ["No intervention needed, routine monitoring"]

    actions = []
    for driver, shap_val in sorted_drivers.items():
        if shap_val <= 0:
            break
        if driver not in ACTION_RULES:
            continue
        cond_fn, action_text = ACTION_RULES[driver]
        if cond_fn(raw_row) and action_text not in actions:
            actions.append(action_text)
        if len(actions) == 3:
            break

    if not actions:
        actions = ["No specific risky input flagged; advisor check-in"]

    return top_3, actions


def compute_oof_fairness(
    raw_df: pd.DataFrame,
    proc_df: pd.DataFrame,
    threshold: float,
) -> pd.DataFrame:
    """Compute OOF fairness metrics across all 6,607 rows for key subgroups."""
    X = proc_df[MODEL_FEATURES]
    y = proc_df["at_risk"]
    n_neg = int((y == 0).sum())
    n_pos = int((y == 1).sum())

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    pipe = build_pipeline("LogisticRegression", "B_engineered", n_neg / n_pos)
    oof_probs = cross_val_predict(pipe, X, y, cv=cv, method="predict_proba", n_jobs=-1)[:, 1]
    oof_preds = (oof_probs >= threshold).astype(int)

    rows = []
    print("\n=== OOF FAIRNESS CHECK (ALL 6,607 ROWS) ===")
    for group_col in ["Gender", "School_Type", "Learning_Disabilities"]:
        print(f"\n--- By {group_col} ---")
        print(f"{'Subgroup':<12} {'Count':<8} {'Recall':<9} {'Precision':<10} {'FlagRate':<10} {'Missed (FN)'}")
        recalls, precs, flags = [], [], []
        for val, idx in raw_df.groupby(group_col).groups.items():
            mask = raw_df.index.isin(idx)
            yt = y[mask].values
            yp = oof_preds[mask]
            rec = float(recall_score(yt, yp, zero_division=0))
            prec = float(precision_score(yt, yp, zero_division=0))
            flg = float(yp.mean())
            missed = int(((yt == 1) & (yp == 0)).sum())
            recalls.append(rec)
            precs.append(prec)
            flags.append(flg)
            print(f"{str(val):<12} {int(mask.sum()):<8} {rec:<9.4f} {prec:<10.4f} {flg:<10.4f} {missed}")
            rows.append(
                {
                    "attribute": group_col,
                    "subgroup": str(val),
                    "count": int(mask.sum()),
                    "recall": rec,
                    "precision": prec,
                    "flag_rate": flg,
                    "missed_fn": missed,
                }
            )
        print(
            f"Gap (max-min): Recall={max(recalls)-min(recalls):.4f}, "
            f"Precision={max(precs)-min(precs):.4f}, FlagRate={max(flags)-min(flags):.4f}"
        )

    return pd.DataFrame(rows)


def run_demographic_ablation(proc_df: pd.DataFrame) -> None:
    """Compare 5-fold CV of full model vs model without SES/background columns."""
    drop_cols = {"Family_Income", "Distance_from_Home", "Parental_Education_Level", "home_support_index"}
    ablation_cols = [c for c in MODEL_FEATURES if c not in drop_cols]

    X_train, _, y_train, _ = train_test_split(
        proc_df[MODEL_FEATURES],
        proc_df["at_risk"],
        test_size=0.20,
        stratify=proc_df["at_risk"],
        random_state=RANDOM_STATE,
    )
    n_neg = int((y_train == 0).sum())
    n_pos = int((y_train == 1).sum())
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scoring = {"recall": "recall", "precision": "precision", "roc_auc": "roc_auc"}

    full_pipe = build_pipeline("LogisticRegression", "B_engineered", n_neg / n_pos)
    abl_pipe = build_pipeline("LogisticRegression", "B_engineered", n_neg / n_pos)

    full_res = cross_validate(full_pipe, X_train[MODEL_FEATURES], y_train, cv=cv, scoring=scoring, n_jobs=-1)
    abl_res = cross_validate(abl_pipe, X_train[ablation_cols], y_train, cv=cv, scoring=scoring, n_jobs=-1)

    print("\n=== ABLATION: WITHOUT Family_Income, Distance_from_Home, Parental_Education_Level ===")
    print(
        f"Full model (28 feats):     Recall={full_res['test_recall'].mean():.4f}, "
        f"Precision={full_res['test_precision'].mean():.4f}, ROC-AUC={full_res['test_roc_auc'].mean():.4f}"
    )
    print(
        f"Ablation (24 feats):       Recall={abl_res['test_recall'].mean():.4f}, "
        f"Precision={abl_res['test_precision'].mean():.4f}, ROC-AUC={abl_res['test_roc_auc'].mean():.4f}"
    )


def run_step5() -> None:
    """Recompute grouped SHAP, updated recommendations, OOF fairness, and ablation."""
    model = joblib.load(MODELS_DIR / "best_model.joblib")
    with open(MODELS_DIR / "metrics.json", encoding="utf-8") as f:
        metrics = json.load(f)
    threshold = float(metrics["chosen_threshold"])

    raw_df = clean_data(load_raw_data())
    proc_df = pd.read_csv(DATA_PROCESSED)

    X_train, _, _, _ = train_test_split(
        proc_df[MODEL_FEATURES],
        proc_df["at_risk"],
        test_size=0.20,
        stratify=proc_df["at_risk"],
        random_state=RANDOM_STATE,
    )

    explainer = build_explainer(model, X_train)
    grouped_shap_all = compute_grouped_shap(model, explainer, proc_df)

    all_preds = predict_from_raw(raw_df, model=model, threshold=threshold)
    top3_list, action_list = [], []
    for idx in raw_df.index:
        band = str(all_preds.loc[idx, "risk_band"])
        top3, acts = recommend_for_student(raw_df.loc[idx], grouped_shap_all.loc[idx], band)
        top3_list.append(" | ".join(top3))
        action_list.append(" | ".join(acts))

    recs_df = pd.DataFrame(
        {
            "student_id": raw_df.index,
            "Exam_Score": raw_df["Exam_Score"],
            "actual_at_risk": proc_df["at_risk"],
            "risk_score": all_preds["risk_score"].round(4),
            "predicted_at_risk": all_preds["predicted_at_risk"],
            "risk_band": all_preds["risk_band"],
            "top_3_drivers": top3_list,
            "recommended_actions": action_list,
        }
    )

    print("=== FULL DATASET RISK BAND COUNTS (Medium >= 0.05, High >= 0.71) ===")
    print(recs_df["risk_band"].value_counts())

    print("\n=== EXAMPLE STUDENTS (UPDATED RULES) ===")
    high_ex = recs_df[recs_df["risk_band"] == "High"].head(2)
    med_ex = recs_df[recs_df["risk_band"] == "Medium"].head(2)
    low_ex = recs_df[recs_df["risk_band"] == "Low"].head(1)
    for _, row in pd.concat([high_ex, med_ex, low_ex]).iterrows():
        print(
            f"\nStudent #{int(row['student_id'])} | Score={int(row['Exam_Score'])} | "
            f"RiskProb={row['risk_score']:.4f} | Band={row['risk_band']}"
        )
        print(f"  Top-3 Drivers: {row['top_3_drivers']}")
        print(f"  Actions:       {row['recommended_actions']}")

    fairness_df = compute_oof_fairness(raw_df, proc_df, threshold)
    run_demographic_ablation(proc_df)

    grouped_shap_all.to_csv(MODELS_DIR / "grouped_shap_values.csv", index=False)
    recs_df.to_csv(MODELS_DIR / "student_recommendations.csv", index=False)
    fairness_df.to_csv(MODELS_DIR / "fairness_oof.csv", index=False)
    print("\nSaved models/grouped_shap_values.csv, models/student_recommendations.csv, models/fairness_oof.csv")


if __name__ == "__main__":
    run_step5()
