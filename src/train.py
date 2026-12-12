"""
Model training, cross-validation, threshold tuning, calibration, and evaluation
for the Early Academic Risk project.

Run from the project root:
    python src/train.py
"""

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.ensemble import GradientBoostingRegressor, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

# Ensure project root is on sys.path when executed as `python src/train.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features import (
    ColumnUpperClipper,
    MODEL_FEATURES,
    RAW_FEATURES,
    THRESHOLD,
    build_engineered_features,
    clean_data,
    encode_features,
)


RANDOM_STATE = 42
DATA_PATH = PROJECT_ROOT / "data" / "processed_students.csv"
MODELS_DIR = PROJECT_ROOT / "models"


def build_pipeline(model_name: str, feature_set_name: str, scale_pos_weight: float) -> Pipeline:
    """Build an sklearn Pipeline with no-leakage clipping, median imputation, and scaling."""
    steps = []

    if feature_set_name == "B_engineered":
        steps.append(("clipper", ColumnUpperClipper(column="study_efficiency", quantile=0.99)))

    steps.append(("imputer", SimpleImputer(strategy="median")))

    if model_name == "LogisticRegression":
        steps.append(("scaler", StandardScaler()))
        clf = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE)
    elif model_name == "RandomForest":
        clf = RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            min_samples_leaf=5,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
    elif model_name == "XGBoost":
        clf = XGBClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=scale_pos_weight,
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
    elif model_name == "LightGBM":
        clf = LGBMClassifier(
            n_estimators=200,
            max_depth=5,
            learning_rate=0.05,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            verbose=-1,
            n_jobs=-1,
        )
    else:
        raise ValueError(f"Unknown model_name: {model_name}")

    steps.append(("model", clf))
    return Pipeline(steps)


def run_cv_comparison(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    feature_sets: dict[str, list[str]],
    cv: StratifiedKFold,
) -> pd.DataFrame:
    """Evaluate 4 models x 2 feature sets on the same 5-fold stratified CV splits."""
    n_neg = int((y_train == 0).sum())
    n_pos = int((y_train == 1).sum())
    scale_pos_weight = n_neg / n_pos

    scoring = {
        "recall": "recall",
        "precision": "precision",
        "f1": "f1",
        "roc_auc": "roc_auc",
        "pr_auc": "average_precision",
    }
    model_names = ["LogisticRegression", "RandomForest", "XGBoost", "LightGBM"]

    rows = []
    for fs_name, cols in feature_sets.items():
        X_sub = X_train[cols]
        for model_name in model_names:
            pipe = build_pipeline(model_name, fs_name, scale_pos_weight)
            res = cross_validate(pipe, X_sub, y_train, cv=cv, scoring=scoring, n_jobs=-1)
            rows.append(
                {
                    "feature_set": fs_name,
                    "model": model_name,
                    "recall_mean": float(res["test_recall"].mean()),
                    "recall_std": float(res["test_recall"].std()),
                    "precision_mean": float(res["test_precision"].mean()),
                    "precision_std": float(res["test_precision"].std()),
                    "f1_mean": float(res["test_f1"].mean()),
                    "f1_std": float(res["test_f1"].std()),
                    "roc_auc_mean": float(res["test_roc_auc"].mean()),
                    "roc_auc_std": float(res["test_roc_auc"].std()),
                    "pr_auc_mean": float(res["test_pr_auc"].mean()),
                    "pr_auc_std": float(res["test_pr_auc"].std()),
                }
            )
    return pd.DataFrame(rows)


def print_cv_table(cv_df: pd.DataFrame) -> None:
    """Print formatted CV mean +/- std metrics as plain text."""
    print("\n=== 5-FOLD STRATIFIED CV COMPARISON (TRAINING SPLIT ONLY) ===")
    header = (
        f"{'FeatureSet':<14} {'Model':<19} "
        f"{'Recall':<15} {'Precision':<15} {'F1':<15} {'ROC-AUC':<15} {'PR-AUC':<15}"
    )
    print(header)
    print("-" * len(header))
    for _, r in cv_df.iterrows():
        print(
            f"{r['feature_set']:<14} {r['model']:<19} "
            f"{r['recall_mean']:.3f}+/-{r['recall_std']:.3f}   "
            f"{r['precision_mean']:.3f}+/-{r['precision_std']:.3f}   "
            f"{r['f1_mean']:.3f}+/-{r['f1_std']:.3f}   "
            f"{r['roc_auc_mean']:.3f}+/-{r['roc_auc_std']:.3f}   "
            f"{r['pr_auc_mean']:.3f}+/-{r['pr_auc_std']:.3f}"
        )


def tune_threshold(y_true: pd.Series, y_prob: np.ndarray) -> dict:
    """Find best F1 threshold and best precision threshold with recall >= 0.85 on OOF CV."""
    best_f1 = {"threshold": 0.5, "f1": -1.0, "recall": 0.0, "precision": 0.0}
    best_rec85 = {"threshold": 0.5, "f1": 0.0, "recall": 0.0, "precision": -1.0}

    for thr in np.arange(0.10, 0.91, 0.01):
        preds = (y_prob >= thr).astype(int)
        rec = recall_score(y_true, preds, zero_division=0)
        prec = precision_score(y_true, preds, zero_division=0)
        f1 = f1_score(y_true, preds, zero_division=0)

        if f1 > best_f1["f1"]:
            best_f1 = {
                "threshold": round(float(thr), 2),
                "f1": float(f1),
                "recall": float(rec),
                "precision": float(prec),
            }
        if rec >= 0.85 and prec > best_rec85["precision"]:
            best_rec85 = {
                "threshold": round(float(thr), 2),
                "f1": float(f1),
                "recall": float(rec),
                "precision": float(prec),
            }

    return {"best_f1": best_f1, "best_recall_85": best_rec85}


def evaluate_predictions(y_true: pd.Series, y_prob: np.ndarray | None, y_pred: np.ndarray) -> dict:
    """Compute classification metrics and confusion matrix."""
    metrics = {
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }
    if y_prob is not None:
        metrics["roc_auc"] = float(roc_auc_score(y_true, y_prob))
        metrics["pr_auc"] = float(average_precision_score(y_true, y_prob))
    return metrics


def print_calibration_summary(name: str, y_true: pd.Series, y_prob: np.ndarray, n_bins: int = 5) -> float:
    """Print reliability curve bin averages and Brier score as plain text."""
    brier = float(brier_score_loss(y_true, y_prob))
    frac_pos, mean_pred = calibration_curve(y_true, y_prob, n_bins=n_bins, strategy="quantile")
    print(f"\n--- Calibration Check ({name}) ---")
    print(f"Brier score: {brier:.4f} | Mean predicted prob: {y_prob.mean():.4f} | True rate: {y_true.mean():.4f}")
    print(f"{'Bin':<5} {'Mean Predicted':<16} {'Actual Positive Rate'}")
    for i, (mp, fp) in enumerate(zip(mean_pred, frac_pos), start=1):
        print(f"{i:<5} {mp:<16.4f} {fp:.4f}")
    return brier


def train_and_evaluate() -> None:
    """Run the full Step 4 training, CV, calibration, and test evaluation pipeline."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA_PATH)

    X = df[MODEL_FEATURES]
    y = df["at_risk"]
    y_score = df["Exam_Score"]

    # 1. Stratified 80/20 split (test set untouched until final evaluation)
    X_train, X_test, y_train, y_test, score_train, score_test = train_test_split(
        X, y, y_score, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )
    print(f"Train shape: {X_train.shape} (at_risk={y_train.mean():.4f})")
    print(f"Test shape:  {X_test.shape} (at_risk={y_test.mean():.4f})")

    # 2 & 3. Compare Feature Set A (raw) vs B (raw + engineered minus sleep_deficit)
    feature_sets = {
        "A_raw": RAW_FEATURES,
        "B_engineered": MODEL_FEATURES,
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_df = run_cv_comparison(X_train, y_train, feature_sets, cv)
    print_cv_table(cv_df)

    # 5. Pick best model + feature set by CV F1
    best_row = cv_df.sort_values("f1_mean", ascending=False).iloc[0]
    best_fs = str(best_row["feature_set"])
    best_model_name = str(best_row["model"])
    best_cols = feature_sets[best_fs]
    print(f"\nSelected best model: {best_model_name} on {best_fs} (CV F1={best_row['f1_mean']:.4f})")

    n_neg = int((y_train == 0).sum())
    n_pos = int((y_train == 1).sum())
    base_pipe = build_pipeline(best_model_name, best_fs, n_neg / n_pos)

    # Out-of-fold CV probabilities for threshold tuning & calibration check
    oof_prob_raw = cross_val_predict(
        base_pipe, X_train[best_cols], y_train, cv=cv, method="predict_proba", n_jobs=-1
    )[:, 1]
    oof_brier_raw = print_calibration_summary("Uncalibrated OOF CV", y_train, oof_prob_raw)

    # Wrap in CalibratedClassifierCV if mean predicted prob deviates > 0.05 from base rate
    needs_calibration = abs(float(oof_prob_raw.mean()) - float(y_train.mean())) > 0.05
    if needs_calibration:
        print("\nUncalibrated probabilities are shifted due to class balancing -> wrapping in CalibratedClassifierCV (sigmoid).")
        final_model = CalibratedClassifierCV(estimator=base_pipe, method="sigmoid", cv=5)
        oof_prob = cross_val_predict(
            final_model, X_train[best_cols], y_train, cv=cv, method="predict_proba", n_jobs=-1
        )[:, 1]
        oof_brier_cal = print_calibration_summary("Calibrated OOF CV", y_train, oof_prob)
    else:
        final_model = base_pipe
        oof_prob = oof_prob_raw
        oof_brier_cal = oof_brier_raw

    # Tune decision threshold on OOF CV predictions only
    thr_info = tune_threshold(y_train, oof_prob)
    chosen_threshold = thr_info["best_f1"]["threshold"]
    print(f"\nOOF Threshold maximizing F1: {thr_info['best_f1']}")
    print(f"OOF Threshold for Recall >= 0.85: {thr_info['best_recall_85']}")
    print(f"Chosen decision threshold: {chosen_threshold}")

    # 6. Final fit on training split & single evaluation on test set
    final_model.fit(X_train[best_cols], y_train)
    test_prob = final_model.predict_proba(X_test[best_cols])[:, 1]
    test_pred = (test_prob >= chosen_threshold).astype(int)

    test_metrics = evaluate_predictions(y_test, test_prob, test_pred)
    test_brier = print_calibration_summary("Final Model on Test Set", y_test, test_prob)

    # Trivial baseline: Attendance < 75
    baseline_pred = (X_test["Attendance"] < 75).astype(int).to_numpy()
    baseline_metrics = evaluate_predictions(y_test, None, baseline_pred)

    print("\n=== FINAL TEST SET EVALUATION ===")
    print(
        f"Best Model ({best_model_name}, {best_fs}, thr={chosen_threshold}): "
        f"Recall={test_metrics['recall']:.4f}, Precision={test_metrics['precision']:.4f}, "
        f"F1={test_metrics['f1']:.4f}, ROC-AUC={test_metrics['roc_auc']:.4f}, "
        f"PR-AUC={test_metrics['pr_auc']:.4f}"
    )
    print(f"Confusion Matrix [TN, FP / FN, TP]: {test_metrics['confusion_matrix']}")
    print(
        f"Trivial Baseline (Attendance < 75): "
        f"Recall={baseline_metrics['recall']:.4f}, Precision={baseline_metrics['precision']:.4f}, "
        f"F1={baseline_metrics['f1']:.4f}"
    )
    print(f"Baseline Confusion Matrix: {baseline_metrics['confusion_matrix']}")

    # 8. Optional regression view: GradientBoostingRegressor for Exam_Score
    reg_pipe = Pipeline(
        [
            ("clipper", ColumnUpperClipper(column="study_efficiency", quantile=0.99)),
            ("imputer", SimpleImputer(strategy="median")),
            ("reg", GradientBoostingRegressor(random_state=RANDOM_STATE)),
        ]
    )
    reg_pipe.fit(X_train[best_cols], score_train)
    pred_scores = reg_pipe.predict(X_test[best_cols])
    reg_r2 = float(r2_score(score_test, pred_scores))
    reg_mae = float(mean_absolute_error(score_test, pred_scores))
    flagged_below_65 = pred_scores < THRESHOLD
    reg_flag_precision = float(y_test[flagged_below_65].mean()) if flagged_below_65.sum() > 0 else 0.0
    reg_flag_recall = float(recall_score(y_test, flagged_below_65.astype(int), zero_division=0))

    print("\n=== OPTIONAL REGRESSION VIEW (Exam_Score) ===")
    print(f"Test R2: {reg_r2:.4f} | Test MAE: {reg_mae:.4f}")
    print(
        f"Flagged < {THRESHOLD}: {int(flagged_below_65.sum())} students | "
        f"Share truly at risk (precision): {reg_flag_precision:.4f} | Recall: {reg_flag_recall:.4f}"
    )

    # 9. Save model, metrics, and test predictions
    joblib.dump(final_model, MODELS_DIR / "best_model.joblib")

    metrics_payload = {
        "best_model": best_model_name,
        "feature_set": best_fs,
        "features": best_cols,
        "calibrated": needs_calibration,
        "chosen_threshold": chosen_threshold,
        "threshold_tuning_oof": thr_info,
        "cv_results": cv_df.to_dict(orient="records"),
        "test_metrics": test_metrics,
        "test_brier_score": test_brier,
        "oof_brier_raw": oof_brier_raw,
        "oof_brier_calibrated": oof_brier_cal,
        "trivial_baseline_test": baseline_metrics,
        "regression_view_test": {
            "r2": reg_r2,
            "mae": reg_mae,
            "flagged_count": int(flagged_below_65.sum()),
            "flagged_true_risk_share": reg_flag_precision,
            "flagged_recall": reg_flag_recall,
        },
    }
    with open(MODELS_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    test_preds_df = pd.DataFrame(
        {
            "row_index": X_test.index,
            "true_label": y_test.values,
            "probability": test_prob,
            "predicted_label": test_pred,
        }
    )
    test_preds_df.to_csv(MODELS_DIR / "test_predictions.csv", index=False)
    print("\nSaved models/best_model.joblib, models/metrics.json, models/test_predictions.csv")


def assign_probability_band(prob: float, threshold: float = 0.71, medium_cutoff: float = 0.05) -> str:
    """Map predicted risk probability to High (>= threshold), Medium (0.05-threshold), Low (< 0.05)."""
    if prob >= threshold:
        return "High"
    if prob >= medium_cutoff:
        return "Medium"
    return "Low"


def predict_from_raw(
    df_raw: pd.DataFrame,
    model=None,
    threshold: float | None = None,
) -> pd.DataFrame:
    """Run cleaning -> feature building -> saved model -> risk score, band, and flag."""
    if model is None:
        model = joblib.load(MODELS_DIR / "best_model.joblib")
    if threshold is None:
        with open(MODELS_DIR / "metrics.json", encoding="utf-8") as f:
            threshold = float(json.load(f)["chosen_threshold"])

    cleaned = clean_data(df_raw)
    encoded = encode_features(cleaned)
    featured = build_engineered_features(encoded)
    X = featured[MODEL_FEATURES]

    probs = model.predict_proba(X)[:, 1]
    flags = (probs >= threshold).astype(int)
    bands = [assign_probability_band(float(p), threshold) for p in probs]

    return pd.DataFrame(
        {
            "risk_score": probs,
            "predicted_at_risk": flags,
            "risk_band": bands,
        },
        index=df_raw.index,
    )


if __name__ == "__main__":
    train_and_evaluate()
