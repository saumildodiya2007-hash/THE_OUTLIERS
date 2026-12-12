# Presentation Outline — Early Dropout & Academic Intervention Agent
**TRIGON 2.0 – Doomsday Data Hackathon**

---

### Slide 1: Problem Statement — Catching At-Risk Students Before They Drop Out
- Advisors lack a unified, explainable way to spot struggling students early in the term.
- **Our Solution:** Predict early academic risk, explain the *why* with grouped SHAP, recommend actionable interventions, and deliver it in a live Streamlit dashboard.
- *Speaker Notes:* Open with the human impact: by the time final grades arrive, it's too late to intervene. We built an end-to-end decision-support tool for academic advisors.

### Slide 2: Why a Proxy Target (`Exam_Score < 65`)
- The dataset (`StudentPerformanceFactors.csv`, 6,607 rows) has no explicit dropout column.
- We define `at_risk = 1` when `Exam_Score < 65` (22.0% of students) as an **early academic risk indicator**, a leading signal of dropout.
- *Speaker Notes:* Be 100% transparent with judges: we never claim this predicts literal dropout; we frame it honestly as early academic risk.

### Slide 3: Data & Key EDA Findings
- 6,607 students, 19 input features; 1 impossible score (`101`) capped at `100`; 3 columns with missing values (`Teacher_Quality`, `Parental_Education_Level`, `Distance_from_Home`) imputed inside the pipeline after splitting.
- Strongest correlations with `Exam_Score`: `Attendance` (`0.58`) and `Hours_Studied` (`0.45`).
- Students with `< 70%` attendance have a `56.1%` at-risk rate vs `1.3%` for `90%+`.
- *Speaker Notes:* Walk through `reports/figures/01_exam_score_distribution.png` and `04_correlation_heatmap.png`.

### Slide 4: Leak-Free Feature Engineering
- Preserved ordinal scales (`Low/Medium/High -> 0/1/2`) and built 10 domain features strictly from input columns (never `Exam_Score`).
- Top engineered signals: `effort_index` (`-0.60` corr with `at_risk`), `attendance_x_hours` (`-0.51`), `risk_flag_count` (`+0.47`).
- Excluded `sleep_deficit` (`-0.011` corr) from modelling and clipped `study_efficiency` at the 99th percentile on training folds only.
- *Speaker Notes:* Emphasize zero data leakage: all clipping, median imputation, and scaling live inside the sklearn `Pipeline`.

### Slide 5: Model Comparison (5-Fold Stratified CV)
- Compared Logistic Regression, Random Forest, XGBoost, and LightGBM on raw vs. engineered features.
- `LogisticRegression` on `B_engineered` led with **CV F1 = `0.952`**, **Recall = `0.994`**, **ROC-AUC = `0.997`**.
- *Speaker Notes:* Explain *why* Logistic Regression beat tree ensembles: the underlying dataset has near-linear relationships, and simpler models generalize better here.

### Slide 6: Held-Out Test Results vs. Trivial Baseline
- Tuned decision threshold on out-of-fold CV (`0.71`) — never touched the test set during tuning.
- **Our Model:** `Recall = 0.966`, `Precision = 0.976`, `F1 = 0.971`, `ROC-AUC = 0.998` (`7` FP, `10` FN).
- **Trivial Baseline (`Attendance < 75`):** `Recall = 0.808`, `Precision = 0.493`, `F1 = 0.612` (`242` FP, `56` FN).
- *Speaker Notes:* Highlight the drop in false alarms from 242 to 7 — saving advisor bandwidth for students who truly need help.

### Slide 7: Explainability with Grouped SHAP
- `shap.LinearExplainer` explains each prediction in log-odds space.
- Because engineered features (`effort_index`, `attendance_x_hours`, `risk_flag_count`) share credit with raw inputs, we split composite SHAP values equally back to their source raw columns.
- Global top drivers: `Attendance` (`6.92`), `Hours_Studied` (`4.25`), `Previous_Scores` (`2.40`).
- *Speaker Notes:* Judges love this: instead of showing confusing composite feature names to advisors, we roll attribution back to plain-English raw drivers.

### Slide 8: Actionable Interventions & Fairness Guardrails
- Rules fire **only** when grouped SHAP pushes risk UP **and** the input is in a risky range (e.g. `Attendance < 80`, `Hours_Studied < 20`).
- Protected/background columns (`Gender`, `Family_Income`, `School_Type`, `Distance_from_Home`, `Parental_Education_Level`) **never** trigger recommendations.
- OOF Fairness Check: `Gender` recall gap = `0.0012`; `School_Type` recall gap = `0.0038`; ablation without SES drops recall `0.994 -> 0.951`.
- *Speaker Notes:* Show that we separate *prediction* (where socioeconomic context helps catch vulnerable students) from *intervention* (strictly actionable academic support).

### Slide 9: Live Streamlit Dashboard & Agent Console Demo
- Four clean tabs: **Students**, **Student Detail & What-If**, **Agent Console**, and **Model & Fairness**.
- **Students & Detail:** Risk gauge with `Risk level` pill, `Main factors` shown with relative `"raises risk"` / `"context only"` bars, and a live What-If simulator.
- **Agent Console:** Prioritised queue (`Priority`, `Student`, `Risk level`, `Risk`, `Main factors`, `Suggested plan`, `Expected result`) highlighting **Likely to improve** (`1,808`) vs **Needs intensive support** (`232`), plus human-in-the-loop outreach drafting and plan approval.
- *Speaker Notes:* Transition to the 3-minute live demo (`docs/demo_script.md`). Note that raw CSV exports preserve `plan_outcome = "Quick win"` while the UI displays "Likely to improve".

### Slide 10: Limitations & Next Steps
- **Limitations:** Proxy target (`Exam_Score < 65`), the dataset's relationships are close to linear, so scores are very high and may not transfer to messier real-world data, class-balanced risk score (not a calibrated real-world probability), unvalidated intervention rules.
- **Next Steps:** Validate on real institutional longitudinal data, A/B test intervention efficacy, and integrate LMS attendance feeds.
- *Speaker Notes:* End with humility and a clear roadmap for production deployment.
