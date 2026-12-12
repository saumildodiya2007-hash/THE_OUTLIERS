# Early Dropout & Academic Intervention Agent
**TRIGON 2.0 – Doomsday Data Hackathon**

An end-to-end early academic risk prediction, explainability, and intervention recommendation system built on `StudentPerformanceFactors.csv` (6,607 student records).

> **Honest Proxy Framing:** The dataset contains **no explicit dropout column**. We define `at_risk = 1` when `Exam_Score < 65` (~22.0% of students) and describe it honestly as **early academic risk, a leading indicator of dropout**. Dashboard risk bands are defined from the model's predicted risk score: `High` (`>= 0.71`), `Medium` (`0.05 – 0.71`), and `Low` (`< 0.05`).

---

## Architecture

```
data/StudentPerformanceFactors.csv
  └─> src/features.py        (cap Exam_Score at 100, ordinal/binary encoding, 10 engineered features)
        └─> src/train.py     (80/20 stratified split, 5-fold CV, Pipeline + LogisticRegression, OOF threshold=0.71)
              └─> src/interventions.py  (SHAP LinearExplainer -> grouped raw drivers -> rule-based actions + fairness)
                    └─> src/agent.py    (simulated plans, prioritised case queue, outreach drafting)
                          └─> app/app.py  (Streamlit dashboard: Students, Student Detail & What-If, Agent Console, Model & Fairness)
```

---

## Project Structure

```
doomsday/
  data/
    StudentPerformanceFactors.csv   # raw dataset (never modified)
    processed_students.csv          # cleaned, encoded, engineered dataset (6607 x 32)
  notebooks/
    01_eda_feature_building.ipynb   # EDA & saved plots
    02_modelling.ipynb              # CV comparison, calibration & evaluation
  src/
    __init__.py
    features.py                     # cleaning, encoding, engineered features, ColumnUpperClipper
    train.py                        # training, CV, threshold tuning, predict_from_raw()
    interventions.py                # grouped SHAP, actionable rules, OOF fairness, ablation
    agent.py                        # simulated interventions, prioritised queue, outreach drafting
  models/
    best_model.joblib               # saved sklearn Pipeline (clipper -> median imputer -> scaler -> LogisticRegression)
    metrics.json                    # CV, test, baseline, calibration, and regression metrics
    test_predictions.csv            # held-out test set predictions
    grouped_shap_values.csv         # per-student grouped SHAP values (6607 x 19)
    student_recommendations.csv     # full-cohort risk scores, bands, drivers, and actions
    fairness_oof.csv                # out-of-fold fairness metrics by subgroup
  app/
    app.py                          # Streamlit dashboard (4 tabs; render-time display labels & Agent Console)
  docs/
    presentation_outline.md         # 10-slide hackathon pitch outline + speaker notes
    demo_script.md                  # 3-minute live demo script
  reports/figures/                  # 6 saved EDA plots
  requirements.txt
  README.md
  .gitignore
```

---

## Setup & Run Commands

```bash
git clone https://github.com/saumildodiya2007-hash/THE_OUTLIERS.git
cd THE_OUTLIERS

python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate

pip install -r requirements.txt

# Optional: re-run pipeline from scratch
python src/features.py
python src/train.py
python src/interventions.py

# Launch the Streamlit dashboard
streamlit run app/app.py
```

---

## Dashboard Overview (`app/app.py`)
The Streamlit UI presents 4 KPI cards (`Total Students`, `High Risk %`, `Medium Risk %`, `Avg Risk Score`), collapsed sidebar filters (`Risk level`, `School type`, `Learning disability`), and 4 tabs:
1. **Students:** Prioritised student table (`Student`, `Risk`, `Risk level`, `Main factors`, `Recommended actions`) with CSV export (raw column names preserved in CSV).
2. **Student Detail & What-If:** Risk gauge and `Risk level` pill, `Main factors` with relative `"raises risk"` / `"context only"` indicators (no raw SHAP numbers on screen), actionable recommendation cards, and a live What-If simulator.
3. **Agent Console:** Human-in-the-loop advisor workflow (`Priority`, `Student`, `Risk level`, `Risk`, `Main factors`, `Suggested plan`, `Expected result`) comparing **Likely to improve** (`1,808` cases; raw `plan_outcome = "Quick win"` in code/CSV) vs **Needs intensive support** (`232` cases), simulated before/after risk impact, audience-specific outreach drafting (`mentor`, `student`, `parent`), and plan approval with CSV export.
4. **Model & Fairness:** Side-by-side test metrics vs. the `Attendance < 75` baseline, out-of-fold fairness table, and 5-fold CV comparison.

---

## Final Model & Baseline Comparison (from `models/metrics.json`)

- **Selected Model:** `LogisticRegression` (`class_weight="balanced"`) on `B_engineered` (28 features: 19 encoded raw inputs + 9 engineered features; `sleep_deficit` excluded due to near-zero correlation `-0.011`).
- **OOF Decision Threshold:** `0.71` (tuned on out-of-fold CV predictions only; test set was never used for tuning).

### 5-Fold Stratified CV (`B_engineered`, Training Split = 5,285 rows)
| Model | Recall | Precision | F1 | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|
| **LogisticRegression** | **0.994 ± 0.004** | **0.913 ± 0.020** | **0.952 ± 0.012** | **0.997 ± 0.002** | **0.983 ± 0.015** |
| LightGBM | 0.938 ± 0.017 | 0.848 ± 0.025 | 0.890 ± 0.013 | 0.988 ± 0.003 | 0.960 ± 0.016 |
| XGBoost | 0.953 ± 0.009 | 0.832 ± 0.022 | 0.889 ± 0.010 | 0.989 ± 0.003 | 0.962 ± 0.015 |
| RandomForest | 0.933 ± 0.014 | 0.722 ± 0.033 | 0.813 ± 0.020 | 0.972 ± 0.005 | 0.913 ± 0.020 |

### Held-Out Test Set (1,322 rows) vs. Trivial Baseline
| Model | Recall | Precision | F1 | ROC-AUC | PR-AUC | Confusion Matrix `[[TN, FP], [FN, TP]]` |
|---|---:|---:|---:|---:|---:|---|
| **LogisticRegression (`thr=0.71`)** | **0.9656** | **0.9757** | **0.9706** | **0.9983** | **0.9875** | `[[1024, 7], [10, 281]]` |
| Trivial Baseline (`Attendance < 75`) | 0.8076 | 0.4927 | 0.6120 | — | — | `[[789, 242], [56, 235]]` |

- **Optional Regression View (`GradientBoostingRegressor` on `Exam_Score`):** Test `R2 = 0.6505`, `MAE = 0.8195`; flagging predicted score `< 65` captures `93.81%` of at-risk students with `84.26%` precision.

---

## Subgroup Fairness & Socioeconomic Ablation

### Out-of-Fold Fairness Check (`models/fairness_oof.csv`, All 6,607 Rows)
| Attribute | Subgroup | Count | Recall | Precision | Flag Rate | Missed (FN) |
|---|---|---:|---:|---:|---:|---:|
| `Gender` | Female | 2,793 | 0.9587 | 0.9757 | 0.2213 | 26 |
| | Male | 3,814 | 0.9599 | 0.9611 | 0.2155 | 33 |
| `School_Type` | Private | 2,009 | 0.9621 | 0.9690 | 0.2086 | 16 |
| | Public | 4,598 | 0.9583 | 0.9667 | 0.2221 | 43 |
| `Learning_Disabilities` | No | 5,912 | 0.9565 | 0.9709 | 0.2031 | 53 |
| | Yes | 695 | 0.9742 | 0.9498 | 0.3439 | 6 |

- **Fairness Guardrail:** `Gender`, `Family_Income`, `School_Type`, `Distance_from_Home`, and `Parental_Education_Level` are **never** used to trigger intervention recommendations.
- **Demographic Ablation (5-Fold CV):** Removing `Family_Income`, `Distance_from_Home`, `Parental_Education_Level`, and `home_support_index` drops CV recall from **0.994 → 0.951** and precision from **0.913 → 0.806** (ROC-AUC `0.997 → 0.989`), showing these background factors carry real predictive signal for early risk detection even though interventions only target actionable academic behaviors.

---

## Limitations
1. **Proxy Target:** `at_risk = (Exam_Score < 65)` measures early academic risk, not confirmed school dropout, because no dropout label exists in the dataset.
2. **Near-Linear Relationships:** The dataset's relationships are close to linear, so scores are very high (`ROC-AUC = 0.9983`) and may not transfer to messier real-world data.
3. **Risk Score Calibration:** Because the model uses `class_weight="balanced"`, the raw output score is a class-balanced risk score rather than a strictly calibrated real-world probability (addressed operationally via OOF threshold tuning at `0.71`).
4. **Unvalidated Interventions:** The rule-based intervention mappings are grounded in educational best practices but have not been validated on longitudinal student outcomes.
