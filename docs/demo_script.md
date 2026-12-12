# 3-Minute Live Demo Script
**TRIGON 2.0 – Doomsday Data Hackathon**

### Pre-Demo Setup
1. Open a terminal in the project root (`THE_OUTLIERS` / `C:\doomsday`).
2. Activate `.venv` and launch:
   ```powershell
   .venv\Scripts\streamlit.exe run app/app.py
   ```
3. Keep the browser open on the **Student Risk & Interventions** tab.

---

### Minute 0:00 – 0:45 | Framing & Cohort Overview
- **Point to the top banner:**
  > *"First, we are transparent about our target: there is no dropout column in this dataset, so we use `Exam_Score < 65` as an early academic risk proxy."*
- **Point to the KPI cards & Sidebar:**
  > *"Across 6,607 students, 21.8% are High Risk (`>= 0.71`) and 9.1% are Medium Risk (`0.05–0.71`). Advisors can filter by Risk Band, School Type, or Learning Disabilities and export the prioritised CSV for outreach."*

### Minute 0:45 – 1:45 | Student Detail & Grouped SHAP (`Student #1`)
- **Action:** Keep **Student `#1`** selected (top of the sorted High-Risk list, `Risk Score = 100.0%`, `High` band).
- **Point to the Gauge & Grouped SHAP Bar Chart:**
  > *"Student #1 is flagged at 100% risk. Instead of showing raw composite feature names, we aggregate SHAP values back to plain-English drivers: `Attendance (+11.52)`, `Hours_Studied (+4.42)`, and `Parental_Involvement (+3.87)`."*
- **Point to Recommended Actions & Advisor Summary:**
  > *"Because all three are actionable and in risky ranges, the agent recommends: Attendance counselling/mentor, Study-skills coaching, and a Parent-teacher meeting—with a ready-to-send advisor summary."*

### Minute 1:45 – 2:30 | Live What-If Intervention Simulator (`Student #14`)
- **Action:** Filter or select **Student `#14`** (Medium Risk, `Risk Score = 6.8%`, `Attendance` and `Hours_Studied` driving risk, plus `Family_Income` labeled `context, not actionable`).
- **Move the sliders:**
  1. Increase **Attendance (%)** from its current value up to `85%`.
  2. Increase **Hours Studied / Week** up to `22`.
- **Point to the Before/After Metric:**
  > *"Notice how `Family_Income` is marked as context-only and never triggers an action. When we simulate improving attendance to 85% and study hours to 22/week, `predict_from_raw` re-runs the full pipeline live and drops Student #14 from Medium Risk into Low Risk."*

### Minute 2:30 – 3:00 | Model & Fairness Tab
- **Action:** Click the **"Model and Fairness"** tab.
- **Point to the Comparison & Fairness Tables:**
  > *"Our Logistic Regression pipeline achieves 96.6% recall and 97.6% precision on the held-out test set—cutting false alarms from 242 (simple `Attendance < 75` rule) down to just 7. And our out-of-fold fairness check shows virtually zero recall gap across Gender (`0.0012`) and School Type (`0.0038`). Thank you!"*
