# 3-Minute Live Demo Script
**TRIGON 2.0 – Doomsday Data Hackathon**

### Pre-Demo Setup
1. Open a terminal in the project root (`THE_OUTLIERS` / `C:\doomsday`).
2. Activate `.venv` and launch:
   ```powershell
   .venv\Scripts\streamlit.exe run app/app.py
   ```
3. Keep the browser open on the **Students** tab (collapsed sidebar filters on the left).

---

### Minute 0:00 – 0:40 | Framing & Cohort Overview (`Students` Tab)
- **Point to the subtle proxy note under the hero title:**
  > *"First, we are transparent about our target: there is no dropout column in this dataset, so we use `Exam_Score < 65` as an early academic risk proxy."*
- **Point to the 4 KPI cards & `Students` table:**
  > *"Across 6,607 students, 21.8% are High risk (`>= 0.71`) and 9.1% are Medium risk (`0.05–0.71`). The table ranks students by `Risk` with plain-English `Risk level`, `Main factors`, and `Recommended actions`, and advisors can filter in the sidebar or download the filtered CSV."*

### Minute 0:40 – 1:30 | Detail & What-If (`Student Detail & What-If` Tab)
- **Action:** Click **Student Detail & What-If** and select **Student `#1`** (or **Student `#14`** for a Medium-risk example).
- **Point to the Gauge, `Main factors`, and `Recommended actions`:**
  > *"Instead of exposing raw SHAP numbers or composite feature names, `Main factors` shows plain-English drivers with relative 'raises risk' bars—and marks background attributes like `Family income` as 'context only' so they never trigger actions."*
- **Move the What-If sliders (`Attendance`, `Study hours`):**
  > *"When we raise `Attendance` to 85% and `Study hours` to 22/week for a Medium-risk student like `#14`, `predict_from_raw` re-runs the pipeline live and shows the Before → After risk drop."*

### Minute 1:30 – 2:30 | Human-in-the-Loop Action (`Agent Console` Tab)
- **Action:** Click the **Agent Console** tab (note the *"Human-in-the-loop: advisor approves every action"* badge).
- **Point to the `Likely to improve` (`1,808`) vs `Needs intensive support` (`232`) cards and queue table:**
  > *"The queue defaults to 'Likely to improve first'—showing `Priority`, `Student`, `Risk level`, `Risk`, `Main factors`, `Suggested plan`, and `Expected result`. For Student `#5295`, the top-2 plan brings risk from `>99% -> <1%`."*
- **Action:** Select **Student `#5295`**, switch `Outreach Audience` (`mentor`, `student`, `parent`), and click **Approve plan**:
  > *"The agent drafts an audience-appropriate message strictly from that student's own plan actions—never mentioning risk scores or sensitive attributes—and the advisor approves every plan before exporting the approved CSV."*

### Minute 2:30 – 3:00 | Credibility & Guardrails (`Model & Fairness` Tab)
- **Action:** Click the **Model & Fairness** tab.
- **Point to the Metric Cards & Fairness Table:**
  > *"Our Logistic Regression pipeline achieves 0.966 recall and 0.976 precision on the held-out test set—cutting false alarms from 242 (`Attendance < 75` baseline) down to 7—with near-zero recall gaps across `Gender` and `School type`. Thank you!"*
