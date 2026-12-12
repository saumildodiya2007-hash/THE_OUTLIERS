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

### Minute 1:30 – 2:30 | Human-in-the-Loop Action & Agent Limits (`Agent Console` Tab)
- **Action:** Click the **Agent Console** tab (note the *"Human-in-the-loop: advisor approves every action"* badge).
- **Point to the `Likely to improve` (`1,808`) vs `Needs intensive support` (`232`) cards and queue table:**
  > *"The queue defaults to 'Likely to improve first'—showing `Priority`, `Student`, `Risk level`, `Risk`, `Main factors`, `Suggested plan`, and `Expected result`."*
- **Action (Likely to improve example — Student `#5515`):** Set **Show** to `All (2040)` and select **Student `#5515`** (`Priority 960`), then switch `Outreach Audience` (`mentor`, `student`, `parent`) and click **Approve plan**:
  > *"For Student #5515, the main factors are `Study hours`, `Attendance`, and `Parental involvement`. Simulating `Attendance counselling / mentor + Study-skills coaching` (`Attendance 75% -> 85%`, `Hours_Studied 11 -> 16 hrs/wk`) drops estimated risk from `>99% -> 15%`. The agent drafts an outreach message strictly from those plan actions—never mentioning risk scores or sensitive attributes—and the advisor approves it."*
- **Action (Agent knows its limits — Student `#1101`):** Switch **Sort by** to `Needs intensive support` and select **Student `#1101`** (`Priority 1`, `Outreach Audience = mentor`):
  > *"Equally important, our agent knows its limits. For Student #1101—driven by `Attendance`, `Study hours`, and `Access to resources`—standard nudges (`Attendance 62% -> 72%`, `Hours_Studied 3 -> 8 hrs/wk`) still leave risk at `>99% -> >99%`. Instead of pretending a quick nudge solves it, the agent labels it `Needs intensive support` and drafts a mentor message requesting a structured one-to-one meeting, a referral to the student counsellor, and a weekly progress check for the next month."*

### Minute 2:30 – 3:00 | Credibility & Guardrails (`Model & Fairness` Tab)
- **Action:** Click the **Model & Fairness** tab.
- **Point to the Metric Cards & Fairness Table:**
  > *"Our Logistic Regression pipeline achieves 0.966 recall and 0.976 precision on the held-out test set—cutting false alarms from 242 (`Attendance < 75` baseline) down to 7—with near-zero recall gaps across `Gender` and `School type`. Thank you!"*
