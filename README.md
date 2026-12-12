# Early Dropout and Academic Intervention Agent
**TRIGON 2.0 – Doomsday Data Hackathon**

## Overview
An end-to-end early academic risk prediction and intervention system built on `StudentPerformanceFactors.csv`.
Because the dataset has no explicit dropout column, we define an honest proxy target:
- **`at_risk = 1`** if `Exam_Score < 65` ("early academic risk, a leading indicator of dropout")
- **`risk_level`** bands for the dashboard: `High` (< 65), `Medium` (65–67), `Low` (68+)

## Project Structure
```
doomsday/
  data/                 # raw CSV (never modified) + processed_students.csv
  notebooks/
    01_eda_feature_building.ipynb
    02_modelling.ipynb
  src/
    features.py         # cleaning + feature building functions
    train.py            # trains and saves the best model
    interventions.py    # SHAP risk factor -> recommended action logic
  models/               # saved model (.joblib) and metrics
  app/
    app.py              # Streamlit dashboard
  reports/figures/      # saved EDA and evaluation plots
  requirements.txt
  README.md
  .gitignore
```

## Quickstart
```bash
pip install -r requirements.txt
python src/features.py
python src/train.py
streamlit run app/app.py
```
