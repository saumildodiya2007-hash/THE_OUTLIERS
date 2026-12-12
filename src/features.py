"""
Cleaning, encoding, and feature-engineering helpers for the Early Academic Risk project.

All engineered features are built strictly from input columns (never Exam_Score)
to prevent target leakage.
"""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


THRESHOLD = 65
MAX_HOURS_STUDIED = 44.0
BOTTOM_25_HOURS_CUTOFF = 16.0  # 25th percentile of Hours_Studied in raw data

# Explicit column lists avoid pandas 3.0 `str` vs `object` dtype quirks.
CATEGORICAL_COLUMNS = [
    "Parental_Involvement",
    "Access_to_Resources",
    "Extracurricular_Activities",
    "Motivation_Level",
    "Internet_Access",
    "Family_Income",
    "Teacher_Quality",
    "School_Type",
    "Peer_Influence",
    "Learning_Disabilities",
    "Parental_Education_Level",
    "Distance_from_Home",
    "Gender",
]

NUMERIC_COLUMNS = [
    "Hours_Studied",
    "Attendance",
    "Sleep_Hours",
    "Previous_Scores",
    "Tutoring_Sessions",
    "Physical_Activity",
    "Exam_Score",
]

ORDINAL_MAPS = {
    "Parental_Involvement": {"Low": 0, "Medium": 1, "High": 2},
    "Access_to_Resources": {"Low": 0, "Medium": 1, "High": 2},
    "Motivation_Level": {"Low": 0, "Medium": 1, "High": 2},
    "Family_Income": {"Low": 0, "Medium": 1, "High": 2},
    "Teacher_Quality": {"Low": 0, "Medium": 1, "High": 2, "Unknown": np.nan},
    "Peer_Influence": {"Negative": 0, "Neutral": 1, "Positive": 2},
    "Parental_Education_Level": {
        "High School": 0,
        "College": 1,
        "Postgraduate": 2,
        "Unknown": np.nan,
    },
    "Distance_from_Home": {"Near": 0, "Moderate": 1, "Far": 2, "Unknown": np.nan},
}

BINARY_MAPS = {
    "Extracurricular_Activities": {"No": 0, "Yes": 1},
    "Internet_Access": {"No": 0, "Yes": 1},
    "Learning_Disabilities": {"No": 0, "Yes": 1},
    "School_Type": {"Public": 0, "Private": 1},
    "Gender": {"Female": 0, "Male": 1},
}

ENGINEERED_FEATURES = [
    "low_attendance",
    "study_efficiency",
    "effort_index",
    "attendance_x_hours",
    "sleep_deficit",
    "home_support_index",
    "resource_index",
    "has_tutoring",
    "prev_score_band",
    "risk_flag_count",
]

TARGET_COLUMNS = ["Exam_Score", "at_risk", "risk_level"]

# Exact list of original encoded input features (19 columns)
RAW_FEATURES = [
    "Hours_Studied",
    "Attendance",
    "Parental_Involvement",
    "Access_to_Resources",
    "Extracurricular_Activities",
    "Sleep_Hours",
    "Previous_Scores",
    "Motivation_Level",
    "Internet_Access",
    "Tutoring_Sessions",
    "Family_Income",
    "Teacher_Quality",
    "School_Type",
    "Peer_Influence",
    "Physical_Activity",
    "Learning_Disabilities",
    "Parental_Education_Level",
    "Distance_from_Home",
    "Gender",
]

# Full feature list (never includes Exam_Score, at_risk, or risk_level)
FEATURES = RAW_FEATURES + ENGINEERED_FEATURES

# Modelling feature set B: raw + engineered features minus sleep_deficit
MODEL_FEATURES = RAW_FEATURES + [f for f in ENGINEERED_FEATURES if f != "sleep_deficit"]


class ColumnUpperClipper(BaseEstimator, TransformerMixin):
    """Clip a single DataFrame column at a training-split quantile to avoid outlier skew."""

    def __init__(self, column: str = "study_efficiency", quantile: float = 0.99):
        self.column = column
        self.quantile = quantile

    def fit(self, X: pd.DataFrame, y=None):
        """Learn the upper clipping threshold from the training split only."""
        if hasattr(X, "columns") and self.column in X.columns:
            self.upper_bound_ = float(X[self.column].quantile(self.quantile))
        else:
            self.upper_bound_ = None
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Apply the learned upper bound without mutating the input DataFrame."""
        if self.upper_bound_ is None or not hasattr(X, "columns") or self.column not in X.columns:
            return X
        out = X.copy()
        out[self.column] = out[self.column].clip(upper=self.upper_bound_)
        return out


def load_raw_data(csv_path: str | Path = "data/StudentPerformanceFactors.csv") -> pd.DataFrame:
    """Load the raw student performance CSV without modifying it on disk."""
    return pd.read_csv(csv_path)


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean raw student records for EDA and downstream feature building."""
    cleaned = df.copy()
    cleaned = cleaned.drop_duplicates().reset_index(drop=True)
    if "Exam_Score" in cleaned.columns:
        cleaned["Exam_Score"] = cleaned["Exam_Score"].clip(upper=100)

    for col in CATEGORICAL_COLUMNS:
        if col in cleaned.columns:
            cleaned[col] = cleaned[col].fillna("Unknown")

    return cleaned


def encode_features(df: pd.DataFrame) -> pd.DataFrame:
    """Encode ordinal and binary columns while keeping Unknowns as NaN for pipeline imputation."""
    encoded = df.copy()

    for col, mapping in ORDINAL_MAPS.items():
        if col in encoded.columns:
            encoded[col] = encoded[col].map(mapping).astype("float64")

    for col, mapping in BINARY_MAPS.items():
        if col in encoded.columns:
            encoded[col] = encoded[col].map(mapping).astype("int64")

    return encoded


def build_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create 10 domain features strictly from input predictors (never Exam_Score)."""
    out = df.copy()

    out["low_attendance"] = (out["Attendance"] < 75).astype(int)
    out["study_efficiency"] = out["Previous_Scores"] / (out["Hours_Studied"] + 1)
    out["effort_index"] = 0.5 * (out["Hours_Studied"] / MAX_HOURS_STUDIED) + 0.5 * (
        out["Attendance"] / 100.0
    )
    out["attendance_x_hours"] = out["Attendance"] * out["Hours_Studied"] / 100.0
    out["sleep_deficit"] = (out["Sleep_Hours"] < 6).astype(int)

    # Fill missing ordinal components with 0 in composite indices so NaNs remain
    # isolated to Teacher_Quality, Parental_Education_Level, and Distance_from_Home.
    out["home_support_index"] = (
        out["Parental_Involvement"] + out["Parental_Education_Level"].fillna(0)
    )
    out["resource_index"] = (
        out["Access_to_Resources"]
        + out["Internet_Access"]
        + out["Teacher_Quality"].fillna(0)
    )

    out["has_tutoring"] = (out["Tutoring_Sessions"] > 0).astype(int)
    out["prev_score_band"] = pd.cut(
        out["Previous_Scores"],
        bins=[0, 60, 75, 90, 100],
        labels=[0, 1, 2, 3],
        include_lowest=True,
    ).astype(int)

    low_hours = (out["Hours_Studied"] <= BOTTOM_25_HOURS_CUTOFF).astype(int)
    low_motivation = (out["Motivation_Level"] == 0).astype(int)
    low_resources = (out["Access_to_Resources"] == 0).astype(int)
    no_internet = (out["Internet_Access"] == 0).astype(int)
    low_parent = (out["Parental_Involvement"] == 0).astype(int)

    out["risk_flag_count"] = (
        out["low_attendance"]
        + low_hours
        + out["sleep_deficit"]
        + low_motivation
        + low_resources
        + no_internet
        + low_parent
    )

    return out


def assign_risk_level(score: float) -> str:
    """Map Exam_Score to dashboard risk bands: High (<65), Medium (65-67), Low (>=68)."""
    if score < THRESHOLD:
        return "High"
    if score <= 67:
        return "Medium"
    return "Low"


def add_targets(df: pd.DataFrame, threshold: int = THRESHOLD) -> pd.DataFrame:
    """Add proxy target `at_risk` and 3-band `risk_level` from Exam_Score."""
    out = df.copy()
    out["at_risk"] = (out["Exam_Score"] < threshold).astype(int)
    out["risk_level"] = out["Exam_Score"].apply(assign_risk_level)
    return out


def build_processed_dataset(
    raw_csv: str | Path = "data/StudentPerformanceFactors.csv",
    output_csv: str | Path = "data/processed_students.csv",
) -> pd.DataFrame:
    """Run full cleaning, encoding, feature engineering, and target creation pipeline."""
    raw_df = load_raw_data(raw_csv)
    cleaned_df = clean_data(raw_df)
    encoded_df = encode_features(cleaned_df)
    featured_df = build_engineered_features(encoded_df)
    processed_df = add_targets(featured_df)

    Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
    processed_df.to_csv(output_csv, index=False)
    return processed_df


if __name__ == "__main__":
    processed = build_processed_dataset()
    print(f"Saved data/processed_students.csv with shape {processed.shape}")
