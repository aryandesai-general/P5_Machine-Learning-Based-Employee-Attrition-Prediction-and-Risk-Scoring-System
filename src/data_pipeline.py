from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

RAW_DATA_PATH = DATA_DIR / "employee_attrition_raw.csv"
SCORED_DATA_PATH = DATA_DIR / "employee_attrition_scored.csv"
EDA_SUMMARY_PATH = DATA_DIR / "eda_summary.json"
MODEL_BUNDLE_PATH = MODELS_DIR / "model_bundle.joblib"
METRICS_PATH = MODELS_DIR / "metrics.json"

TARGET_COL = "Attrition"
ID_COL = "EmployeeID"

BINARY_COLS = ["Gender", "OverTime"]
ORDINAL_COLS = ["BusinessTravel"]
NOMINAL_COLS = ["Department", "EducationField", "JobRole", "MaritalStatus"]
RATE_COLS = ["DailyRate", "HourlyRate", "MonthlyRate"]
ENGINEERED_COLS = [
    "IncomeToExperience",
    "PromotionDelayRatio",
    "PromotionDelayFlag",
    "EngagementComposite",
    "WorkloadStressFlag",
]

BASE_NUMERIC_COLS = [
    "Age",
    "DailyRate",
    "DistanceFromHome",
    "Education",
    "EnvironmentSatisfaction",
    "HourlyRate",
    "JobInvolvement",
    "JobLevel",
    "JobSatisfaction",
    "MonthlyIncome",
    "MonthlyRate",
    "NumCompaniesWorked",
    "PercentSalaryHike",
    "PerformanceRating",
    "RelationshipSatisfaction",
    "StockOptionLevel",
    "TotalWorkingYears",
    "TrainingTimesLastYear",
    "WorkLifeBalance",
    "YearsAtCompany",
    "YearsInCurrentRole",
    "YearsSinceLastPromotion",
    "YearsWithCurrManager",
]


def load_raw_data(path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    df[ID_COL] = [f"EMP-{i:04d}" for i in range(1, len(df) + 1)]
    return df


def audit_dataset(df: pd.DataFrame) -> dict:
    raw_cols = [c for c in df.columns if c != ID_COL]
    feature_cols = [c for c in raw_cols if c != TARGET_COL]
    target_counts = df[TARGET_COL].value_counts().sort_index().to_dict()
    constant_cols = [c for c in feature_cols if df[c].nunique(dropna=False) <= 1]
    return {
        "rows": int(len(df)),
        "raw_columns": int(len(raw_cols)),
        "feature_columns": int(len(feature_cols)),
        "null_cells": int(df[raw_cols].isna().sum().sum()),
        "duplicate_rows": int(df[raw_cols].duplicated().sum()),
        "constant_columns": constant_cols,
        "stayed_count": int(target_counts.get(0, 0)),
        "attrition_count": int(target_counts.get(1, 0)),
        "attrition_rate": float(df[TARGET_COL].mean()),
        "consistency_violations": {
            "years_at_company_gt_total_working": int((df["YearsAtCompany"] > df["TotalWorkingYears"]).sum()),
            "years_in_role_gt_at_company": int((df["YearsInCurrentRole"] > df["YearsAtCompany"]).sum()),
            "years_since_promo_gt_at_company": int((df["YearsSinceLastPromotion"] > df["YearsAtCompany"]).sum()),
            "years_with_mgr_gt_at_company": int((df["YearsWithCurrManager"] > df["YearsAtCompany"]).sum()),
        },
        "numeric_ranges": {
            col: {
                "min": float(df[col].min()),
                "median": float(df[col].median()),
                "mean": float(df[col].mean()),
                "max": float(df[col].max()),
            }
            for col in [
                "Age",
                "MonthlyIncome",
                "DistanceFromHome",
                "TotalWorkingYears",
                "YearsAtCompany",
                "YearsSinceLastPromotion",
            ]
        },
    }


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["IncomeToExperience"] = out["MonthlyIncome"] / (out["TotalWorkingYears"] + 1.0)
    out["PromotionDelayRatio"] = out["YearsSinceLastPromotion"] / (out["YearsAtCompany"] + 1.0)
    out["PromotionDelayFlag"] = (
        (out["YearsSinceLastPromotion"] >= 3) & (out["YearsAtCompany"] >= 3)
    ).astype(int)
    out["EngagementComposite"] = out[
        [
            "JobSatisfaction",
            "EnvironmentSatisfaction",
            "JobInvolvement",
            "RelationshipSatisfaction",
        ]
    ].mean(axis=1)
    out["WorkloadStressFlag"] = (
        (out["OverTime"] == "Yes")
        & ((out["WorkLifeBalance"] <= 2) | (out["BusinessTravel"] == "Travel_Frequently"))
    ).astype(int)
    return out


def get_feature_columns(include_engineered: bool = True, drop_rates: bool = False) -> tuple[list[str], list[str]]:
    numeric = [c for c in BASE_NUMERIC_COLS if not (drop_rates and c in RATE_COLS)]
    if include_engineered:
        numeric = numeric + ENGINEERED_COLS
    categorical = ORDINAL_COLS + BINARY_COLS + NOMINAL_COLS
    return numeric, categorical


def build_preprocessor(numeric_cols: list[str], scale_numeric: bool = True) -> ColumnTransformer:
    num_transformer = StandardScaler() if scale_numeric else "passthrough"
    return ColumnTransformer(
        transformers=[
            ("num", num_transformer, numeric_cols),
            (
                "ord",
                OrdinalEncoder(
                    categories=[["Non-Travel", "Travel_Rarely", "Travel_Frequently"]],
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                ),
                ORDINAL_COLS,
            ),
            (
                "bin",
                OrdinalEncoder(
                    categories=[["Female", "Male"], ["No", "Yes"]],
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                ),
                BINARY_COLS,
            ),
            (
                "nom",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False, drop=None),
                NOMINAL_COLS,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def assign_risk_tier(prob: float, low_threshold: float = 0.30, high_threshold: float = 0.60) -> str:
    if prob < low_threshold:
        return "Low Risk"
    if prob <= high_threshold:
        return "Medium Risk"
    return "High Risk"


def wilson_ci(successes: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if total == 0:
        return 0.0, 0.0
    p = successes / total
    denom = 1.0 + z * z / total
    center = (p + z * z / (2.0 * total)) / denom
    half = z * np.sqrt((p * (1.0 - p) + z * z / (4.0 * total)) / total) / denom
    return float(max(0.0, center - half)), float(min(1.0, center + half))
