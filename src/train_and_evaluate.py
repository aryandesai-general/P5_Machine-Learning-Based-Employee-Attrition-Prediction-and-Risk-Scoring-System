import json
import platform
import warnings
import joblib
import matplotlib
import numpy as np
import pandas as pd
import plotly
import scipy
import sklearn
import statsmodels
import streamlit
import imblearn
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from scipy import stats
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline

from src.data_pipeline import (
    DATA_DIR,
    EDA_SUMMARY_PATH,
    ENGINEERED_COLS,
    ID_COL,
    METRICS_PATH,
    MODEL_BUNDLE_PATH,
    MODELS_DIR,
    NOMINAL_COLS,
    ORDINAL_COLS,
    BINARY_COLS,
    TARGET_COL,
    assign_risk_tier,
    audit_dataset,
    build_preprocessor,
    engineer_features,
    get_feature_columns,
    load_raw_data,
    wilson_ci,
)

warnings.filterwarnings("ignore")

RANDOM_STATE = 42
TEST_SIZE = 0.20
BOOTSTRAP_N = 2000
RESAMPLE_SEEDS = 30
LOW_THRESHOLD = 0.30
HIGH_THRESHOLD = 0.60


def make_model_specs() -> dict:
    return {
        "Logistic Regression (Baseline)": (
            LogisticRegression(max_iter=2000, C=0.5, random_state=RANDOM_STATE),
            True,
            "none",
        ),
        "Logistic Regression (Class Weight)": (
            LogisticRegression(max_iter=2000, C=0.5, class_weight="balanced", random_state=RANDOM_STATE),
            True,
            "none",
        ),
        "Logistic Regression (SMOTE)": (
            LogisticRegression(max_iter=2000, C=0.5, random_state=RANDOM_STATE),
            True,
            "smote",
        ),
        "Random Forest (Class Weight)": (
            RandomForestClassifier(
                n_estimators=400,
                max_depth=10,
                min_samples_leaf=3,
                class_weight="balanced_subsample",
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
            False,
            "none",
        ),
        "Random Forest (SMOTE)": (
            RandomForestClassifier(
                n_estimators=400,
                max_depth=10,
                min_samples_leaf=3,
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
            False,
            "smote",
        ),
        "Gradient Boosting": (
            GradientBoostingClassifier(
                n_estimators=220,
                learning_rate=0.05,
                max_depth=3,
                subsample=0.85,
                random_state=RANDOM_STATE,
            ),
            False,
            "none",
        ),
        "HistGradient Boosting": (
            HistGradientBoostingClassifier(
                max_iter=220,
                learning_rate=0.05,
                max_depth=4,
                min_samples_leaf=20,
                class_weight="balanced",
                random_state=RANDOM_STATE,
            ),
            False,
            "none",
        ),
    }


def build_estimator(clf, numeric_cols: list[str], scale_numeric: bool, resample: str):
    pre = build_preprocessor(numeric_cols, scale_numeric=scale_numeric)
    if resample == "smote":
        return ImbPipeline(
            [
                ("preprocess", pre),
                ("smote", SMOTE(random_state=RANDOM_STATE, k_neighbors=5)),
                ("model", clf),
            ]
        )
    return Pipeline([("preprocess", pre), ("model", clf)])


def compute_metrics(y_true: np.ndarray, probs: np.ndarray, threshold: float = 0.50) -> dict:
    preds = (probs >= threshold).astype(int)
    cm = confusion_matrix(y_true, preds).tolist()
    return {
        "accuracy": float(accuracy_score(y_true, preds)),
        "precision": float(precision_score(y_true, preds, zero_division=0)),
        "recall": float(recall_score(y_true, preds, zero_division=0)),
        "f1": float(f1_score(y_true, preds, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probs)),
        "pr_auc": float(average_precision_score(y_true, probs)),
        "brier": float(brier_score_loss(y_true, probs)),
        "confusion_matrix": cm,
        "threshold": float(threshold),
    }


def bootstrap_ci(y_true: np.ndarray, probs: np.ndarray, metric: str = "roc_auc") -> list[float]:
    rng = np.random.default_rng(RANDOM_STATE)
    n = len(y_true)
    vals = []
    for _ in range(BOOTSTRAP_N):
        idx = rng.integers(0, n, n)
        yt = y_true[idx]
        if yt.min() == yt.max():
            continue
        yp = probs[idx]
        if metric == "roc_auc":
            vals.append(roc_auc_score(yt, yp))
        elif metric == "pr_auc":
            vals.append(average_precision_score(yt, yp))
        elif metric == "f1":
            vals.append(f1_score(yt, (yp >= 0.50).astype(int), zero_division=0))
        elif metric == "brier":
            vals.append(brier_score_loss(yt, yp))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return [float(lo), float(hi)]


def holm_bonferroni(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, pvals[idx] * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj.tolist()


def run_statistical_tests(df: pd.DataFrame) -> dict:
    cat_cols = ORDINAL_COLS + BINARY_COLS + NOMINAL_COLS + ["PromotionDelayFlag", "WorkloadStressFlag"]
    cat_results = []
    for col in cat_cols:
        table = pd.crosstab(df[col], df[TARGET_COL])
        chi2, p, dof, _ = stats.chi2_contingency(table)
        n = table.values.sum()
        k = min(table.shape) - 1
        cramers_v = float(np.sqrt(chi2 / (n * max(k, 1))))
        cat_results.append(
            {
                "variable": col,
                "chi2": float(chi2),
                "dof": int(dof),
                "p_value": float(p),
                "cramers_v": cramers_v,
            }
        )
    adj_cat = holm_bonferroni([r["p_value"] for r in cat_results])
    for r, ap in zip(cat_results, adj_cat):
        r["p_holm"] = float(ap)
    cat_results.sort(key=lambda x: x["cramers_v"], reverse=True)

    num_cols = [
        "MonthlyIncome",
        "TotalWorkingYears",
        "YearsAtCompany",
        "YearsInCurrentRole",
        "YearsWithCurrManager",
        "Age",
        "JobLevel",
        "StockOptionLevel",
        "IncomeToExperience",
        "EngagementComposite",
        "DistanceFromHome",
        "JobSatisfaction",
        "EnvironmentSatisfaction",
        "JobInvolvement",
        "WorkLifeBalance",
        "YearsSinceLastPromotion",
        "PromotionDelayRatio",
        "NumCompaniesWorked",
        "TrainingTimesLastYear",
        "DailyRate",
        "HourlyRate",
        "MonthlyRate",
        "PercentSalaryHike",
    ]
    num_results = []
    left = df[df[TARGET_COL] == 1]
    stayed = df[df[TARGET_COL] == 0]
    for col in num_cols:
        a = left[col].to_numpy(dtype=float)
        b = stayed[col].to_numpy(dtype=float)
        t_stat, t_p = stats.ttest_ind(a, b, equal_var=False)
        u_stat, u_p = stats.mannwhitneyu(a, b, alternative="two-sided")
        pooled_sd = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
        cohens_d = float((a.mean() - b.mean()) / pooled_sd) if pooled_sd > 0 else 0.0
        num_results.append(
            {
                "variable": col,
                "mean_left": float(a.mean()),
                "mean_stayed": float(b.mean()),
                "welch_t": float(t_stat),
                "welch_p": float(t_p),
                "mann_whitney_u": float(u_stat),
                "mann_whitney_p": float(u_p),
                "cohens_d": cohens_d,
            }
        )
    adj_num = holm_bonferroni([r["welch_p"] for r in num_results])
    for r, ap in zip(num_results, adj_num):
        r["p_holm"] = float(ap)
    num_results.sort(key=lambda x: abs(x["cohens_d"]), reverse=True)
    return {"categorical_tests": cat_results, "numeric_tests": num_results}


def build_group_breakdown(df: pd.DataFrame, group_col: str) -> list[dict]:
    rows = []
    for key, g in df.groupby(group_col, observed=False):
        n = int(len(g))
        k = int(g[TARGET_COL].sum())
        lo, hi = wilson_ci(k, n)
        rows.append(
            {
                group_col: str(key),
                "count": n,
                "attrition_count": k,
                "attrition_rate": float(k / n),
                "ci_low": lo,
                "ci_high": hi,
            }
        )
    rows.sort(key=lambda x: x["attrition_rate"], reverse=True)
    return rows


def compute_local_contributions(pipeline, X: pd.DataFrame, baseline_row: pd.DataFrame, feature_cols: list[str]) -> np.ndarray:
    actual_probs = pipeline.predict_proba(X[feature_cols])[:, 1]
    base_probs_matrix = np.zeros((len(X), len(feature_cols)), dtype=float)
    for j, col in enumerate(feature_cols):
        perturbed = X[feature_cols].copy()
        perturbed[col] = baseline_row[col].iloc[0]
        probs_without = pipeline.predict_proba(perturbed)[:, 1]
        base_probs_matrix[:, j] = actual_probs - probs_without
    return base_probs_matrix


def format_reason_label(feature: str, val) -> str:
    if feature == "OverTime":
        return f"OverTime={val}"
    if feature == "BusinessTravel":
        return f"Travel={str(val).replace('_', ' ')}"
    if feature == "MaritalStatus":
        return f"Marital={val}"
    if feature == "JobRole":
        return f"Role={val}"
    if feature == "Department":
        return f"Dept={val}"
    if feature == "MonthlyIncome":
        return f"Income=${int(round(float(val))):,}"
    if feature == "IncomeToExperience":
        return f"Income/Exp=${int(round(float(val))):,}"
    if feature == "JobSatisfaction":
        return f"JobSat={int(val)}/4"
    if feature == "EnvironmentSatisfaction":
        return f"EnvSat={int(val)}/4"
    if feature == "JobInvolvement":
        return f"Involvement={int(val)}/4"
    if feature == "RelationshipSatisfaction":
        return f"RelSat={int(val)}/4"
    if feature == "EngagementComposite":
        return f"Engagement={float(val):.2f}/4"
    if feature == "WorkLifeBalance":
        return f"WLB={int(val)}/4"
    if feature == "WorkloadStressFlag":
        return f"WorkloadStress={int(val)}"
    if feature == "StockOptionLevel":
        return f"StockOpt={int(val)}"
    if feature == "YearsAtCompany":
        return f"Tenure={int(val)}y"
    if feature == "YearsInCurrentRole":
        return f"RoleYrs={int(val)}y"
    if feature == "YearsWithCurrManager":
        return f"MgrYrs={int(val)}y"
    if feature == "YearsSinceLastPromotion":
        return f"SincePromo={int(val)}y"
    if feature == "PromotionDelayRatio":
        return f"PromoDelay={float(val):.2f}"
    if feature == "PromotionDelayFlag":
        return f"PromoFlag={int(val)}"
    if feature == "TotalWorkingYears":
        return f"TotalExp={int(val)}y"
    if feature == "DistanceFromHome":
        return f"Distance={int(val)}mi"
    if feature == "NumCompaniesWorked":
        return f"PriorCos={int(val)}"
    if feature == "TrainingTimesLastYear":
        return f"Training={int(val)}"
    if feature == "Age":
        return f"Age={int(val)}"
    if feature == "JobLevel":
        return f"Level={int(val)}"
    if feature == "EducationField":
        return f"Field={val}"
    if feature == "Education":
        return f"Edu={int(val)}"
    if feature == "Gender":
        return f"Gender={val}"
    return f"{feature}={val}"


def run_ablation_and_stability(df: pd.DataFrame) -> tuple[list[dict], dict]:
    y = df[TARGET_COL].to_numpy()
    raw_num, cat_cols = get_feature_columns(include_engineered=False, drop_rates=False)
    eng_num, _ = get_feature_columns(include_engineered=True, drop_rates=False)
    clean_num, _ = get_feature_columns(include_engineered=True, drop_rates=True)

    specs = [
        ("Raw Baseline (30 cols)", raw_num, raw_num + cat_cols),
        ("Raw + Engineered (35 cols)", eng_num, eng_num + cat_cols),
        ("No Rate Fields (32 cols)", clean_num, clean_num + cat_cols),
    ]

    top_compact_num = [
        "MonthlyIncome",
        "TotalWorkingYears",
        "YearsAtCompany",
        "Age",
        "DistanceFromHome",
        "NumCompaniesWorked",
        "StockOptionLevel",
        "EngagementComposite",
        "WorkloadStressFlag",
        "PromotionDelayRatio",
    ]
    top_compact_cat = ["OverTime", "BusinessTravel", "MaritalStatus", "JobRole"]
    specs.append(("Compact Core (14 cols)", top_compact_num, top_compact_num + top_compact_cat))

    ablation_summary = []
    seed_distributions = {}
    for label, num_cols, all_cols in specs:
        rocs, prs, f1s, briers = [], [], [], []
        for seed in range(RESAMPLE_SEEDS):
            X_tr, X_te, y_tr, y_te = train_test_split(
                df[all_cols], y, test_size=TEST_SIZE, stratify=y, random_state=100 + seed
            )
            cat_subset = [c for c in all_cols if c not in num_cols]
            transformers = [("num", StandardScaler(), num_cols)]
            if "BusinessTravel" in cat_subset:
                transformers.append(
                    (
                        "ord",
                        OrdinalEncoder(
                            categories=[["Non-Travel", "Travel_Rarely", "Travel_Frequently"]],
                            handle_unknown="use_encoded_value",
                            unknown_value=-1,
                        ),
                        ["BusinessTravel"],
                    )
                )
            bin_sub = [c for c in BINARY_COLS if c in cat_subset]
            if bin_sub:
                cats = [["Female", "Male"] if c == "Gender" else ["No", "Yes"] for c in bin_sub]
                transformers.append(
                    (
                        "bin",
                        OrdinalEncoder(categories=cats, handle_unknown="use_encoded_value", unknown_value=-1),
                        bin_sub,
                    )
                )
            nom_sub = [c for c in NOMINAL_COLS if c in cat_subset]
            if nom_sub:
                transformers.append(
                    ("nom", OneHotEncoder(handle_unknown="ignore", sparse_output=False), nom_sub)
                )
            pre = ColumnTransformer(transformers=transformers, remainder="drop")
            pipe = Pipeline(
                [
                    ("preprocess", pre),
                    (
                        "model",
                        LogisticRegression(max_iter=2000, C=0.5, random_state=RANDOM_STATE),
                    ),
                ]
            )
            pipe.fit(X_tr, y_tr)
            p_te = pipe.predict_proba(X_te)[:, 1]
            rocs.append(float(roc_auc_score(y_te, p_te)))
            prs.append(float(average_precision_score(y_te, p_te)))
            f1s.append(float(f1_score(y_te, (p_te >= 0.50).astype(int), zero_division=0)))
            briers.append(float(brier_score_loss(y_te, p_te)))

        seed_distributions[label] = rocs
        q25, q50, q75 = np.percentile(rocs, [25, 50, 75])
        ablation_summary.append(
            {
                "spec": label,
                "num_raw_cols": int(len(all_cols)),
                "roc_auc_median": float(q50),
                "roc_auc_q25": float(q25),
                "roc_auc_q75": float(q75),
                "pr_auc_median": float(np.median(prs)),
                "f1_median": float(np.median(f1s)),
                "brier_median": float(np.median(briers)),
            }
        )
    return ablation_summary, seed_distributions


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    raw_df = load_raw_data()
    audit = audit_dataset(raw_df)
    df = engineer_features(raw_df)

    stat_tests = run_statistical_tests(df)
    eda_summary = {
        "audit": audit,
        "by_department": build_group_breakdown(df, "Department"),
        "by_job_role": build_group_breakdown(df, "JobRole"),
        "by_overtime": build_group_breakdown(df, "OverTime"),
        "by_business_travel": build_group_breakdown(df, "BusinessTravel"),
        "by_marital_status": build_group_breakdown(df, "MaritalStatus"),
        "by_stock_option": build_group_breakdown(df, "StockOptionLevel"),
        "overtime_travel": [
            {
                "OverTime": str(ot),
                "BusinessTravel": str(bt),
                "count": int(len(g)),
                "attrition_count": int(g[TARGET_COL].sum()),
                "attrition_rate": float(g[TARGET_COL].mean()),
            }
            for (ot, bt), g in df.groupby(["OverTime", "BusinessTravel"])
        ],
        "statistical_tests": stat_tests,
    }

    numeric_cols, categorical_cols = get_feature_columns(include_engineered=True, drop_rates=False)
    feature_cols = numeric_cols + categorical_cols

    X = df[feature_cols].copy()
    y = df[TARGET_COL].to_numpy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    model_specs = make_model_specs()
    model_results = []
    roc_curves_data = {}
    fitted_estimators = {}

    for name, (clf, scale_num, resample) in model_specs.items():
        pipe = build_estimator(clf, numeric_cols, scale_num, resample)
        oof_probs = cross_val_predict(pipe, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
        cv_metrics = compute_metrics(y_train, oof_probs, threshold=0.50)

        pipe.fit(X_train, y_train)
        test_probs = pipe.predict_proba(X_test)[:, 1]
        test_metrics = compute_metrics(y_test, test_probs, threshold=0.50)
        roc_ci = bootstrap_ci(y_test, test_probs, "roc_auc")
        pr_ci = bootstrap_ci(y_test, test_probs, "pr_auc")
        f1_ci = bootstrap_ci(y_test, test_probs, "f1")

        fitted_estimators[name] = (pipe, scale_num, resample)
        roc_curves_data[name] = {
            "y_test": y_test.tolist(),
            "probs": [float(p) for p in test_probs],
        }
        model_results.append(
            {
                "model": name,
                "cv_roc_auc": cv_metrics["roc_auc"],
                "cv_pr_auc": cv_metrics["pr_auc"],
                "cv_f1": cv_metrics["f1"],
                "cv_brier": cv_metrics["brier"],
                "test_accuracy": test_metrics["accuracy"],
                "test_precision": test_metrics["precision"],
                "test_recall": test_metrics["recall"],
                "test_f1": test_metrics["f1"],
                "test_f1_ci": f1_ci,
                "test_roc_auc": test_metrics["roc_auc"],
                "test_roc_auc_ci": roc_ci,
                "test_pr_auc": test_metrics["pr_auc"],
                "test_pr_auc_ci": pr_ci,
                "test_brier": test_metrics["brier"],
                "test_cm": test_metrics["confusion_matrix"],
            }
        )

    best_entry = max(model_results, key=lambda r: (r["cv_roc_auc"], -r["cv_brier"]))
    best_name = best_entry["model"]
    best_pipe_uncal, best_scale, best_resample = fitted_estimators[best_name]

    base_clf_clone = make_model_specs()[best_name][0]
    cal_estimator = CalibratedClassifierCV(
        estimator=build_estimator(base_clf_clone, numeric_cols, best_scale, best_resample),
        method="sigmoid",
        cv=cv,
    )
    cal_estimator.fit(X_train, y_train)
    uncal_test_probs = best_pipe_uncal.predict_proba(X_test)[:, 1]
    cal_test_probs = cal_estimator.predict_proba(X_test)[:, 1]

    uncal_brier = float(brier_score_loss(y_test, uncal_test_probs))
    cal_brier = float(brier_score_loss(y_test, cal_test_probs))

    use_calibrated = cal_brier <= uncal_brier
    final_test_probs = cal_test_probs if use_calibrated else uncal_test_probs

    final_metrics_05 = compute_metrics(y_test, final_test_probs, threshold=0.50)
    final_metrics_03 = compute_metrics(y_test, final_test_probs, threshold=LOW_THRESHOLD)

    tier_oof = np.zeros(len(df), dtype=float)
    for tr_idx, va_idx in cv.split(X, y):
        clf_fold = make_model_specs()[best_name][0]
        pipe_fold = build_estimator(clf_fold, numeric_cols, best_scale, best_resample)
        if use_calibrated:
            inner_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
            fold_model = CalibratedClassifierCV(estimator=pipe_fold, method="sigmoid", cv=inner_cv)
        else:
            fold_model = pipe_fold
        fold_model.fit(X.iloc[tr_idx], y[tr_idx])
        tier_oof[va_idx] = fold_model.predict_proba(X.iloc[va_idx])[:, 1]

    clf_full = make_model_specs()[best_name][0]
    base_full_pipe = build_estimator(clf_full, numeric_cols, best_scale, best_resample)
    base_full_pipe.fit(X, y)
    if use_calibrated:
        full_model = CalibratedClassifierCV(
            estimator=build_estimator(make_model_specs()[best_name][0], numeric_cols, best_scale, best_resample),
            method="sigmoid",
            cv=cv,
        )
        full_model.fit(X, y)
    else:
        full_model = base_full_pipe

    perm = permutation_importance(
        cal_estimator if use_calibrated else best_pipe_uncal,
        X_test,
        y_test,
        scoring="roc_auc",
        n_repeats=25,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    importance_rows = [
        {
            "feature": col,
            "mean": float(perm.importances_mean[i]),
            "std": float(perm.importances_std[i]),
        }
        for i, col in enumerate(feature_cols)
    ]
    importance_rows.sort(key=lambda x: x["mean"], reverse=True)

    baseline_values = {}
    for col in feature_cols:
        if col in numeric_cols:
            baseline_values[col] = float(df[col].median())
        else:
            baseline_values[col] = str(df[col].mode().iloc[0])
    baseline_row = pd.DataFrame([baseline_values])

    contrib_matrix = compute_local_contributions(full_model, X, baseline_row, feature_cols)
    top_risk_reasons = []
    top_protect_reasons = []
    for i in range(len(df)):
        row_contrib = contrib_matrix[i]
        pos_idx = np.argsort(row_contrib)[::-1]
        neg_idx = np.argsort(row_contrib)
        risk_items = [
            f"{format_reason_label(feature_cols[j], X.iloc[i][feature_cols[j]])} (+{row_contrib[j]*100:.1f}pp)"
            for j in pos_idx
            if row_contrib[j] > 0.005
        ][:3]
        prot_items = [
            f"{format_reason_label(feature_cols[j], X.iloc[i][feature_cols[j]])} ({row_contrib[j]*100:.1f}pp)"
            for j in neg_idx
            if row_contrib[j] < -0.005
        ][:3]
        top_risk_reasons.append("; ".join(risk_items) if risk_items else "No elevated risk drivers")
        top_protect_reasons.append("; ".join(prot_items) if prot_items else "Baseline profile")

    scored_df = df.copy()
    scored_df["AttritionProbability"] = np.round(tier_oof, 4)
    scored_df["RiskScore"] = np.round(tier_oof * 100.0, 1)
    scored_df["RiskCategory"] = [
        assign_risk_tier(p, LOW_THRESHOLD, HIGH_THRESHOLD) for p in tier_oof
    ]
    scored_df["TopRiskFactors"] = top_risk_reasons
    scored_df["TopProtectiveFactors"] = top_protect_reasons

    tier_validation = []
    for tier in ["Low Risk", "Medium Risk", "High Risk"]:
        sub = scored_df[scored_df["RiskCategory"] == tier]
        n = int(len(sub))
        k = int(sub[TARGET_COL].sum())
        lo, hi = wilson_ci(k, n)
        tier_validation.append(
            {
                "tier": tier,
                "count": n,
                "share": float(n / len(scored_df)),
                "attrition_count": k,
                "empirical_attrition_rate": float(k / n) if n > 0 else 0.0,
                "ci_low": lo,
                "ci_high": hi,
                "mean_predicted_prob": float(sub["AttritionProbability"].mean()) if n > 0 else 0.0,
            }
        )

    ablation_summary, seed_distributions = run_ablation_and_stability(df)

    scored_df.to_csv(DATA_DIR / "employee_attrition_scored.csv", index=False)
    with open(EDA_SUMMARY_PATH, "w", encoding="utf-8") as f:
        json.dump(eda_summary, f, indent=2)

    bundle = {
        "model": full_model,
        "model_name": best_name,
        "calibrated": use_calibrated,
        "feature_cols": feature_cols,
        "numeric_cols": numeric_cols,
        "categorical_cols": categorical_cols,
        "baseline_row": baseline_row,
        "low_threshold": LOW_THRESHOLD,
        "high_threshold": HIGH_THRESHOLD,
        "importance": importance_rows,
        "dept_role_options": sorted(df["Department"].unique().tolist()),
    }
    joblib.dump(bundle, MODEL_BUNDLE_PATH)

    metrics_payload = {
        "versions": {
            "python": platform.python_version(),
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "sklearn": sklearn.__version__,
            "imblearn": imblearn.__version__,
            "statsmodels": statsmodels.__version__,
            "matplotlib": matplotlib.__version__,
            "plotly": plotly.__version__,
            "streamlit": streamlit.__version__,
        },
        "split": {
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "train_attrition": int(y_train.sum()),
            "test_attrition": int(y_test.sum()),
            "test_size": TEST_SIZE,
            "random_state": RANDOM_STATE,
        },
        "model_comparison": model_results,
        "selected_model": {
            "name": best_name,
            "calibrated": use_calibrated,
            "uncalibrated_test_brier": uncal_brier,
            "calibrated_test_brier": cal_brier,
            "test_metrics_t05": final_metrics_05,
            "test_metrics_t03": final_metrics_03,
            "test_roc_auc_ci": bootstrap_ci(y_test, final_test_probs, "roc_auc"),
            "test_pr_auc_ci": bootstrap_ci(y_test, final_test_probs, "pr_auc"),
            "test_brier_ci": bootstrap_ci(y_test, final_test_probs, "brier"),
            "oof_roc_auc": float(roc_auc_score(y, tier_oof)),
            "oof_pr_auc": float(average_precision_score(y, tier_oof)),
            "oof_brier": float(brier_score_loss(y, tier_oof)),
        },
        "roc_curves": roc_curves_data,
        "calibration_comparison": {
            "y_test": y_test.tolist(),
            "uncalibrated_probs": [float(p) for p in uncal_test_probs],
            "calibrated_probs": [float(p) for p in cal_test_probs],
        },
        "tier_validation": tier_validation,
        "permutation_importance": importance_rows,
        "ablation_summary": ablation_summary,
        "ablation_seeds": seed_distributions,
    }
    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    print(f"Selected model: {best_name} | calibrated={use_calibrated}")
    print(
        f"Test ROC-AUC={final_metrics_05['roc_auc']:.4f} | "
        f"PR-AUC={final_metrics_05['pr_auc']:.4f} | "
        f"Brier={final_metrics_05['brier']:.4f} (uncal={uncal_brier:.4f}, cal={cal_brier:.4f})"
    )
    print(f"OOF ROC-AUC={metrics_payload['selected_model']['oof_roc_auc']:.4f}")
    for tv in tier_validation:
        print(
            f"  {tv['tier']:11s}: n={tv['count']:4d} ({tv['share']*100:5.1f}%) | "
            f"actual={tv['empirical_attrition_rate']*100:5.1f}% "
            f"[{tv['ci_low']*100:.1f}%, {tv['ci_high']*100:.1f}%] | "
            f"pred={tv['mean_predicted_prob']*100:5.1f}%"
        )
    print("Top 8 permutation importance features:")
    for item in importance_rows[:8]:
        print(f"  {item['feature']:25s}: {item['mean']:.4f} ± {item['std']:.4f}")


if __name__ == "__main__":
    main()
