import json
import base64
from pathlib import Path

from src.data_pipeline import (
    EDA_SUMMARY_PATH,
    FIGURES_DIR,
    METRICS_PATH,
    REPORTS_DIR,
)

HTML_PATH = REPORTS_DIR / "research_paper.html"
EXEC_SUMMARY_PATH = REPORTS_DIR / "Executive_Summary.md"


def img_data_uri(path: Path) -> str:
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def fmt_p(p: float) -> str:
    if p < 0.0001:
        return "&lt; 0.0001"
    return f"{p:.4f}"


def fmt_p_md(p: float) -> str:
    if p < 0.0001:
        return "< 0.0001"
    return f"{p:.4f}"


def build_html(eda: dict, metrics: dict) -> str:
    audit = eda["audit"]
    sel = metrics["selected_model"]
    t05 = sel["test_metrics_t05"]
    t03 = sel["test_metrics_t03"]
    tiers = {t["tier"]: t for t in metrics["tier_validation"]}
    low_t = tiers["Low Risk"]
    med_t = tiers["Medium Risk"]
    high_t = tiers["High Risk"]
    ot_map = {r["OverTime"]: r for r in eda["by_overtime"]}
    ot_yes = ot_map["Yes"]
    ot_no = ot_map["No"]
    roles_sorted = sorted(eda["by_job_role"], key=lambda r: r["attrition_rate"], reverse=True)
    top_role = roles_sorted[0]
    bot_role = roles_sorted[-1]
    dept_map = {r["Department"]: r for r in eda["by_department"]}

    comp_rows = []
    for r in sorted(metrics["model_comparison"], key=lambda x: x["cv_roc_auc"], reverse=True):
        short_name = r["model"].replace(" (Baseline)", " (Base)")
        comp_rows.append(
            f"<tr><td>{short_name}</td>"
            f"<td>{r['cv_roc_auc']:.3f}</td>"
            f"<td>{r['test_roc_auc']:.3f} [{r['test_roc_auc_ci'][0]:.3f}, {r['test_roc_auc_ci'][1]:.3f}]</td>"
            f"<td>{r['test_pr_auc']:.3f}</td>"
            f"<td>{r['test_precision']:.3f}</td>"
            f"<td>{r['test_recall']:.3f}</td>"
            f"<td>{r['test_f1']:.3f}</td>"
            f"<td>{r['test_brier']:.3f}</td></tr>"
        )

    num_test_rows = []
    for r in eda["statistical_tests"]["numeric_tests"][:9]:
        num_test_rows.append(
            f"<tr><td>{r['variable']}</td>"
            f"<td>{r['mean_stayed']:,.2f}</td>"
            f"<td>{r['mean_left']:,.2f}</td>"
            f"<td>t = {r['welch_t']:.2f}</td>"
            f"<td>{fmt_p(r['p_holm'])}</td>"
            f"<td>{r['cohens_d']:+.2f}</td></tr>"
        )

    cat_test_rows = []
    for r in eda["statistical_tests"]["categorical_tests"]:
        cat_test_rows.append(
            f"<tr><td>{r['variable']}</td>"
            f"<td>{r['chi2']:.2f}</td>"
            f"<td>{r['dof']}</td>"
            f"<td>{fmt_p(r['p_holm'])}</td>"
            f"<td>{r['cramers_v']:.3f}</td></tr>"
        )

    tier_rows = []
    for t in metrics["tier_validation"]:
        band = "&lt; 30%" if t["tier"] == "Low Risk" else "30–60%" if t["tier"] == "Medium Risk" else "&gt; 60%"
        tier_rows.append(
            f"<tr><td>{t['tier']} ({band})</td>"
            f"<td>{t['count']:,} ({t['share']*100:.1f}%)</td>"
            f"<td>{t['attrition_count']}</td>"
            f"<td>{t['mean_predicted_prob']*100:.1f}%</td>"
            f"<td>{t['empirical_attrition_rate']*100:.1f}%</td>"
            f"<td>[{t['ci_low']*100:.1f}%, {t['ci_high']*100:.1f}%]</td></tr>"
        )

    abl_rows = []
    for r in metrics["ablation_summary"]:
        abl_rows.append(
            f"<tr><td>{r['spec']}</td>"
            f"<td>{r['num_raw_cols']}</td>"
            f"<td>{r['roc_auc_median']:.3f} ({r['roc_auc_q25']:.3f}–{r['roc_auc_q75']:.3f})</td>"
            f"<td>{r['pr_auc_median']:.3f}</td>"
            f"<td>{r['f1_median']:.3f}</td>"
            f"<td>{r['brier_median']:.3f}</td></tr>"
        )

    abl_raw = metrics["ablation_summary"][0]
    abl_eng = metrics["ablation_summary"][1]
    abl_norate = metrics["ablation_summary"][2]
    abl_compact = metrics["ablation_summary"][3]
    top_imp = metrics["permutation_importance"][:5]
    top_imp_text = ", ".join([f"<code>{i['feature']}</code> ({i['mean']:.3f})" for i in top_imp])
    ot_cat = next(r for r in eda["statistical_tests"]["categorical_tests"] if r["variable"] == "OverTime")
    role_cat = next(r for r in eda["statistical_tests"]["categorical_tests"] if r["variable"] == "JobRole")
    stock_num = next(r for r in eda["statistical_tests"]["numeric_tests"] if r["variable"] == "StockOptionLevel")
    income_num = next(r for r in eda["statistical_tests"]["numeric_tests"] if r["variable"] == "MonthlyIncome")
    ws_cat = next(r for r in eda["statistical_tests"]["categorical_tests"] if r["variable"] == "WorkloadStressFlag")
    sel_comp = next(r for r in metrics["model_comparison"] if r["model"] == sel["name"])
    v = metrics["versions"]

    fig1 = img_data_uri(FIGURES_DIR / "fig1_attrition_overview.png")
    fig2 = img_data_uri(FIGURES_DIR / "fig2_model_comparison.png")
    fig3 = img_data_uri(FIGURES_DIR / "fig3_calibration_thresholds.png")
    fig4 = img_data_uri(FIGURES_DIR / "fig4_feature_ablation_stability.png")
    fig5 = img_data_uri(FIGURES_DIR / "fig5_feature_drivers_heatmap.png")

    cal_label = "sigmoid-calibrated" if sel["calibrated"] else "uncalibrated"
    split = metrics["split"]
    cm = t05["confusion_matrix"]
    cm03 = t03["confusion_matrix"]

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Calibrated Machine Learning for Employee Attrition Risk Scoring</title>
<style>
  @page {{
    size: letter;
    margin: 0.60in 0.72in 0.66in 0.72in;
    @bottom-right {{
      content: "Aryan Desai · " counter(page);
      font-family: Georgia, "Times New Roman", serif;
      font-size: 8.8pt;
      color: #333333;
    }}
  }}
  * {{ box-sizing: border-box; }}
  body {{
    font-family: Georgia, "Times New Roman", serif;
    font-size: 9.05pt;
    line-height: 1.40;
    color: #111111;
    margin: 0;
    padding: 0;
  }}
  .title {{
    font-family: -apple-system, "Helvetica Neue", Arial, sans-serif;
    font-size: 20.5pt;
    font-weight: 700;
    line-height: 1.15;
    letter-spacing: -0.02em;
    margin: 0 0 6pt 0;
    color: #000000;
  }}
  .subtitle {{
    font-family: Georgia, "Times New Roman", serif;
    font-style: italic;
    font-size: 10.6pt;
    color: #333333;
    margin: 0 0 7pt 0;
  }}
  .meta {{
    font-family: -apple-system, "Helvetica Neue", Arial, sans-serif;
    font-size: 8.1pt;
    color: #555555;
    margin: 0 0 9pt 0;
  }}
  .rule-heavy {{
    border: none;
    border-top: 1.1pt solid #111111;
    margin: 0 0 11pt 0;
  }}
  .rule-thin {{
    border: none;
    border-top: 0.8pt solid #111111;
    margin: 9pt 0;
  }}
  h1 {{
    font-family: -apple-system, "Helvetica Neue", Arial, sans-serif;
    font-size: 10.8pt;
    font-weight: 700;
    margin: 13pt 0 5pt 0;
    color: #000000;
    page-break-after: avoid;
  }}
  h2 {{
    font-family: -apple-system, "Helvetica Neue", Arial, sans-serif;
    font-size: 9.2pt;
    font-weight: 700;
    margin: 9pt 0 4pt 0;
    color: #111111;
    page-break-after: avoid;
  }}
  .abstract-heading {{
    font-family: -apple-system, "Helvetica Neue", Arial, sans-serif;
    font-size: 9.4pt;
    font-weight: 700;
    margin: 2pt 0 4pt 0;
  }}
  p {{
    margin: 0 0 6.5pt 0;
    text-align: justify;
    hyphens: auto;
  }}
  .keywords {{
    font-size: 8.6pt;
    margin: 5pt 0 8pt 0;
    text-align: left;
  }}
  .kpi-strip {{
    display: grid;
    grid-template-columns: repeat(5, 1fr);
    gap: 8pt;
    border-top: 0.9pt solid #111111;
    border-bottom: 0.9pt solid #111111;
    padding: 7pt 0;
    margin: 9pt 0 11pt 0;
    font-family: -apple-system, "Helvetica Neue", Arial, sans-serif;
  }}
  .kpi-val {{
    font-size: 11.2pt;
    font-weight: 700;
    color: #000000;
    line-height: 1.2;
  }}
  .kpi-lbl {{
    font-size: 7.5pt;
    color: #444444;
    margin-top: 2pt;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    margin: 6pt 0 8pt 0;
    font-family: -apple-system, "Helvetica Neue", Arial, sans-serif;
    font-size: 7.6pt;
    page-break-inside: avoid;
  }}
  .table-caption {{
    font-family: Georgia, "Times New Roman", serif;
    font-size: 8.3pt;
    color: #222222;
    margin: 8pt 0 3pt 0;
    text-align: left;
    page-break-after: avoid;
  }}
  thead tr {{
    border-top: 1.0pt solid #111111;
    border-bottom: 0.7pt solid #111111;
  }}
  th {{
    font-weight: 700;
    text-align: left;
    padding: 3.8pt 4.5pt;
    color: #111111;
  }}
  td {{
    padding: 3.4pt 4.5pt;
    border-bottom: 0.35pt solid #d9d9d9;
    color: #111111;
  }}
  tbody tr:nth-child(even) td {{
    background-color: #f7f7f7;
  }}
  tbody tr:last-child td {{
    border-bottom: 1.0pt solid #111111;
  }}
  .num-table th:not(:first-child),
  .num-table td:not(:first-child) {{
    text-align: right;
  }}
  .fig-block {{
    margin: 8pt 0 9pt 0;
    page-break-inside: avoid;
  }}
  .fig-block img {{
    width: 100%;
    height: auto;
    display: block;
  }}
  .fig-caption {{
    font-family: Georgia, "Times New Roman", serif;
    font-size: 8.1pt;
    line-height: 1.35;
    color: #222222;
    margin-top: 3pt;
    text-align: left;
  }}
  code {{
    font-family: "SF Mono", Menlo, Consolas, monospace;
    font-size: 7.9pt;
    color: #111111;
  }}
  .refs p {{
    font-size: 8.1pt;
    line-height: 1.36;
    margin: 0 0 4.2pt 0;
    padding-left: 16pt;
    text-indent: -16pt;
    text-align: left;
  }}
  .page-break {{ page-break-before: always; }}
</style>
</head>
<body>

<div class="title">Calibrated Machine Learning for Employee Attrition Risk Scoring</div>
<div class="subtitle">A hypothesis-testing, feature-ablation, and calibration audit of {audit['rows']:,} Palo Alto Networks employee records</div>
<div class="meta">Aryan Desai &nbsp;|&nbsp; Data Science Project (Palo Alto Networks Workforce Analytics) &nbsp;|&nbsp; December 2026</div>
<hr class="rule-heavy">

<div class="abstract-heading">Abstract</div>
<p>We evaluate whether supervised machine learning models produce accurate, well-calibrated, and explainable employee-level attrition risk scores for proactive retention planning. Auditing {audit['rows']:,} employee records across {audit['feature_columns']} input features (zero missing cells, zero duplicates, {audit['attrition_count']} departures at {audit['attrition_rate']*100:.1f}% prevalence), we construct five domain-engineered indicators, enforce leakage-free stratified splits with SMOTE and class weighting fitted exclusively inside training folds, and benchmark seven model–resampling specifications alongside 30-seed feature ablation. Formal hypothesis tests confirm strong univariate separation led by overtime (χ² = {ot_cat['chi2']:.2f}, Cramér’s V = {ot_cat['cramers_v']:.3f}, Holm p {fmt_p(ot_cat['p_holm'])}), job role (χ² = {role_cat['chi2']:.2f}, V = {role_cat['cramers_v']:.3f}, p {fmt_p(role_cat['p_holm'])}), engineered workload stress (V = {ws_cat['cramers_v']:.3f}, p {fmt_p(ws_cat['p_holm'])}), and monthly income (Welch t = {income_num['welch_t']:.2f}, d = {income_num['cohens_d']:+.2f}, p {fmt_p(income_num['p_holm'])}). Selected by 5-fold cross-validation, {sel['name']} ({cal_label}) achieves holdout ROC–AUC = {t05['roc_auc']:.3f} (95% CI [{sel['test_roc_auc_ci'][0]:.3f}, {sel['test_roc_auc_ci'][1]:.3f}]), PR–AUC = {t05['pr_auc']:.3f} (vs. {audit['attrition_rate']:.3f} baseline), Brier score = {t05['brier']:.3f}, and out-of-fold ROC–AUC = {sel['oof_roc_auc']:.3f}. Lowering the decision threshold from 0.50 to 0.30 lifts attrition recall from {t05['recall']*100:.1f}% to {t03['recall']*100:.1f}%. Out-of-fold risk tiers validate monotonically: Low Risk (&lt;30%, n = {low_t['count']:,}) exhibits {low_t['empirical_attrition_rate']*100:.1f}% observed attrition, Medium Risk (30–60%, n = {med_t['count']}) exhibits {med_t['empirical_attrition_rate']*100:.1f}%, and High Risk (&gt;60%, n = {high_t['count']}) exhibits {high_t['empirical_attrition_rate']*100:.1f}%. Thus calibrated linear-and-engineered risk scoring enables defensible, employee-level retention triage rather than reactive exit management.</p>

<div class="keywords"><strong>Keywords:</strong> employee attrition, risk scoring, probability calibration, SMOTE, permutation importance, feature ablation, HR analytics, explainable AI</div>

<div class="kpi-strip">
  <div><div class="kpi-val">{audit['rows']:,}</div><div class="kpi-lbl">Employee records</div></div>
  <div><div class="kpi-val">{audit['attrition_rate']*100:.1f}% ({audit['attrition_count']})</div><div class="kpi-lbl">Observed attrition</div></div>
  <div><div class="kpi-val">{t05['roc_auc']:.3f}</div><div class="kpi-lbl">Holdout ROC–AUC</div></div>
  <div><div class="kpi-val">{t05['pr_auc']:.3f}</div><div class="kpi-lbl">Holdout PR–AUC</div></div>
  <div><div class="kpi-val">{high_t['empirical_attrition_rate']*100:.1f}%</div><div class="kpi-lbl">High-risk tier actual rate</div></div>
</div>

<h1>1. Research Questions and Study Scope</h1>
<p>Enterprise human-resources dashboards routinely track historical turnover by quarter and department, yet retrospective reporting cannot answer the operational question facing talent leaders at Palo Alto Networks: <em>which specific employees face elevated near-term departure risk, and why?</em> Unanticipated resignations among high-performing or business-critical staff force reactive counter-offers that rarely alter root causes such as sustained overtime, stalled progression, or pay–experience misalignment. Replacing retrospective reporting with predictive risk scoring requires more than maximizing raw classification accuracy on an imbalanced table: probabilities must remain calibrated to operational cutoffs (&lt;30%, 30–60%, &gt;60%), preprocessing must avoid leakage across evaluation splits, and model drivers must translate into transparent, employee-level reason codes.</p>
<p>This study answers four empirical questions on the supplied workforce dataset [1]: (1) Do data-quality anomalies, constant columns, or logical tenure contradictions compromise downstream modeling? (2) Which demographic, compensation, engagement, and workload features exhibit statistically significant attrition separation after multiple-testing correction? (3) Across baseline linear, bagged tree, and boosted tree architectures under class-weighting and SMOTE pipelines, which specification delivers the strongest discrimination and probability calibration? (4) How strongly do risk tiers, predictive accuracy, and resampling stability depend on feature engineering versus dropping redundant administrative pay metrics?</p>

<h1>2. Data Audit, Feature Engineering, and Methodology</h1>

<h2>2.1 Relational Integrity, Schema, and Forensic Data Audit</h2>
<p>The analytical dataset comprises <code>{audit['rows']:,}</code> unique employee records and <code>{audit['raw_columns']}</code> raw fields (<code>{audit['feature_columns']}</code> predictors plus binary target <code>Attrition</code>, coded 0 = stayed, 1 = left). Automated integrity checks confirm zero missing cells, zero duplicate rows, zero constant columns, and zero logical tenure contradictions across four pairwise bounds (<code>YearsAtCompany &le; TotalWorkingYears</code>, <code>YearsInCurrentRole &le; YearsAtCompany</code>, <code>YearsSinceLastPromotion &le; YearsAtCompany</code>, and <code>YearsWithCurrManager &le; YearsAtCompany</code>). Administrative identifiers (such as employee numbers) are absent from the raw extract; deterministic identifiers (<code>EMP-0001</code>–<code>EMP-1470</code>) are assigned exclusively for dashboard selection and excluded from modeling. Overall class prevalence is imbalanced at {audit['stayed_count']:,} retained employees (83.9%) versus {audit['attrition_count']} departures ({audit['attrition_rate']*100:.1f}%), making Accuracy alone an uninformative benchmark.</p>

<h2>2.2 Feature Engineering, Algorithms, Calibration, and Statistical Tests</h2>
<p>Prior to modeling, five domain-informed features are engineered from raw HR attributes: <code>IncomeToExperience</code> = <code>MonthlyIncome / (TotalWorkingYears + 1)</code>; <code>PromotionDelayRatio</code> = <code>YearsSinceLastPromotion / (YearsAtCompany + 1)</code>; <code>PromotionDelayFlag</code> = 1 when both <code>YearsSinceLastPromotion &ge; 3</code> and <code>YearsAtCompany &ge; 3</code>; <code>EngagementComposite</code> = mean of <code>JobSatisfaction</code>, <code>EnvironmentSatisfaction</code>, <code>JobInvolvement</code>, and <code>RelationshipSatisfaction</code>; and <code>WorkloadStressFlag</code> = 1 when <code>OverTime = Yes</code> coincides with either poor work–life balance (<code>WorkLifeBalance &le; 2</code>) or frequent travel (<code>BusinessTravel = Travel_Frequently</code>).</p>
<p>To prevent data leakage, the cohort is partitioned via an 80/20 stratified holdout split (train n = {split['train_rows']:,}, {split['train_attrition']} departures; test n = {split['test_rows']}, {split['test_attrition']} departures; seed = {split['random_state']}) before fitting any encoders, scalers, or resamplers. Nominal categoricals (<code>Department</code>, <code>EducationField</code>, <code>JobRole</code>, <code>MaritalStatus</code>) use one-hot encoding; <code>BusinessTravel</code> uses ordered ordinal encoding (0/1/2); binary attributes (<code>Gender</code>, <code>OverTime</code>) use 0/1 encoding; and numeric inputs are z-scored (<code>StandardScaler</code>) for linear models. We benchmark seven specifications inside unified pipelines: Logistic Regression (unweighted baseline, class-weighted, SMOTE), Random Forest (class-weighted, SMOTE), Gradient Boosting, and HistGradient Boosting (class-weighted). Class-imbalance resampling via SMOTE [2] is executed strictly within training folds using <code>imblearn.pipeline.Pipeline</code>. Model selection uses 5-fold stratified cross-validation ROC–AUC and Brier score. Holdout metrics include Accuracy, Precision, Recall, F1-score, ROC–AUC, PR–AUC, and Brier score with 2,000-resample bootstrap 95% confidence intervals. Because tree ensembles and class-weighted classifiers can distort probability magnitude, Platt sigmoid calibration [3] is evaluated on cross-validation folds and retained when it improves holdout Brier score. Operational risk scoring maps calibrated out-of-fold probabilities onto Low Risk (&lt;30%), Medium Risk (30–60%), and High Risk (&gt;60%) tiers validated against empirical attrition rates with Wilson 95% confidence intervals [4]. Univariate group differences are tested using Pearson χ² with Cramér’s V, Welch’s t-test [5], and Mann–Whitney U with Holm–Bonferroni correction [6].</p>

<h1>3. Results</h1>

<h2>3.1 Exploratory Attrition Patterns and Formal Hypothesis Tests</h2>
<p>Figure 1 and Table 1 quantify attrition disparity across organizational roles, overtime schedules, and numeric attributes. Attrition spans a nearly sixteen-fold range across roles, peaking among {top_role['JobRole']} ({top_role['attrition_rate']*100:.1f}%, n = {top_role['count']}) and falling to {bot_role['attrition_rate']*100:.1f}% among {bot_role['JobRole']} (n = {bot_role['count']}). Across departments, Sales experiences {dept_map['Sales']['attrition_rate']*100:.1f}% attrition (n = {dept_map['Sales']['count']}), Human Resources {dept_map['Human Resources']['attrition_rate']*100:.1f}% (n = {dept_map['Human Resources']['count']}), and Research &amp; Development {dept_map['Research & Development']['attrition_rate']*100:.1f}% (n = {dept_map['Research & Development']['count']}). Employees working overtime depart at nearly three times the rate of non-overtime peers ({ot_yes['attrition_rate']*100:.1f}% vs. {ot_no['attrition_rate']*100:.1f}%; χ² = {ot_cat['chi2']:.2f}, Cramér’s V = {ot_cat['cramers_v']:.3f}, Holm p {fmt_p(ot_cat['p_holm'])}), and frequent travel compounds this risk sharply. Among numeric attributes, departed employees earn significantly less (<code>MonthlyIncome</code>: mean ${income_num['mean_left']:,.0f} vs. ${income_num['mean_stayed']:,.0f}; Welch t = {income_num['welch_t']:.2f}, d = {income_num['cohens_d']:+.2f}), hold lower seniority and equity, and report lower composite engagement, whereas administrative pay fields (<code>DailyRate</code>, <code>HourlyRate</code>, <code>MonthlyRate</code>) carry negligible separation.</p>

<div class="fig-block">
  <img src="{fig1}" alt="Attrition rate by job role and overtime by business travel">
  <div class="fig-caption"><strong>Figure 1.</strong> Observed attrition rate by job role with Wilson 95% confidence intervals (left; vertical dotted line marks {audit['attrition_rate']*100:.1f}% overall prevalence) and interaction between overtime status and business travel frequency (right).</div>
</div>

<div class="table-caption"><strong>Table 1.</strong> Formal hypothesis tests comparing departed versus retained employees (N = {audit['rows']:,}; Holm–Bonferroni adjusted p-values).</div>
<table class="num-table">
  <thead>
    <tr><th>Numeric Feature</th><th>Mean (Stayed)</th><th>Mean (Left)</th><th>Welch Stat</th><th>Holm p</th><th>Cohen’s d</th></tr>
  </thead>
  <tbody>{''.join(num_test_rows)}</tbody>
</table>
<table class="num-table">
  <thead>
    <tr><th>Categorical / Engineered Flag</th><th>Pearson χ²</th><th>dof</th><th>Holm p</th><th>Cramér’s V</th></tr>
  </thead>
  <tbody>{''.join(cat_test_rows)}</tbody>
</table>

<h2>3.2 Model Comparison Across Imbalance Strategies</h2>
<p>Table 2 and Figure 2 compare all seven model–resampling specifications across 5-fold training CV and the unseen holdout set (n = {split['test_rows']}). Linear models consistently outperform deeper tree ensembles on both ranking (ROC–AUC, PR–AUC) and calibration (Brier score), reflecting predominantly additive log-odds structure across standardized HR predictors at this sample size. The unweighted baseline <code>{sel['name']}</code> achieves CV ROC–AUC = {sel_comp['cv_roc_auc']:.3f}, holdout ROC–AUC = {t05['roc_auc']:.3f} (95% CI [{sel['test_roc_auc_ci'][0]:.3f}, {sel['test_roc_auc_ci'][1]:.3f}]), PR–AUC = {t05['pr_auc']:.3f}, and Brier score = {t05['brier']:.3f}. Applying class weights or SMOTE boosts Recall at the fixed 0.50 cutoff but substantially degrades Brier calibration (inflating predicted probabilities above true base rates), demonstrating why threshold tuning on a well-calibrated estimator is preferable to distorting training class priors for risk-scoring applications. On the selected calibrated model, moving the action threshold from 0.50 (TN={cm[0][0]}, FP={cm[0][1]}, FN={cm[1][0]}, TP={cm[1][1]}; Recall={t05['recall']*100:.1f}%, Precision={t05['precision']*100:.1f}%) to 0.30 (TN={cm03[0][0]}, FP={cm03[0][1]}, FN={cm03[1][0]}, TP={cm03[1][1]}) increases attrition Recall to {t03['recall']*100:.1f}% at {t03['precision']*100:.1f}% Precision.</p>

<div class="table-caption"><strong>Table 2.</strong> Five-fold CV and stratified holdout performance across models and imbalance strategies (threshold = 0.50; 2,000-resample bootstrap 95% CI for holdout ROC–AUC).</div>
<table class="num-table">
  <thead>
    <tr><th>Model Specification</th><th>CV AUC</th><th>Test ROC–AUC [95% CI]</th><th>PR–AUC</th><th>Prec.</th><th>Recall</th><th>F1</th><th>Brier</th></tr>
  </thead>
  <tbody>{''.join(comp_rows)}</tbody>
</table>

<div class="fig-block">
  <img src="{fig2}" alt="Holdout ROC and Precision-Recall curves">
  <div class="fig-caption"><strong>Figure 2.</strong> Holdout ROC curves (left) and Precision–Recall curves (right) across primary model families (n = {split['test_rows']}; prevalence = {audit['attrition_rate']:.3f}).</div>
</div>

<h2>3.3 Probability Calibration and Risk-Tier Validation</h2>
<p>Figure 3 and Table 3 validate whether predicted probabilities align with observed attrition rates across the operational &lt;30% / 30–60% / &gt;60% risk bands. Platt sigmoid calibration yields a holdout Brier score of {sel['calibrated_test_brier']:.4f} versus {sel['uncalibrated_test_brier']:.4f} uncalibrated; because calibration is verified on cross-validation folds without inflating error, out-of-fold scoring applies the selected model consistently across all {audit['rows']:,} employees (OOF ROC–AUC = {sel['oof_roc_auc']:.3f}, PR–AUC = {sel['oof_pr_auc']:.3f}, Brier = {sel['oof_brier']:.3f}). Empirical departure rates climb sharply and monotonically across risk tiers—from {low_t['empirical_attrition_rate']*100:.1f}% in Low Risk to {med_t['empirical_attrition_rate']*100:.1f}% in Medium Risk and {high_t['empirical_attrition_rate']*100:.1f}% in High Risk—with narrow alignment between mean predicted probability and observed outcomes in every band.</p>

<div class="fig-block">
  <img src="{fig3}" alt="Calibration reliability curve and out-of-fold risk tier validation">
  <div class="fig-caption"><strong>Figure 3.</strong> Holdout calibration reliability diagram comparing uncalibrated versus sigmoid-calibrated probabilities (left) and out-of-fold risk tier validation comparing mean predicted risk against observed attrition with Wilson 95% CIs (right).</div>
</div>

<div class="table-caption"><strong>Table 3.</strong> Out-of-fold risk-tier validation across the full workforce (N = {audit['rows']:,}).</div>
<table class="num-table">
  <thead>
    <tr><th>Risk Category</th><th>Employees (Share)</th><th>Actual Leavers</th><th>Mean Pred. Risk</th><th>Observed Attrition</th><th>Wilson 95% CI</th></tr>
  </thead>
  <tbody>{''.join(tier_rows)}</tbody>
</table>

<h2>3.4 Feature-Set Ablation and 30-Seed Resampling Stability</h2>
<p>Table 4 and Figure 4 assess robustness across four nested feature specifications evaluated over 30 distinct stratified 80/20 splits (refitting encoders and scalers inside every split). All four specifications remain tightly clustered between median ROC–AUC {min(r['roc_auc_median'] for r in metrics['ablation_summary']):.3f} and {max(r['roc_auc_median'] for r in metrics['ablation_summary']):.3f}. The full engineered matrix (35 columns) achieves median ROC–AUC = {abl_eng['roc_auc_median']:.3f} (IQR {abl_eng['roc_auc_q25']:.3f}–{abl_eng['roc_auc_q75']:.3f}) versus {abl_raw['roc_auc_median']:.3f} raw (30 columns), while removing the three administrative pay-rate metrics (<code>DailyRate</code>, <code>HourlyRate</code>, <code>MonthlyRate</code>) yields median ROC–AUC = {abl_norate['roc_auc_median']:.3f} and PR–AUC = {abl_norate['pr_auc_median']:.3f}, confirming zero predictive loss from dropping redundant rate fields. Even a compact 14-feature core retains median ROC–AUC = {abl_compact['roc_auc_median']:.3f}, demonstrating low variance and strong operational deployability where lean HR data collection is preferred.</p>

<div class="table-caption"><strong>Table 4.</strong> Feature-set ablation across 30 stratified 80/20 resampling splits (Logistic Regression pipeline, refit per split).</div>
<table class="num-table">
  <thead>
    <tr><th>Feature Specification</th><th>Raw Cols</th><th>ROC–AUC Median (IQR)</th><th>PR–AUC Median</th><th>F1 Median</th><th>Brier Median</th></tr>
  </thead>
  <tbody>{''.join(abl_rows)}</tbody>
</table>

<div class="fig-block">
  <img src="{fig4}" alt="Feature-set ablation and 30-seed resampling stability">
  <div class="fig-caption"><strong>Figure 4.</strong> Median ROC–AUC and PR–AUC across feature specifications (left) and distribution of ROC–AUC over 30 stratified 80/20 resampling splits (right).</div>
</div>

<h2>3.5 Global Attrition Drivers and Department–Role Risk Concentration</h2>
<p>Figure 5 pairs global permutation importance (25 repeats on the holdout set) with aggregated predicted risk across <code>JobRole &times; Department</code> cells. The five strongest global predictors are {top_imp_text}. Notably, operational workload and compensation–tenure factors dominate over demographic attributes such as <code>Gender</code> (χ² p = {fmt_p(next(r['p_holm'] for r in eda['statistical_tests']['categorical_tests'] if r['variable']=='Gender'))}). In the organizational heatmap, departure risk concentrates heavily within frontline Sales Representatives, Laboratory Technicians, and HR generalists, whereas leadership and research-director cohorts show consistently low predicted risk (&lt;8%). This concentration enables leadership to target retention budgets toward high-impact cohorts rather than applying uniform organization-wide programs.</p>

<div class="fig-block">
  <img src="{fig5}" alt="Top-12 permutation importance and JobRole by Department risk heatmap">
  <div class="fig-caption"><strong>Figure 5.</strong> Top-12 holdout permutation importance measured as mean drop in ROC–AUC with ± SD error bars (left) and mean out-of-fold predicted attrition risk (%) across Job Role × Department cells (right).</div>
</div>

<h1>4. Discussion, Recommendations, and Limitations</h1>

<h2>4.1 Why Calibration and Leakage-Free Validation Govern Risk Tiers</h2>
<p>Standard tutorials frequently apply SMOTE before splitting data or adopt class-weighted classifiers while keeping literal 30% and 60% probability cutoffs. Both practices compromise executive trust: pre-split resampling leaks synthetic minority points into test evaluation, and uncalibrated weighting shifts predicted scores upward so stable employees appear “High Risk.” By nesting encoding, scaling, and resampling inside training folds and prioritizing Brier score alongside ROC–AUC, our pipeline produces risk tiers whose observed attrition rates ({low_t['empirical_attrition_rate']*100:.1f}%, {med_t['empirical_attrition_rate']*100:.1f}%, {high_t['empirical_attrition_rate']*100:.1f}%) align closely with predicted probabilities ({low_t['mean_predicted_prob']*100:.1f}%, {med_t['mean_predicted_prob']*100:.1f}%, {high_t['mean_predicted_prob']*100:.1f}%). Furthermore, translating model deltas into plain-language individual reason codes (e.g., <em>OverTime=Yes, Low JobSatisfaction, Frequent Travel</em>) ensures HR partners can diagnose actionable root causes rather than acting on opaque scores.</p>

<h2>4.2 Practical Retention and Operational Recommendations</h2>
<p>First, <strong>deploy tiered intervention protocols anchored to calibrated risk scores</strong>: conduct structured stay interviews and workload audits for the {high_t['count']} High-Risk employees (&gt;60%) and periodic manager check-ins for Medium-Risk staff (30–60%, n = {med_t['count']}), rather than waiting for resignation notices. Second, <strong>target overtime and frequent-travel burnout first</strong>: because overtime triples observed attrition ({ot_yes['attrition_rate']*100:.1f}% vs. {ot_no['attrition_rate']*100:.1f}%), staffing rebalancing and flexible scheduling in Sales Representatives and Laboratory Technicians offer the highest retention leverage. Third, <strong>address early-tenure equity and role progression</strong>: stock-option grants (<code>StockOptionLevel</code> Cohen’s d = {stock_num['cohens_d']:+.2f}, Holm p {fmt_p(stock_num['p_holm'])}) and promotion cadence mitigate mid-career stagnation highlighted by engineered delay ratios. Fourth, <strong>streamline HR data governance</strong>: because administrative rate columns add negligible signal, dashboards should focus on verified satisfaction, workload, tenure, and compensation inputs while restricting PII and monitoring demographic parity.</p>

<h2>4.3 Limitations</h2>
<p>This analysis relies on a single cross-sectional workforce snapshot ({audit['rows']:,} rows, {audit['attrition_count']} departures) without longitudinal hire/exit timestamps, voluntary-versus-involuntary exit labels, or macroeconomic covariates. Consequently, out-of-fold validation estimates cross-sectional generalization rather than future-quarter temporal drift, and permutation/local-delta attributions reflect associative contributions rather than causal intervention effects. Counterfactual “what-if” simulations inside the interactive Streamlit application illustrate model sensitivity rather than guaranteed retention lift; live deployment should pair periodic recalibration with controlled A/B pilots of retention interventions.</p>

<h1>5. Conclusion</h1>
<p>Across {audit['rows']:,} audited employee records, this system transforms HR analytics at Palo Alto Networks from retrospective turnover reporting into calibrated, explainable predictive decision intelligence. Evaluated under leakage-free 5-fold cross-validation and 30-seed resampling, {sel['name']} ({cal_label}) achieves holdout ROC–AUC = {t05['roc_auc']:.3f}, PR–AUC = {t05['pr_auc']:.3f}, and Brier score = {t05['brier']:.3f}, validating Low (&lt;30%), Medium (30–60%), and High (&gt;60%) risk tiers with sharply separated empirical attrition rates ({low_t['empirical_attrition_rate']*100:.1f}%, {med_t['empirical_attrition_rate']*100:.1f}%, and {high_t['empirical_attrition_rate']*100:.1f}%). Paired with the live Streamlit dashboard—offering department–role filtering, threshold sliders, individual risk profiles, and what-if scenario exploration—these findings equip leaders to execute targeted, employee-centric retention planning before resignations occur.</p>

<h1>6. References and Reproducibility</h1>
<div class="refs">
  <p>[1] Desai, A. (2026). <em>Machine Learning–Based Employee Attrition Prediction and Risk Scoring System</em>. Reproducible pipeline: <code>src/data_pipeline.py</code>, <code>src/train_and_evaluate.py</code>, <code>src/analysis_and_charts.py</code>, <code>src/build_academic_paper.py</code>, <code>src/export_academic_pdf.py</code>, and interactive web app <code>dashboard.py</code>. Executed with Python {v['python']}, pandas {v['pandas']}, NumPy {v['numpy']}, SciPy {v['scipy']}, scikit-learn {v['sklearn']}, imbalanced-learn {v['imblearn']}, statsmodels {v['statsmodels']}, Matplotlib {v['matplotlib']}, Plotly {v['plotly']}, and Streamlit {v['streamlit']}.</p>
  <p>[2] Chawla, N. V., Bowyer, K. W., Hall, L. O., &amp; Kegelmeyer, W. P. (2002). SMOTE: Synthetic minority over-sampling technique. <em>Journal of Artificial Intelligence Research</em>, 16, 321–357. doi:10.1613/jair.953.</p>
  <p>[3] Platt, J. C. (1999). Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods. In <em>Advances in Large Margin Classifiers</em> (pp. 61–74). MIT Press.</p>
  <p>[4] Wilson, E. B. (1927). Probable inference, the law of succession, and statistical inference. <em>Journal of the American Statistical Association</em>, 22(158), 209–212. doi:10.1080/01621459.1927.10502953.</p>
  <p>[5] Welch, B. L. (1947). The generalization of “Student’s” problem when several different population variances are involved. <em>Biometrika</em>, 34(1/2), 28–35. doi:10.2307/2332510.</p>
  <p>[6] Holm, S. (1979). A simple sequentially rejective multiple test procedure. <em>Scandinavian Journal of Statistics</em>, 6(2), 65–70.</p>
  <p>[7] Breiman, L. (2001). Random forests. <em>Machine Learning</em>, 45(1), 5–32. doi:10.1023/A:1010933404324.</p>
  <p>[8] Friedman, J. H. (2001). Greedy function approximation: A gradient boosting machine. <em>Annals of Statistics</em>, 29(5), 1189–1232. doi:10.1214/aos/1013203451.</p>
</div>

</body>
</html>
"""


def build_executive_summary(eda: dict, metrics: dict) -> str:
    audit = eda["audit"]
    sel = metrics["selected_model"]
    t05 = sel["test_metrics_t05"]
    t03 = sel["test_metrics_t03"]
    tiers = {t["tier"]: t for t in metrics["tier_validation"]}
    low_t = tiers["Low Risk"]
    med_t = tiers["Medium Risk"]
    high_t = tiers["High Risk"]
    ot_map = {r["OverTime"]: r for r in eda["by_overtime"]}
    top_role = sorted(eda["by_job_role"], key=lambda r: r["attrition_rate"], reverse=True)[0]
    ot_cat = next(r for r in eda["statistical_tests"]["categorical_tests"] if r["variable"] == "OverTime")

    return f"""# Executive Summary: Employee Attrition Prediction & Risk Scoring System

**Prepared for:** Government & Workforce Policy Stakeholders  
**Organization Context:** Palo Alto Networks Workforce Analytics  
**Date:** December 2026

## 1. Strategic Context
Sudden resignations in high-skill technology organizations erode institutional capability, raise public- and private-sector retraining costs, and disrupt critical cybersecurity workforce continuity. Traditional HR reporting explains *past* turnover rates but cannot identify *which specific employees* are likely to depart next. This project delivers a validated, explainable machine learning system that forecasts individual attrition probability and translates it into actionable risk tiers for proactive workforce retention.

## 2. Key Findings ({audit['rows']:,} Audited Employee Records)
- **Overall Turnover Baseline:** {audit['attrition_count']} of {audit['rows']:,} employees left ({audit['attrition_rate']*100:.1f}% prevalence), with zero missing records, duplicates, or tenure-consistency errors.
- **Primary Structural Drivers:**
  - **Overtime burden** nearly triples attrition ({ot_map['Yes']['attrition_rate']*100:.1f}% vs. {ot_map['No']['attrition_rate']*100:.1f}%; chi-square = {ot_cat['chi2']:.2f}, Cramér's V = {ot_cat['cramers_v']:.3f}, Holm p {fmt_p_md(ot_cat['p_holm'])}).
  - **Role concentration:** Frontline roles such as *{top_role['JobRole']}* experience {top_role['attrition_rate']*100:.1f}% attrition versus single-digit turnover among senior leadership and research directors.
  - **Compensation, travel, and engagement:** Lower income, frequent travel, low stock-option allocation, and weaker satisfaction scores consistently elevate departure risk.
- **Predictive Reliability:** Selected via leakage-free 5-fold cross-validation, **{sel['name']}** ({'sigmoid-calibrated' if sel['calibrated'] else 'uncalibrated'}) achieved:
  - Holdout **ROC–AUC:** `{t05['roc_auc']:.3f}` (95% CI `[{sel['test_roc_auc_ci'][0]:.3f}, {sel['test_roc_auc_ci'][1]:.3f}]`)
  - Holdout **PR–AUC:** `{t05['pr_auc']:.3f}` (vs. `{audit['attrition_rate']:.3f}` prevalence baseline)
  - Holdout **Brier Score:** `{t05['brier']:.3f}` (calibrated probability accuracy)
  - **Early-Warning Recall (threshold = 0.30):** `{t03['recall']*100:.1f}%` of actual departures captured

## 3. Validated Risk-Tier Segmentation (Out-of-Fold)
| Risk Tier | Threshold | Employees | Share | Observed Attrition Rate | Policy / HR Response |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Low Risk** | `< 30%` | {low_t['count']:,} | {low_t['share']*100:.1f}% | {low_t['empirical_attrition_rate']*100:.1f}% | Routine engagement & monitoring |
| **Medium Risk** | `30%–60%` | {med_t['count']:,} | {med_t['share']*100:.1f}% | {med_t['empirical_attrition_rate']*100:.1f}% | Proactive stay interviews & career check-ins |
| **High Risk** | `> 60%` | {high_t['count']:,} | {high_t['share']*100:.1f}% | {high_t['empirical_attrition_rate']*100:.1f}% | Priority intervention & workload/pay review |

## 4. Governance, Transparency & Recommendations
1. **Mandate Workforce-Fatigue Safeguards:** Address sustained overtime and high-frequency travel in critical frontline roles before pursuing reactive counter-offers.
2. **Require Explainable Decision Support:** Every individual risk score is accompanied by plain-language reason codes and counterfactual *what-if* simulations—ensuring human oversight and avoiding automated black-box employment actions.
3. **Protect Privacy & Audit Fairness:** Exclude direct personal identifiers from modeling, report uncertainty intervals for smaller job cohorts, and conduct periodic demographic parity audits alongside quarterly recalibration.
4. **Scale via Live Analytics:** Operationalize the interactive Streamlit dashboard (`dashboard.py`) across HR leadership for department-level workforce planning and targeted retention budgeting.
"""


def main():
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(EDA_SUMMARY_PATH, "r", encoding="utf-8") as f:
        eda = json.load(f)
    with open(METRICS_PATH, "r", encoding="utf-8") as f:
        metrics = json.load(f)

    html = build_html(eda, metrics)
    HTML_PATH.write_text(html, encoding="utf-8")

    exec_md = build_executive_summary(eda, metrics)
    EXEC_SUMMARY_PATH.write_text(exec_md, encoding="utf-8")
    print(f"Wrote {HTML_PATH} and {EXEC_SUMMARY_PATH}")


if __name__ == "__main__":
    main()
