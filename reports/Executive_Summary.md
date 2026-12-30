# Executive Summary: Employee Attrition Prediction & Risk Scoring System

**Prepared for:** Government & Workforce Policy Stakeholders  
**Organization Context:** Palo Alto Networks Workforce Analytics  
**Date:** December 2026

## 1. Strategic Context
Sudden resignations in high-skill technology organizations erode institutional capability, raise public- and private-sector retraining costs, and disrupt critical cybersecurity workforce continuity. Traditional HR reporting explains *past* turnover rates but cannot identify *which specific employees* are likely to depart next. This project delivers a validated, explainable machine learning system that forecasts individual attrition probability and translates it into actionable risk tiers for proactive workforce retention.

## 2. Key Findings (1,470 Audited Employee Records)
- **Overall Turnover Baseline:** 237 of 1,470 employees left (16.1% prevalence), with zero missing records, duplicates, or tenure-consistency errors.
- **Primary Structural Drivers:**
  - **Overtime burden** nearly triples attrition (30.5% vs. 10.4%; chi-square = 87.56, Cramér's V = 0.244, Holm p < 0.0001).
  - **Role concentration:** Frontline roles such as *Sales Representative* experience 39.8% attrition versus single-digit turnover among senior leadership and research directors.
  - **Compensation, travel, and engagement:** Lower income, frequent travel, low stock-option allocation, and weaker satisfaction scores consistently elevate departure risk.
- **Predictive Reliability:** Selected via leakage-free 5-fold cross-validation, **Logistic Regression (Baseline)** (sigmoid-calibrated) achieved:
  - Holdout **ROC–AUC:** `0.817` (95% CI `[0.740, 0.888]`)
  - Holdout **PR–AUC:** `0.583` (vs. `0.161` prevalence baseline)
  - Holdout **Brier Score:** `0.099` (calibrated probability accuracy)
  - **Early-Warning Recall (threshold = 0.30):** `55.3%` of actual departures captured

## 3. Validated Risk-Tier Segmentation (Out-of-Fold)
| Risk Tier | Threshold | Employees | Share | Observed Attrition Rate | Policy / HR Response |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Low Risk** | `< 30%` | 1,214 | 82.6% | 8.0% | Routine engagement & monitoring |
| **Medium Risk** | `30%–60%` | 201 | 13.7% | 45.8% | Proactive stay interviews & career check-ins |
| **High Risk** | `> 60%` | 55 | 3.7% | 87.3% | Priority intervention & workload/pay review |

## 4. Governance, Transparency & Recommendations
1. **Mandate Workforce-Fatigue Safeguards:** Address sustained overtime and high-frequency travel in critical frontline roles before pursuing reactive counter-offers.
2. **Require Explainable Decision Support:** Every individual risk score is accompanied by plain-language reason codes and counterfactual *what-if* simulations—ensuring human oversight and avoiding automated black-box employment actions.
3. **Protect Privacy & Audit Fairness:** Exclude direct personal identifiers from modeling, report uncertainty intervals for smaller job cohorts, and conduct periodic demographic parity audits alongside quarterly recalibration.
4. **Scale via Live Analytics:** Operationalize the interactive Streamlit dashboard (`dashboard.py`) across HR leadership for department-level workforce planning and targeted retention budgeting.
