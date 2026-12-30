# Machine Learning–Based Employee Attrition Prediction and Risk Scoring System

Predictive attrition analytics, calibrated risk scoring, explainability, and interactive workforce planning dashboard for Palo Alto Networks.

## Project Structure

```text
Project 5/
├── .streamlit/
│   └── config.toml
├── data/
│   ├── employee_attrition_raw.csv
│   ├── employee_attrition_scored.csv
│   └── eda_summary.json
├── models/
│   ├── model_bundle.joblib
│   └── metrics.json
├── reports/
│   ├── figures/
│   ├── Employee_Attrition_Research_Paper.pdf
│   └── Executive_Summary.md
├── src/
│   ├── data_pipeline.py
│   ├── train_and_evaluate.py
│   ├── analysis_and_charts.py
│   ├── build_academic_paper.py
│   └── export_academic_pdf.py
├── dashboard.py
├── requirements.txt
└── README.md
```

## Quickstart

```bash
pip install -r requirements.txt
python3 -m src.train_and_evaluate
python3 -m src.analysis_and_charts
python3 -m src.build_academic_paper
python3 -m src.export_academic_pdf
streamlit run dashboard.py
```
