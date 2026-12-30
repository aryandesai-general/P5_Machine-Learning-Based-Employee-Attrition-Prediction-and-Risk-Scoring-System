import json
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.data_pipeline import (
    ID_COL,
    METRICS_PATH,
    MODEL_BUNDLE_PATH,
    SCORED_DATA_PATH,
    TARGET_COL,
    assign_risk_tier,
    engineer_features,
)

st.set_page_config(
    page_title="Palo Alto Networks — Attrition Risk",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .block-container {
            padding-top: 3.1rem;
            padding-bottom: 2rem;
            max-width: 1360px;
        }
        section[data-testid="stSidebar"] {
            background: #000000;
            border-right: 1px solid #353535;
        }
        .brand-box {
            padding: 0.25rem 0 0.85rem 0;
            border-bottom: 1px solid #353535;
            margin-bottom: 0.9rem;
            text-align: center;
        }
        .brand-accent {
            display: inline-block;
            width: 28px;
            height: 3px;
            background: #FA582D;
            border-radius: 2px;
            margin-bottom: 6px;
        }
        .brand-title {
            font-size: 0.92rem;
            font-weight: 700;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: #FFFFFF;
            margin: 0;
        }
        .brand-sub {
            font-size: 0.72rem;
            color: #B9B9B9;
            margin-top: 2px;
        }
        .hero-bar {
            text-align: center;
            padding: 0.2rem 0 1rem 0;
            margin-bottom: 1.15rem;
            border-bottom: 1px solid #353535;
        }
        .hero-eyebrow {
            font-size: 0.68rem;
            font-weight: 600;
            letter-spacing: 0.12em;
            text-transform: uppercase;
            color: #FA582D;
            margin-bottom: 0.2rem;
        }
        .hero-title {
            font-size: 1.55rem;
            font-weight: 600;
            color: #FFFFFF;
            margin: 0;
            letter-spacing: -0.02em;
        }
        .hero-meta {
            font-size: 0.8rem;
            color: #B9B9B9;
            margin-top: 0.25rem;
        }
        .kpi-card {
            background: #1A1A1A;
            border: 1px solid #353535;
            border-radius: 6px;
            padding: 0.9rem 1rem;
        }
        .kpi-top {
            font-size: 0.69rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #B9B9B9;
        }
        .kpi-val {
            font-size: 1.5rem;
            font-weight: 600;
            color: #FFFFFF;
            margin-top: 0.2rem;
            line-height: 1.2;
        }
        .kpi-sub {
            font-size: 0.74rem;
            color: #D8D8D8;
            margin-top: 0.2rem;
        }
        .kpi-sub.warn { color: #FFCB06; }
        .kpi-sub.alert { color: #FA582D; }
        .tier-pill {
            display: inline-block;
            padding: 0.16rem 0.55rem;
            border-radius: 4px;
            font-size: 0.73rem;
            font-weight: 500;
            border: 1px solid #353535;
        }
        .tier-low { background: rgba(0, 150, 181, 0.18); color: #00C0E8; border-color: rgba(0, 192, 232, 0.38); }
        .tier-med { background: rgba(210, 166, 0, 0.16); color: #FFCB06; border-color: rgba(255, 203, 6, 0.40); }
        .tier-high { background: rgba(250, 88, 45, 0.16); color: #FA582D; border-color: rgba(250, 88, 45, 0.48); }
        .action-note {
            font-size: 0.8rem;
            color: #D8D8D8;
            background: #1A1A1A;
            border: 1px solid #353535;
            border-radius: 6px;
            padding: 0.75rem 0.9rem;
            margin-top: 0.5rem;
            line-height: 1.55;
        }
        div[data-testid="stRadio"] > div { gap: 0.25rem; }
        div[data-testid="stRadio"] label {
            border-radius: 5px;
            padding: 0.35rem 0.55rem;
            width: 100%;
            font-size: 0.84rem;
            font-weight: 500;
            color: #FFFFFF;
        }
        div[data-testid="stButton"] button {
            white-space: nowrap;
            border-color: #353535;
        }
        div[data-testid="stButton"] button[kind="primary"] {
            background: #F76A43;
            color: #141414;
            border-color: #F76A43;
            font-weight: 600;
        }
        div[data-testid="stButton"] button[kind="primary"]:hover {
            background: #E0461D;
            border-color: #E0461D;
            color: #FFFFFF;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

TIER_COLORS = {
    "Low Risk": "#0096B5",
    "Medium Risk": "#D2A600",
    "High Risk": "#FA582D",
}
TIER_ORDER = ["Low Risk", "Medium Risk", "High Risk"]
STATUS_OPTIONS = [
    "Pending Review",
    "Stay Interview Scheduled",
    "Retention Plan Active",
    "Resolved",
]
NAV_PAGES = [
    "Executive Brief",
    "Risk Triage Queue",
    "Employee Inspector",
    "Workforce Matrix & Lab",
]
PLOT_FONT = dict(family="-apple-system, BlinkMacSystemFont, 'Inter', sans-serif", color="#FFFFFF")


@st.cache_data
def load_scored_data() -> pd.DataFrame:
    return pd.read_csv(SCORED_DATA_PATH)


@st.cache_resource
def load_model_bundle() -> dict:
    return joblib.load(MODEL_BUNDLE_PATH)


@st.cache_data
def load_metrics() -> dict:
    with open(METRICS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def score_single_row(bundle: dict, row_df: pd.DataFrame) -> float:
    engineered = engineer_features(row_df)
    return float(bundle["model"].predict_proba(engineered[bundle["feature_cols"]])[:, 1][0])


def compute_single_contributions(bundle: dict, row_df: pd.DataFrame) -> pd.DataFrame:
    model = bundle["model"]
    feat_cols = bundle["feature_cols"]
    base_row = bundle["baseline_row"]
    eng_df = engineer_features(row_df)[feat_cols]
    actual = float(model.predict_proba(eng_df)[:, 1][0])
    rows = []
    for col in feat_cols:
        temp = eng_df.copy()
        temp[col] = base_row[col].iloc[0]
        without = float(model.predict_proba(temp)[:, 1][0])
        delta = (actual - without) * 100.0
        rows.append({"Feature": col, "Value": str(eng_df[col].iloc[0]), "ImpactPP": delta})
    out = pd.DataFrame(rows)
    out["AbsImpact"] = out["ImpactPP"].abs()
    return out.sort_values("AbsImpact", ascending=False).drop(columns=["AbsImpact"])


def tier_pill(tier: str) -> str:
    cls = "tier-low" if tier == "Low Risk" else "tier-med" if tier == "Medium Risk" else "tier-high"
    return f'<span class="tier-pill {cls}">{tier}</span>'


def kpi_card(title: str, value: str, sub: str, tone: str = "") -> str:
    sub_cls = f"kpi-sub {tone}".strip()
    return (
        f'<div class="kpi-card">'
        f'<div class="kpi-top">{title}</div>'
        f'<div class="kpi-val">{value}</div>'
        f'<div class="{sub_cls}">{sub}</div>'
        f'</div>'
    )


def apply_dark_layout(fig: go.Figure, height: int = 340, top: int = 58, bottom: int = 44, right: int = 24) -> go.Figure:
    layout_kwargs = dict(
        paper_bgcolor="#1A1A1A",
        plot_bgcolor="#1A1A1A",
        font=PLOT_FONT,
        height=height,
        margin=dict(t=top, b=bottom, l=24, r=right),
        xaxis=dict(gridcolor="#2B2B2B", zerolinecolor="#5F5F5F", automargin=True),
        yaxis=dict(gridcolor="#2B2B2B", zerolinecolor="#5F5F5F", automargin=True),
    )
    if fig.layout.title.text:
        layout_kwargs.update(
            title_x=0.02,
            title_xanchor="left",
            title_y=0.96,
            title_yanchor="top",
        )
    fig.update_layout(**layout_kwargs)
    return fig


def recommend_action(row: pd.Series) -> str:
    actions = []
    if row["OverTime"] == "Yes":
        actions.append("Rebalance workload")
    if row["BusinessTravel"] == "Travel_Frequently":
        actions.append("Reduce travel cadence")
    if int(row["JobSatisfaction"]) <= 2 or int(row["EnvironmentSatisfaction"]) <= 2:
        actions.append("Conduct stay interview")
    if int(row["YearsSinceLastPromotion"]) >= 3:
        actions.append("Review career path")
    if int(row["StockOptionLevel"]) == 0:
        actions.append("Evaluate equity grant")
    return " · ".join(actions[:2]) if actions else "Quarterly check-in"


df = load_scored_data()
bundle = load_model_bundle()
metrics = load_metrics()

if "nav_page" not in st.session_state:
    st.session_state.nav_page = NAV_PAGES[0]
if "selected_emp_id" not in st.session_state:
    st.session_state.selected_emp_id = df.sort_values("AttritionProbability", ascending=False)[ID_COL].iloc[0]
if "action_status" not in st.session_state:
    st.session_state.action_status = {}
if "sim_overrides" not in st.session_state:
    st.session_state.sim_overrides = {}

with st.sidebar:
    st.markdown(
        '<div class="brand-box">'
        '<div class="brand-accent"></div>'
        '<div class="brand-title">Palo Alto Networks</div>'
        '<div class="brand-sub">Attrition Risk Console</div>'
        '</div>',
        unsafe_allow_html=True,
    )
    page = st.radio("Navigation", NAV_PAGES, index=NAV_PAGES.index(st.session_state.nav_page), label_visibility="collapsed")
    st.session_state.nav_page = page

    st.divider()
    st.markdown("**Risk Cutoffs**")
    low_thr = st.slider("Low / Medium", 0.10, 0.45, 0.30, 0.05)
    high_thr = st.slider("Medium / High", 0.45, 0.85, 0.60, 0.05)
    if high_thr <= low_thr:
        high_thr = min(0.85, low_thr + 0.05)
    repl_mult = st.slider("Replacement Cost (× Pay)", 0.5, 2.5, 1.5, 0.25)

    st.divider()
    all_depts = sorted(df["Department"].unique().tolist())
    sel_depts = st.multiselect("Departments", all_depts, default=all_depts)
    role_pool = sorted(df[df["Department"].isin(sel_depts)]["JobRole"].unique().tolist()) if sel_depts else []
    sel_roles = st.multiselect("Job Roles", role_pool, default=role_pool)

work = df[df["Department"].isin(sel_depts) & df["JobRole"].isin(sel_roles)].copy()
if work.empty:
    st.warning("Select at least one department and job role.")
    st.stop()

work["RiskTier"] = [assign_risk_tier(p, low_thr, high_thr) for p in work["AttritionProbability"]]
work["AnnualSalary"] = work["MonthlyIncome"] * 12
work["ExpectedLoss"] = work["AttritionProbability"] * work["AnnualSalary"] * repl_mult
work["Status"] = [st.session_state.action_status.get(eid, "Pending Review") for eid in work[ID_COL]]
work["RecommendedAction"] = work.apply(recommend_action, axis=1)

if st.session_state.selected_emp_id not in work[ID_COL].values:
    st.session_state.selected_emp_id = work.sort_values("AttritionProbability", ascending=False)[ID_COL].iloc[0]

st.markdown(
    f'<div class="hero-bar">'
    f'<div class="hero-eyebrow">Palo Alto Networks · People Analytics</div>'
    f'<div class="hero-title">{page}</div>'
    f'<div class="hero-meta">{len(work):,} Employees &nbsp;·&nbsp; '
    f'{bundle["model_name"]} &nbsp;·&nbsp; '
    f'OOF ROC-AUC {metrics["selected_model"]["oof_roc_auc"]:.3f} &nbsp;·&nbsp; '
    f'Cutoffs &lt;{int(low_thr*100)}% / &gt;{int(high_thr*100)}%</div>'
    f'</div>',
    unsafe_allow_html=True,
)

if page == "Executive Brief":
    n_total = len(work)
    n_high = int((work["RiskTier"] == "High Risk").sum())
    n_med = int((work["RiskTier"] == "Medium Risk").sum())
    obs_rate = work[TARGET_COL].mean() * 100
    mean_risk = work["AttritionProbability"].mean() * 100
    high_var_m = work.loc[work["RiskTier"] == "High Risk", "ExpectedLoss"].sum() / 1e6
    reviewed = int(sum(1 for eid in work.loc[work["RiskTier"] == "High Risk", ID_COL] if st.session_state.action_status.get(eid, "Pending Review") != "Pending Review"))

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.markdown(kpi_card("Employees", f"{n_total:,}", f"Observed exit {obs_rate:.1f}%"), unsafe_allow_html=True)
    c2.markdown(kpi_card("Mean Risk", f"{mean_risk:.1f}%", f"Brier {metrics['selected_model']['oof_brier']:.3f}"), unsafe_allow_html=True)
    c3.markdown(kpi_card("High Risk", f"{n_high}", f"{n_high / n_total * 100:.1f}% share", "alert"), unsafe_allow_html=True)
    c4.markdown(kpi_card("Medium Risk", f"{n_med}", f"{n_med / n_total * 100:.1f}% share", "warn"), unsafe_allow_html=True)
    c5.markdown(kpi_card("Risk Exposure", f"${high_var_m:.2f}M", f"{reviewed}/{n_high} actioned"), unsafe_allow_html=True)

    st.write("")
    left_col, right_col = st.columns([1.3, 1.0])
    with left_col:
        fig_dist = px.histogram(
            work,
            x="AttritionProbability",
            color="RiskTier",
            nbins=26,
            category_orders={"RiskTier": TIER_ORDER},
            color_discrete_map=TIER_COLORS,
            labels={"AttritionProbability": "Calibrated Attrition Probability", "RiskTier": "Tier"},
            title="Portfolio Risk Distribution",
        )
        fig_dist.add_vline(
            x=low_thr,
            line_dash="dot",
            line_color="#9AA3B2",
            annotation_text=f"{int(low_thr*100)}%",
            annotation_position="top",
            annotation_yshift=4,
            annotation_font_color="#CBD5E1",
        )
        fig_dist.add_vline(
            x=high_thr,
            line_dash="dot",
            line_color="#FA582D",
            annotation_text=f"{int(high_thr*100)}%",
            annotation_position="top",
            annotation_yshift=4,
            annotation_font_color="#FA582D",
        )
        fig_dist.update_layout(
            bargap=0.06,
            title_text="Portfolio Risk Distribution",
            legend=dict(title_text="", orientation="h", yanchor="top", y=-0.22, xanchor="center", x=0.5),
        )
        st.plotly_chart(apply_dark_layout(fig_dist, height=360, top=62, bottom=76), width="stretch")

    with right_col:
        dept_exp = (
            work.groupby("Department", observed=False)
            .agg(
                HighRisk=("RiskTier", lambda s: int((s == "High Risk").sum())),
                MediumRisk=("RiskTier", lambda s: int((s == "Medium Risk").sum())),
                LowRisk=("RiskTier", lambda s: int((s == "Low Risk").sum())),
            )
            .reset_index()
            .melt(id_vars="Department", var_name="Tier", value_name="Count")
        )
        dept_exp["Tier"] = dept_exp["Tier"].map({"HighRisk": "High Risk", "MediumRisk": "Medium Risk", "LowRisk": "Low Risk"})
        dept_exp["DeptLabel"] = dept_exp["Department"].replace(
            {"Research & Development": "R&D", "Human Resources": "HR", "Sales": "Sales"}
        )
        fig_dept = px.bar(
            dept_exp,
            x="DeptLabel",
            y="Count",
            color="Tier",
            barmode="stack",
            category_orders={"Tier": TIER_ORDER},
            color_discrete_map=TIER_COLORS,
            labels={"DeptLabel": "Department"},
            title="Exposure by Department",
        )
        fig_dept.update_layout(
            title_text="Exposure by Department",
            xaxis_tickangle=0,
            legend=dict(title_text="", orientation="h", yanchor="top", y=-0.22, xanchor="center", x=0.5),
        )
        st.plotly_chart(apply_dark_layout(fig_dept, height=360, top=62, bottom=76), width="stretch")

    st.markdown("#### Priority Queue")
    top8 = work.sort_values("AttritionProbability", ascending=False).head(8)
    for _, row in top8.iterrows():
        q1, q2, q3, q4, q5, q6 = st.columns([0.95, 1.95, 1.1, 1.65, 1.2, 1.15])
        q1.markdown(f"**{row[ID_COL]}**")
        q2.markdown(f"{row['JobRole']} · {row['Department']}")
        q3.markdown(f"{tier_pill(row['RiskTier'])} **{row['RiskScore']:.1f}**", unsafe_allow_html=True)
        q4.markdown(f"{row['RecommendedAction']}")
        q5.markdown(f"{row['Status']}")
        if q6.button("Inspect", key=f"jump_{row[ID_COL]}", width="stretch"):
            st.session_state.selected_emp_id = row[ID_COL]
            st.session_state.nav_page = "Employee Inspector"
            st.rerun()

elif page == "Risk Triage Queue":
    f1, f2, f3, f4 = st.columns([1.4, 1.2, 1.0, 0.9])
    tier_filter = f1.multiselect("Risk Tiers", TIER_ORDER, default=["High Risk", "Medium Risk"])
    search_q = f2.text_input("Search", placeholder="EMP-0458 or role")
    status_filter = f3.multiselect("Status", STATUS_OPTIONS, default=STATUS_OPTIONS)
    ot_only = f4.toggle("OverTime Only", value=False)

    qdf = work.copy()
    if tier_filter:
        qdf = qdf[qdf["RiskTier"].isin(tier_filter)]
    if status_filter:
        qdf = qdf[qdf["Status"].isin(status_filter)]
    if ot_only:
        qdf = qdf[qdf["OverTime"] == "Yes"]
    if search_q.strip():
        sq = search_q.strip().lower()
        qdf = qdf[
            qdf[ID_COL].str.lower().str.contains(sq)
            | qdf["JobRole"].str.lower().str.contains(sq)
            | qdf["Department"].str.lower().str.contains(sq)
        ]
    qdf = qdf.sort_values("AttritionProbability", ascending=False).reset_index(drop=True)

    s1, s2, s3 = st.columns(3)
    s1.markdown(kpi_card("Matching", f"{len(qdf):,}", "Filtered queue"), unsafe_allow_html=True)
    s2.markdown(kpi_card("Exposure", f"${qdf['ExpectedLoss'].sum() / 1e6:.2f}M", f"{repl_mult:.2f}× annual pay", "alert"), unsafe_allow_html=True)
    s3.markdown(kpi_card("Actioned", f"{int((qdf['Status'] != 'Pending Review').sum())}", "Session updates"), unsafe_allow_html=True)

    st.write("")
    if not qdf.empty:
        u1, u2, u3, u4 = st.columns([1.3, 1.5, 1.0, 1.0])
        target_id = u1.selectbox("Employee", qdf[ID_COL].tolist(), key="triage_emp")
        cur_status = st.session_state.action_status.get(target_id, "Pending Review")
        new_status = u2.selectbox("Set Status", STATUS_OPTIONS, index=STATUS_OPTIONS.index(cur_status))
        if u3.button("Save Status", type="primary", width="stretch"):
            st.session_state.action_status[target_id] = new_status
            st.rerun()
        if u4.button("Open Inspector", width="stretch"):
            st.session_state.selected_emp_id = target_id
            st.session_state.nav_page = "Employee Inspector"
            st.rerun()

    show_cols = [
        ID_COL,
        "Department",
        "JobRole",
        "RiskScore",
        "RiskTier",
        "Status",
        "OverTime",
        "MonthlyIncome",
        "ExpectedLoss",
        "RecommendedAction",
        "TopRiskFactors",
    ]
    out_table = qdf[show_cols].copy()
    out_table["ExpectedLoss"] = out_table["ExpectedLoss"].round(0)
    st.dataframe(out_table, width="stretch", height=390, hide_index=True)
    st.download_button(
        "Export CSV",
        data=out_table.to_csv(index=False).encode("utf-8"),
        file_name="attrition_triage_queue.csv",
        mime="text/csv",
    )

elif page == "Employee Inspector":
    emp_list = work.sort_values("AttritionProbability", ascending=False)[ID_COL].tolist()
    sel_id = st.selectbox("Select Employee", emp_list, index=emp_list.index(st.session_state.selected_emp_id))
    st.session_state.selected_emp_id = sel_id

    base_emp = df[df[ID_COL] == sel_id].copy()
    emp = work[work[ID_COL] == sel_id].iloc[0]
    live_base_prob = score_single_row(bundle, base_emp)
    oof_prob = float(emp["AttritionProbability"])
    oof_tier = assign_risk_tier(oof_prob, low_thr, high_thr)

    h1, h2, h3 = st.columns([2.2, 1.0, 1.1])
    with h1:
        st.markdown(f"### {sel_id} · {emp['JobRole']}")
        st.markdown(f"{emp['Department']} &nbsp;·&nbsp; {tier_pill(oof_tier)} &nbsp;·&nbsp; {emp['Status']}", unsafe_allow_html=True)
    with h2:
        st.markdown(kpi_card("Risk Score", f"{oof_prob * 100:.1f}", "Out-of-fold", "alert" if oof_tier == "High Risk" else "warn" if oof_tier == "Medium Risk" else ""), unsafe_allow_html=True)
    with h3:
        st.markdown(kpi_card("Exposure", f"${emp['ExpectedLoss']:,.0f}", f"{repl_mult:.2f}× annual pay"), unsafe_allow_html=True)

    st.write("")
    p_cols = st.columns(6)
    p_cols[0].markdown(kpi_card("Age", f"{int(emp['Age'])}", str(emp["MaritalStatus"])), unsafe_allow_html=True)
    p_cols[1].markdown(kpi_card("Monthly Pay", f"${int(emp['MonthlyIncome']):,}", f"Level {int(emp['JobLevel'])}"), unsafe_allow_html=True)
    p_cols[2].markdown(kpi_card("Tenure", f"{int(emp['YearsAtCompany'])}y", f"Exp {int(emp['TotalWorkingYears'])}y"), unsafe_allow_html=True)
    p_cols[3].markdown(kpi_card("Since Promo", f"{int(emp['YearsSinceLastPromotion'])}y", f"Ratio {float(emp['PromotionDelayRatio']):.2f}"), unsafe_allow_html=True)
    p_cols[4].markdown(kpi_card("OverTime", str(emp["OverTime"]), str(emp["BusinessTravel"]).replace("_", " ")), unsafe_allow_html=True)
    p_cols[5].markdown(kpi_card("Engagement", f"{float(emp['EngagementComposite']):.2f}/4", f"WLB {int(emp['WorkLifeBalance'])}/4"), unsafe_allow_html=True)

    st.write("")
    col_l, col_r = st.columns([1.0, 1.35])
    with col_l:
        fig_gauge = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=oof_prob * 100,
                number={"suffix": "%", "font": {"color": "#FFFFFF"}},
                gauge={
                    "axis": {"range": [0, 100], "tickcolor": "#B9B9B9"},
                    "bar": {"color": TIER_COLORS[oof_tier]},
                    "bgcolor": "#141414",
                    "bordercolor": "#353535",
                    "steps": [
                        {"range": [0, low_thr * 100], "color": "rgba(0, 150, 181, 0.22)"},
                        {"range": [low_thr * 100, high_thr * 100], "color": "rgba(210, 166, 0, 0.18)"},
                        {"range": [high_thr * 100, 100], "color": "rgba(250, 88, 45, 0.22)"},
                    ],
                    "threshold": {"line": {"color": "#FFFFFF", "width": 2}, "value": oof_prob * 100},
                },
                title={"text": "Attrition Risk Score", "font": {"size": 13.5, "color": "#FFFFFF"}},
            )
        )
        st.plotly_chart(apply_dark_layout(fig_gauge, height=260, top=56, bottom=16, right=28), width="stretch")
        st.markdown(
            f'<div class="action-note"><strong>Risk Drivers:</strong> {emp["TopRiskFactors"]}<br>'
            f'<strong>Protective:</strong> {emp["TopProtectiveFactors"]}<br>'
            f'<strong>Suggested Action:</strong> {emp["RecommendedAction"]}</div>',
            unsafe_allow_html=True,
        )

    with col_r:
        emp_contrib = compute_single_contributions(bundle, base_emp).head(10).sort_values("ImpactPP")
        fig_loc = go.Figure(
            go.Bar(
                x=emp_contrib["ImpactPP"],
                y=emp_contrib["Feature"],
                orientation="h",
                marker_color=["#FA582D" if v > 0 else "#0096B5" for v in emp_contrib["ImpactPP"]],
                text=[f"{v:+.1f}pp" for v in emp_contrib["ImpactPP"]],
                textposition="outside",
                cliponaxis=False,
            )
        )
        fig_loc.update_layout(title_text="Local Factor Contributions", xaxis_title="Probability shift (pp)")
        st.plotly_chart(apply_dark_layout(fig_loc, height=360, top=56, bottom=44, right=68), width="stretch")

    st.divider()
    st.markdown("#### What-If Simulator")

    if st.session_state.sim_overrides.get("emp_id") != sel_id:
        st.session_state.sim_overrides = {
            "emp_id": sel_id,
            "OverTime": str(base_emp["OverTime"].iloc[0]),
            "BusinessTravel": str(base_emp["BusinessTravel"].iloc[0]),
            "MonthlyIncome": int(base_emp["MonthlyIncome"].iloc[0]),
            "YearsSinceLastPromotion": int(base_emp["YearsSinceLastPromotion"].iloc[0]),
            "JobSatisfaction": int(base_emp["JobSatisfaction"].iloc[0]),
            "EnvironmentSatisfaction": int(base_emp["EnvironmentSatisfaction"].iloc[0]),
            "WorkLifeBalance": int(base_emp["WorkLifeBalance"].iloc[0]),
            "StockOptionLevel": int(base_emp["StockOptionLevel"].iloc[0]),
        }

    pb1, pb2, pb3, pb4 = st.columns(4)
    if pb1.button("Remove OverTime", width="stretch"):
        st.session_state.sim_overrides["OverTime"] = "No"
        st.session_state.sim_overrides["WorkLifeBalance"] = min(4, max(3, st.session_state.sim_overrides["WorkLifeBalance"]))
        st.rerun()
    if pb2.button("Promote + 15% Raise", width="stretch"):
        st.session_state.sim_overrides["YearsSinceLastPromotion"] = 0
        st.session_state.sim_overrides["MonthlyIncome"] = min(20000, int(round(int(base_emp["MonthlyIncome"].iloc[0]) * 1.15 / 250) * 250))
        st.session_state.sim_overrides["StockOptionLevel"] = min(3, max(1, int(base_emp["StockOptionLevel"].iloc[0]) + 1))
        st.rerun()
    if pb3.button("Full Retention Plan", width="stretch"):
        st.session_state.sim_overrides.update(
            {
                "OverTime": "No",
                "BusinessTravel": "Travel_Rarely" if base_emp["BusinessTravel"].iloc[0] == "Travel_Frequently" else str(base_emp["BusinessTravel"].iloc[0]),
                "MonthlyIncome": min(20000, int(round(int(base_emp["MonthlyIncome"].iloc[0]) * 1.15 / 250) * 250)),
                "YearsSinceLastPromotion": 0,
                "JobSatisfaction": 4,
                "EnvironmentSatisfaction": 4,
                "WorkLifeBalance": 4,
                "StockOptionLevel": max(1, int(base_emp["StockOptionLevel"].iloc[0])),
            }
        )
        st.rerun()
    if pb4.button("Reset", width="stretch"):
        st.session_state.sim_overrides["emp_id"] = None
        st.rerun()

    ov = st.session_state.sim_overrides
    w1, w2, w3, w4 = st.columns(4)
    ov["OverTime"] = w1.selectbox("OverTime", ["No", "Yes"], index=0 if ov["OverTime"] == "No" else 1)
    travel_opts = ["Non-Travel", "Travel_Rarely", "Travel_Frequently"]
    ov["BusinessTravel"] = w2.selectbox("Business Travel", travel_opts, index=travel_opts.index(ov["BusinessTravel"]))
    ov["MonthlyIncome"] = w3.slider("Monthly Income ($)", 1000, 20000, int(ov["MonthlyIncome"]), 250)
    ov["YearsSinceLastPromotion"] = w4.slider("Years Since Promotion", 0, 15, int(ov["YearsSinceLastPromotion"]))

    w5, w6, w7, w8 = st.columns(4)
    ov["JobSatisfaction"] = w5.slider("Job Satisfaction", 1, 4, int(ov["JobSatisfaction"]))
    ov["EnvironmentSatisfaction"] = w6.slider("Environment Satisfaction", 1, 4, int(ov["EnvironmentSatisfaction"]))
    ov["WorkLifeBalance"] = w7.slider("Work-Life Balance", 1, 4, int(ov["WorkLifeBalance"]))
    ov["StockOptionLevel"] = w8.slider("Stock Option Level", 0, 3, int(ov["StockOptionLevel"]))

    sim_emp = base_emp.copy()
    for k, val in ov.items():
        if k != "emp_id":
            sim_emp[k] = val
    sim_prob = score_single_row(bundle, sim_emp)
    sim_tier = assign_risk_tier(sim_prob, low_thr, high_thr)
    delta_pp = (sim_prob - live_base_prob) * 100.0
    saved_val = (live_base_prob - sim_prob) * float(base_emp["MonthlyIncome"].iloc[0]) * 12 * repl_mult

    r1, r2, r3, r4 = st.columns(4)
    r1.markdown(kpi_card("Baseline", f"{live_base_prob * 100:.1f}%", assign_risk_tier(live_base_prob, low_thr, high_thr)), unsafe_allow_html=True)
    r2.markdown(kpi_card("Simulated", f"{sim_prob * 100:.1f}%", f"{delta_pp:+.1f} pp", "alert" if delta_pp > 0 else ""), unsafe_allow_html=True)
    r3.markdown(kpi_card("Projected Tier", sim_tier, "At current cutoffs", "alert" if sim_tier == "High Risk" else "warn" if sim_tier == "Medium Risk" else ""), unsafe_allow_html=True)
    r4.markdown(kpi_card("Cost Avoided", f"${saved_val:,.0f}", f"{repl_mult:.2f}× annual pay"), unsafe_allow_html=True)

else:
    dept_tbl = (
        work.groupby("Department", observed=False)
        .agg(
            Employees=(ID_COL, "count"),
            ObservedAttritionPct=(TARGET_COL, lambda s: round(s.mean() * 100, 1)),
            MeanRiskPct=("AttritionProbability", lambda s: round(s.mean() * 100, 1)),
            HighRiskCount=("RiskTier", lambda s: int((s == "High Risk").sum())),
            ExposureUSD=("ExpectedLoss", lambda s: round(s.sum(), 0)),
        )
        .reset_index()
    )
    st.markdown("#### Department Summary")
    st.dataframe(dept_tbl, width="stretch", hide_index=True)

    m1, m2 = st.columns([1.1, 1.2])
    with m1:
        heat = (
            work.groupby(["JobRole", "Department"], observed=False)["AttritionProbability"]
            .mean()
            .unstack()
            * 100
        )
        fig_heat = px.imshow(
            heat,
            text_auto=".1f",
            color_continuous_scale=["#1A1A1A", "#0096B5", "#D2A600", "#FA582D"],
            aspect="auto",
            labels={"color": "Risk (%)"},
            title="Mean Risk (%) by Role × Dept",
        )
        st.plotly_chart(apply_dark_layout(fig_heat, height=430, top=58, bottom=46), width="stretch")

    with m2:
        role_sum = (
            work.groupby("JobRole", observed=False)
            .agg(
                ObservedPct=(TARGET_COL, lambda s: s.mean() * 100),
                PredictedPct=("AttritionProbability", lambda s: s.mean() * 100),
            )
            .sort_values("PredictedPct", ascending=True)
            .reset_index()
        )
        fig_role = go.Figure()
        fig_role.add_bar(y=role_sum["JobRole"], x=role_sum["ObservedPct"], orientation="h", name="Observed (%)", marker_color="#0096B5")
        fig_role.add_bar(y=role_sum["JobRole"], x=role_sum["PredictedPct"], orientation="h", name="Predicted (%)", marker_color="#FA582D")
        fig_role.update_layout(
            barmode="group",
            title_text="Observed vs. Predicted Risk by Role",
            xaxis_title="Rate / Probability (%)",
            legend=dict(title_text="", orientation="h", yanchor="top", y=-0.27, xanchor="center", x=0.5),
        )
        st.plotly_chart(apply_dark_layout(fig_role, height=430, top=58, bottom=88), width="stretch")

    d1, d2 = st.columns([1.05, 1.15])
    with d1:
        ot_heat = (
            work.groupby(["OverTime", "BusinessTravel"], observed=False)["AttritionProbability"]
            .mean()
            .unstack()
            * 100
        )
        fig_ot = px.imshow(
            ot_heat,
            text_auto=".1f",
            color_continuous_scale=["#1A1A1A", "#D2A600", "#FA582D"],
            aspect="auto",
            labels={"color": "Risk (%)"},
            title="OverTime × Travel Risk Matrix (%)",
        )
        st.plotly_chart(apply_dark_layout(fig_ot, height=340, top=58, bottom=46), width="stretch")

    with d2:
        imp_df = pd.DataFrame(metrics["permutation_importance"][:12]).sort_values("mean", ascending=True)
        fig_imp = go.Figure(
            go.Bar(
                x=imp_df["mean"],
                y=imp_df["feature"],
                orientation="h",
                marker_color="#FA582D",
                error_x=dict(type="data", array=imp_df["std"], visible=True, color="#B9B9B9"),
            )
        )
        fig_imp.update_layout(title_text="Top 12 Feature Importance", xaxis_title="Drop in ROC-AUC")
        st.plotly_chart(apply_dark_layout(fig_imp, height=340, top=58, bottom=46), width="stretch")

    with st.expander("Model Validation & Benchmark"):
        comp_df = pd.DataFrame(
            [
                {
                    "Model": r["model"],
                    "CV ROC-AUC": round(r["cv_roc_auc"], 3),
                    "Test ROC-AUC": round(r["test_roc_auc"], 3),
                    "PR-AUC": round(r["test_pr_auc"], 3),
                    "Precision": round(r["test_precision"], 3),
                    "Recall": round(r["test_recall"], 3),
                    "F1": round(r["test_f1"], 3),
                    "Brier": round(r["test_brier"], 3),
                }
                for r in metrics["model_comparison"]
            ]
        ).sort_values("CV ROC-AUC", ascending=False)
        st.dataframe(comp_df, width="stretch", hide_index=True)

        tv_df = pd.DataFrame(
            [
                {
                    "Risk Tier": t["tier"],
                    "Employees": t["count"],
                    "Share (%)": round(t["share"] * 100, 1),
                    "Mean Pred (%)": round(t["mean_predicted_prob"] * 100, 1),
                    "Observed (%)": round(t["empirical_attrition_rate"] * 100, 1),
                }
                for t in metrics["tier_validation"]
            ]
        )
        st.dataframe(tv_df, width="stretch", hide_index=True)
