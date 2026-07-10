"""
app.py — Credit Risk Monitor (Streamlit dashboard)
---------------------------------------------------
Run:  streamlit run app.py
Left panel: customer inputs -> Right panel: PD, decision, reason codes.
Stress-test expander: illustrative macro multipliers (NOT calibrated —
see README honesty note).
"""

import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

import sys
sys.path.append(str(Path(__file__).resolve().parent / "src"))
from train import reason_codes, ALL_FEATURES, train_all, MODELS_DIR

st.set_page_config(page_title="Credit Risk Monitor", layout="wide")

# ---------- Model loading (train on first run) ----------
@st.cache_resource
def get_models():
    if not (MODELS_DIR / "logreg.joblib").exists():
        train_all(save=True)
    bundle = joblib.load(MODELS_DIR / "logreg.joblib")
    metrics = json.loads((MODELS_DIR / "metrics.json").read_text())
    gbm = None
    gbm_path = MODELS_DIR / "lightgbm.joblib"
    if gbm_path.exists():
        gbm = joblib.load(gbm_path)
    return bundle, gbm, metrics

bundle, gbm, metrics = get_models()

st.title("Credit Risk Monitor — PD Dashboard")
st.caption("IFRS 9 / ECL-inspired demo · Logistic Regression (regulatory "
           "baseline) vs LightGBM (AI benchmark) · Educational project")

left, right = st.columns([1, 1.4])

# ---------- Left: customer input form ----------
with left:
    st.subheader("Customer profile")
    age = st.slider("Age", 21, 85, 38)
    income = st.number_input("Monthly income", 0, 200000, 8000, step=500)
    util = st.slider("Credit line utilization (0-1.3)", 0.0, 1.3, 0.35, 0.05)
    debt = st.slider("Debt ratio", 0.0, 3.0, 0.45, 0.05)
    open_lines = st.slider("Open credit lines & loans", 0, 30, 7)
    re_loans = st.slider("Real-estate loans", 0, 10, 1)
    late30 = st.slider("Late 30-59 days (count)", 0, 10, 0)
    late60 = st.slider("Late 60-89 days (count)", 0, 10, 0)
    late90 = st.slider("Late 90+ days (count)", 0, 10, 0)
    deps = st.slider("Dependents", 0, 8, 1)

row = pd.Series({
    "RevolvingUtilizationOfUnsecuredLines": util,
    "age": age,
    "NumberOfTime30-59DaysPastDueNotWorse": late30,
    "DebtRatio": debt,
    "MonthlyIncome": income,
    "NumberOfOpenCreditLinesAndLoans": open_lines,
    "NumberOfTimes90DaysLate": late90,
    "NumberRealEstateLoansOrLines": re_loans,
    "NumberOfTime60-89DaysPastDueNotWorse": late60,
    "NumberOfDependents": deps,
    "income_missing": 0,
})

# ---------- PD computation ----------
lr, scaler = bundle["model"], bundle["scaler"]
pd_lr = float(lr.predict_proba(
    scaler.transform(row[ALL_FEATURES].to_frame().T))[:, 1][0])
pd_gbm = (float(gbm.predict_proba(row[ALL_FEATURES].to_frame().T)[:, 1][0])
          if gbm is not None else None)

# ---------- Stress test (illustrative!) ----------
with left:
    st.subheader("Macro stress test")
    st.caption("Illustrative elasticities — NOT calibrated. "
               "Shows mechanism, not forecast.")
    fx = st.slider("FX shock (%)", 0, 100, 0, 5)
    infl = st.slider("Inflation shock (pp)", 0, 50, 0, 5)
    unemp = st.slider("Unemployment shock (pp)", 0, 10, 0, 1)

stress_mult = 1 + 0.004 * fx + 0.006 * infl + 0.03 * unemp
pd_stressed = min(pd_lr * stress_mult, 0.99)

# ---------- Right: decision panel ----------
with right:
    st.subheader("Model outputs")
    c1, c2, c3 = st.columns(3)
    c1.metric("PD — Logistic Regression", f"{pd_lr:.1%}")
    c2.metric("PD — LightGBM",
              f"{pd_gbm:.1%}" if pd_gbm is not None else "n/a")
    c3.metric("PD — stressed (LR)", f"{pd_stressed:.1%}",
              delta=f"x{stress_mult:.2f}", delta_color="inverse")

    THRESHOLD = 0.20  # demo cut-off; in reality set by risk appetite
    decision = "REJECT" if pd_stressed >= THRESHOLD else "APPROVE"
    color = "#c0392b" if decision == "REJECT" else "#1e8449"
    st.markdown(
        f"<div style='background:{color};color:white;padding:18px;"
        f"border-radius:10px;text-align:center;font-size:30px;"
        f"font-weight:700'>{decision}</div>", unsafe_allow_html=True)
    st.caption(f"Demo threshold: PD ≥ {THRESHOLD:.0%} → reject "
               "(in practice set by the bank's risk appetite).")

    st.subheader("Why? — plain-language reason codes")
    for r in reason_codes(bundle, row):
        st.markdown(f"- {r}")

    st.subheader("Model benchmark (test set)")
    st.dataframe(pd.DataFrame(metrics).T)

    st.caption("Regulatory story: LR stays explainable for BDDK/ECB "
               "review; LightGBM shows the AI headroom. "
               "Gini = 2·AUC − 1.")
