"""
train.py — PD model training & benchmark
-----------------------------------------
Two models, one story:
1. Logistic Regression  -> the regulator-friendly, explainable baseline.
2. LightGBM             -> the modern benchmark showing AI headroom.

Learning notes (Tahsin):
- We evaluate with AUC-ROC and Gini (= 2*AUC - 1), never accuracy.
- Class imbalance handled via class_weight / scale_pos_weight —
  NOT SMOTE. Interview answer: "SMOTE creates synthetic customers;
  weighting keeps the data real and the probabilities calibratable."
- Stratified split preserves the default rate in train and test.
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from data import load, clean, FEATURES, TARGET

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
MODELS_DIR.mkdir(exist_ok=True)

ALL_FEATURES = FEATURES + ["income_missing"]


def train_all(save: bool = True) -> dict:
    df = clean(load())
    X, y = df[ALL_FEATURES], df[TARGET]
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=42)

    results = {}

    # ---- Model 1: Logistic Regression (regulatory baseline) ----
    scaler = StandardScaler().fit(X_tr)
    lr = LogisticRegression(class_weight="balanced", max_iter=2000)
    lr.fit(scaler.transform(X_tr), y_tr)
    p_lr = lr.predict_proba(scaler.transform(X_te))[:, 1]
    auc_lr = roc_auc_score(y_te, p_lr)
    results["logistic_regression"] = {
        "auc": round(float(auc_lr), 4),
        "gini": round(float(2 * auc_lr - 1), 4),
    }

    # ---- Model 2: LightGBM (AI benchmark) ----
    try:
        import lightgbm as lgb
        spw = float((y_tr == 0).sum() / max((y_tr == 1).sum(), 1))
        gbm = lgb.LGBMClassifier(
            n_estimators=400, learning_rate=0.05, num_leaves=31,
            scale_pos_weight=spw, random_state=42, verbose=-1)
        gbm.fit(X_tr, y_tr)
        p_gbm = gbm.predict_proba(X_te)[:, 1]
        auc_gbm = roc_auc_score(y_te, p_gbm)
        results["lightgbm"] = {
            "auc": round(float(auc_gbm), 4),
            "gini": round(float(2 * auc_gbm - 1), 4),
        }
        if save:
            joblib.dump(gbm, MODELS_DIR / "lightgbm.joblib")
    except ImportError:
        results["lightgbm"] = "not installed — pip install lightgbm"

    if save:
        joblib.dump({"model": lr, "scaler": scaler,
                     "features": ALL_FEATURES},
                    MODELS_DIR / "logreg.joblib")
        (MODELS_DIR / "metrics.json").write_text(json.dumps(results, indent=2))

    return results


def reason_codes(model_bundle: dict, x_row: pd.Series, top_n: int = 3):
    """Plain-language reason codes — the explainability signature.

    For LR: contribution of each feature = coefficient * scaled value.
    The top positive contributions are 'reasons for risk'.
    """
    lr, scaler, feats = (model_bundle["model"], model_bundle["scaler"],
                         model_bundle["features"])
    xs = scaler.transform(x_row[feats].to_frame().T)[0]
    contrib = lr.coef_[0] * xs
    order = np.argsort(contrib)[::-1]
    labels = {
        "RevolvingUtilizationOfUnsecuredLines": "High credit card / credit line utilization",
        "age": "Age profile",
        "NumberOfTime30-59DaysPastDueNotWorse": "Recent short-term late payments (30-59 days)",
        "DebtRatio": "High debt-to-income ratio",
        "MonthlyIncome": "Income level",
        "NumberOfOpenCreditLinesAndLoans": "Number of open credit lines",
        "NumberOfTimes90DaysLate": "Serious late payments (90+ days)",
        "NumberRealEstateLoansOrLines": "Real-estate loan exposure",
        "NumberOfTime60-89DaysPastDueNotWorse": "Late payments (60-89 days)",
        "NumberOfDependents": "Number of dependents",
        "income_missing": "Income not declared",
    }
    out = []
    for i in order[:top_n]:
        if contrib[i] > 0:
            out.append(labels.get(feats[i], feats[i]))
    return out or ["No dominant risk driver — profile near portfolio average"]


if __name__ == "__main__":
    print(json.dumps(train_all(), indent=2))
