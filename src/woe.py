"""
woe.py — Weight of Evidence & Information Value
------------------------------------------------
The classic banking approach to feature engineering.

Learning notes (Tahsin):
- WoE_i = ln( %good_i / %bad_i ) for each bin i of a variable.
  Positive WoE  -> bin is safer than average.
  Negative WoE  -> bin is riskier than average.
- IV = sum over bins of (%good - %bad) * WoE.
  Rule of thumb:  IV < 0.02 useless | 0.02-0.1 weak |
                  0.1-0.3 medium    | 0.3-0.5 strong | >0.5 suspicious
- Why banks love it: it makes ANY variable comparable, handles
  non-linearity, and keeps logistic regression fully explainable
  to regulators (BDDK / ECB).
"""

import numpy as np
import pandas as pd

EPS = 1e-6


def woe_table(df: pd.DataFrame, feature: str, target: str,
              bins: int = 5) -> pd.DataFrame:
    """Bin a variable (quantile bins) and compute WoE + IV per bin."""
    x = df[feature]
    if x.nunique() > bins:
        binned = pd.qcut(x, q=bins, duplicates="drop")
    else:
        binned = x.astype("category")
    g = df.groupby(binned, observed=True)[target].agg(["count", "sum"])
    g.columns = ["total", "bad"]
    g["good"] = g["total"] - g["bad"]
    g["pct_good"] = g["good"] / max(g["good"].sum(), 1) + EPS
    g["pct_bad"] = g["bad"] / max(g["bad"].sum(), 1) + EPS
    g["woe"] = np.log(g["pct_good"] / g["pct_bad"])
    g["iv_part"] = (g["pct_good"] - g["pct_bad"]) * g["woe"]
    return g


def iv_report(df: pd.DataFrame, features: list, target: str) -> pd.DataFrame:
    """IV for every feature, sorted — the variable-selection story."""
    rows = []
    for f in features:
        try:
            iv = woe_table(df, f, target)["iv_part"].sum()
        except Exception:
            iv = np.nan
        rows.append({"feature": f, "IV": round(float(iv), 4)})
    rep = pd.DataFrame(rows).sort_values("IV", ascending=False)
    rep["verdict"] = pd.cut(
        rep["IV"], [-np.inf, 0.02, 0.1, 0.3, 0.5, np.inf],
        labels=["drop", "weak", "medium", "strong", "check-leak"])
    return rep.reset_index(drop=True)


if __name__ == "__main__":
    from data import load, clean, FEATURES, TARGET
    df = clean(load())
    feats = FEATURES + ["income_missing"]
    print(iv_report(df, feats, TARGET).to_string(index=False))
