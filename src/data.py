"""
data.py — Data loading & preparation
--------------------------------------
Primary source: Kaggle "Give Me Some Credit" (cs-training.csv in /data).
Fallback: a synthetic-but-realistic generator so the pipeline runs
end-to-end even before the real data is downloaded.

Learning notes (Tahsin):
- Target = SeriousDlqin2yrs (1 = defaulted within 2 years, 0 = paid).
- Real credit data is heavily IMBALANCED (~7% positives here) — this is
  why accuracy is a useless metric and we use AUC/Gini instead.
"""

import numpy as np
import pandas as pd
from pathlib import Path

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "cs-training.csv"

TARGET = "SeriousDlqin2yrs"

FEATURES = [
    "RevolvingUtilizationOfUnsecuredLines",
    "age",
    "NumberOfTime30-59DaysPastDueNotWorse",
    "DebtRatio",
    "MonthlyIncome",
    "NumberOfOpenCreditLinesAndLoans",
    "NumberOfTimes90DaysLate",
    "NumberRealEstateLoansOrLines",
    "NumberOfTime60-89DaysPastDueNotWorse",
    "NumberOfDependents",
]


def _synthetic(n: int = 20000, seed: int = 42) -> pd.DataFrame:
    """Generate realistic synthetic credit data (fallback only).

    The coefficients below are hand-set so that late payments and high
    utilization genuinely drive default probability — the model has a
    real signal to learn.
    """
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "RevolvingUtilizationOfUnsecuredLines": rng.beta(1.2, 3.0, n) * 1.3,
        "age": rng.integers(21, 85, n),
        "NumberOfTime30-59DaysPastDueNotWorse": rng.poisson(0.35, n),
        "DebtRatio": rng.gamma(2.0, 0.25, n),
        "MonthlyIncome": rng.lognormal(8.6, 0.6, n).round(0),
        "NumberOfOpenCreditLinesAndLoans": rng.poisson(8, n),
        "NumberOfTimes90DaysLate": rng.poisson(0.12, n),
        "NumberRealEstateLoansOrLines": rng.poisson(1.0, n),
        "NumberOfTime60-89DaysPastDueNotWorse": rng.poisson(0.1, n),
        "NumberOfDependents": rng.poisson(0.8, n),
    })
    # Latent default score: late payments dominate, then utilization,
    # then debt ratio; age and income are protective.
    z = (
        -3.2
        + 1.10 * df["NumberOfTimes90DaysLate"].clip(0, 5)
        + 0.55 * df["NumberOfTime30-59DaysPastDueNotWorse"].clip(0, 5)
        + 0.50 * df["NumberOfTime60-89DaysPastDueNotWorse"].clip(0, 5)
        + 1.60 * df["RevolvingUtilizationOfUnsecuredLines"].clip(0, 1.3)
        + 0.25 * df["DebtRatio"].clip(0, 3)
        - 0.018 * (df["age"] - 21)
        - 0.15 * np.log1p(df["MonthlyIncome"]) / 10
    )
    p = 1 / (1 + np.exp(-z))
    df[TARGET] = (rng.uniform(0, 1, n) < p).astype(int)
    # Inject missing values like the real dataset (income, dependents)
    miss_inc = rng.uniform(0, 1, n) < 0.198
    miss_dep = rng.uniform(0, 1, n) < 0.026
    df.loc[miss_inc, "MonthlyIncome"] = np.nan
    df.loc[miss_dep, "NumberOfDependents"] = np.nan
    return df


def load(verbose: bool = True) -> pd.DataFrame:
    """Load Kaggle CSV if present, otherwise synthetic fallback."""
    if DATA_PATH.exists():
        df = pd.read_csv(DATA_PATH, index_col=0)
        src = "Kaggle: Give Me Some Credit"
    else:
        df = _synthetic()
        src = "SYNTHETIC fallback (download cs-training.csv into /data)"
    if verbose:
        print(f"[data] source: {src} | rows: {len(df):,} | "
              f"default rate: {df[TARGET].mean():.2%}")
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Minimal, documented cleaning — every decision is a talking point.

    1. MonthlyIncome: ~20% missing → median imputation + missing flag.
       (The *fact of being missing* can itself carry credit signal.)
    2. NumberOfDependents: few missing → fill with 0.
    3. age == 0 rows (data errors in the real set) → drop.
    4. Cap absurd utilization outliers at the 99th percentile.
    """
    df = df.copy()
    df["income_missing"] = df["MonthlyIncome"].isna().astype(int)
    df["MonthlyIncome"] = df["MonthlyIncome"].fillna(df["MonthlyIncome"].median())
    df["NumberOfDependents"] = df["NumberOfDependents"].fillna(0)
    df = df[df["age"] > 0]
    cap = df["RevolvingUtilizationOfUnsecuredLines"].quantile(0.99)
    df["RevolvingUtilizationOfUnsecuredLines"] = df[
        "RevolvingUtilizationOfUnsecuredLines"].clip(upper=cap)
    return df


if __name__ == "__main__":
    df = clean(load())
    print(df.describe().T[["mean", "std", "min", "max"]].round(2))
