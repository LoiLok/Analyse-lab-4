"""Подготовка Census Income и общие функции оценки."""
from pathlib import Path
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split

BASE = Path(__file__).resolve().parent
NUMERIC = ["age", "fnlwgt", "education_num", "capital_gain", "capital_loss", "hours_per_week"]


def load_data(path=None):
    df = pd.read_csv(path or BASE / "census_income.csv", skipinitialspace=True)
    y = df.pop("income").astype(str).str.strip().str.rstrip(".")
    if not y.isin(["<=50K", ">50K"]).all():
        raise ValueError("Unknown income label")
    for col in df:
        if col in NUMERIC:
            df[col] = pd.to_numeric(df[col], errors="raise")
        else:
            df[col] = df[col].fillna("?").astype(str).str.strip()
    if df.isna().any().any():
        raise ValueError("Missing numeric values")
    return df, (y == ">50K").astype(int).to_numpy()


def split_data(X, y, train_share=0.8, seed=42):
    if not 0 < train_share < 1:
        raise ValueError("train_share must be between 0 and 1")
    return train_test_split(X, y, train_size=train_share, stratify=y, random_state=seed)


def metrics(y, pred):
    return dict(accuracy=float(accuracy_score(y, pred)),
                precision=float(precision_score(y, pred, zero_division=0)),
                recall=float(recall_score(y, pred, zero_division=0)),
                f1=float(f1_score(y, pred, zero_division=0)))
