from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

RANDOM_STATE = 42
TARGET = "Churn"
DROP_COLS = ["customerID"]
COST_FN = 500.0
COST_FP = 50.0


def project_paths():
    root = Path(__file__).resolve().parents[1]
    return {
        "root": root,
        "data": root / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv",
        "outputs": root / "outputs",
    }


def load_raw(path=None):
    paths = project_paths()
    csv_path = Path(path) if path else paths["data"]
    return pd.read_csv(csv_path)


def clean_data(df):
    df = df.copy()
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"] = df["TotalCharges"].fillna(0.0)
    if "customerID" in df.columns:
        df = df.drop(columns=DROP_COLS)
    df[TARGET] = df[TARGET].map({"No": 0, "Yes": 1}).astype(int)
    return df


def add_tenure_band(df):
    df = df.copy()
    bins = [0, 12, 24, 48, 72]
    labels = ["0-12", "13-24", "25-48", "49-72"]
    df["tenure_band"] = pd.cut(df["tenure"], bins=bins, labels=labels, include_lowest=True)
    return df


def split_features_target(df):
    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    return X, y


def get_feature_types(X):
    categorical = X.select_dtypes(include=["object", "category"]).columns.tolist()
    numeric = [c for c in X.columns if c not in categorical]
    return numeric, categorical


def make_train_holdout(X, y, test_size=0.2, random_state=RANDOM_STATE):
    return train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
