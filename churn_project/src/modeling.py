import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE

try:
    from xgboost import XGBClassifier
except Exception:  # optional at import time
    XGBClassifier = None

from .data import RANDOM_STATE


def build_preprocessor(numeric, categorical, scale_numeric=False):
    num_steps = [("scaler", StandardScaler())] if scale_numeric else [("passthrough", "passthrough")]
    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(num_steps), numeric),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
        ]
    )


def make_model(name, random_state=RANDOM_STATE, scale_pos_weight=1.0):
    if name == "Logistic Regression":
        return LogisticRegression(max_iter=1000, random_state=random_state)
    if name == "Random Forest":
        return RandomForestClassifier(
            n_estimators=300, random_state=random_state, n_jobs=-1
        )
    if name == "XGBoost":
        if XGBClassifier is None:
            raise ImportError("xgboost is not installed")
        return XGBClassifier(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            random_state=random_state,
            n_jobs=-1,
        )
    raise ValueError(f"Unknown model: {name}")


def build_pipeline(model_name, numeric, categorical, strategy="class_weight", random_state=RANDOM_STATE, y_train=None):
    scale_numeric = model_name == "Logistic Regression"
    preprocessor = build_preprocessor(numeric, categorical, scale_numeric=scale_numeric)
    model = make_model(model_name, random_state=random_state)

    if strategy == "class_weight":
        if model_name == "Logistic Regression":
            model.set_params(class_weight="balanced")
        elif model_name == "Random Forest":
            model.set_params(class_weight="balanced")
        elif model_name == "XGBoost":
            if y_train is None:
                raise ValueError("y_train required for XGBoost class_weight")
            neg, pos = np.bincount(y_train)
            model.set_params(scale_pos_weight=float(neg / max(pos, 1)))
        return Pipeline([("preprocess", preprocessor), ("model", model)])

    if strategy == "smote":
        # SMOTE only inside training pipeline/folds; no class weights here.
        smote = SMOTE(random_state=random_state)
        return ImbPipeline([("preprocess", preprocessor), ("smote", smote), ("model", model)])

    raise ValueError(f"Unknown strategy: {strategy}")
