import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix, roc_curve
)
from sklearn.model_selection import StratifiedKFold, cross_validate, cross_val_predict

from .data import COST_FN, COST_FP, RANDOM_STATE
from .modeling import build_pipeline


def compute_metrics(y_true, y_pred, y_prob):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_prob),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def expected_cost(y_true=None, y_pred=None, fn_cost=COST_FN, fp_cost=COST_FP, tn=0, fp=0, fn=0, tp=0):
    if y_true is not None and y_pred is not None:
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return float(fn * fn_cost + fp * fp_cost)


def baseline_predict_none(n):
    return np.zeros(n, dtype=int)


def evaluate_baseline(y):
    y_pred = baseline_predict_none(len(y))
    y_prob = np.zeros(len(y), dtype=float)
    m = compute_metrics(y, y_pred, y_prob)
    m["expected_cost_fn500_fp50"] = expected_cost(y, y_pred)
    return m


def cv_evaluate(model_name, strategy, X, y, numeric, categorical, random_state=RANDOM_STATE):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    pipe = build_pipeline(model_name, numeric, categorical, strategy=strategy, random_state=random_state, y_train=y)
    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc",
    }
    scores = cross_validate(pipe, X, y, cv=cv, scoring=scoring, n_jobs=-1)
    row = {"model": model_name, "strategy": strategy}
    for k in scoring:
        row[f"cv_{k}_mean"] = float(scores[f"test_{k}"].mean())
        row[f"cv_{k}_std"] = float(scores[f"test_{k}"].std())
    # OOF probabilities for ROC curve display (train CV only)
    oof_prob = cross_val_predict(pipe, X, y, cv=cv, method="predict_proba", n_jobs=-1)[:, 1]
    fpr, tpr, _ = roc_curve(y, oof_prob)
    row["_oof_fpr"] = fpr
    row["_oof_tpr"] = tpr
    row["_oof_auc"] = float(roc_auc_score(y, oof_prob))
    return row


def fit_and_evaluate_holdout(model_name, strategy, X_train, y_train, X_test, y_test, numeric, categorical, random_state=RANDOM_STATE, threshold=0.5):
    pipe = build_pipeline(model_name, numeric, categorical, strategy=strategy, random_state=random_state, y_train=y_train)
    pipe.fit(X_train, y_train)
    prob = pipe.predict_proba(X_test)[:, 1]
    pred = (prob >= threshold).astype(int)
    m = compute_metrics(y_test, pred, prob)
    m["expected_cost_fn500_fp50"] = expected_cost(y_test, pred)
    m["model"] = model_name
    m["strategy"] = strategy
    m["threshold"] = threshold
    fpr, tpr, _ = roc_curve(y_test, prob)
    return m, prob, pred, fpr, tpr, pipe


def threshold_sweep(y_true, prob, fn_cost=COST_FN, fp_cost=COST_FP, thresholds=None):
    if thresholds is None:
        thresholds = np.round(np.arange(0.1, 0.91, 0.01), 2)
    rows = []
    for t in thresholds:
        pred = (prob >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, pred).ravel()
        rows.append({
            "threshold": float(t),
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
            "accuracy": accuracy_score(y_true, pred),
            "precision": precision_score(y_true, pred, zero_division=0),
            "recall": recall_score(y_true, pred, zero_division=0),
            "f1": f1_score(y_true, pred, zero_division=0),
            "expected_cost": expected_cost(fn_cost=fn_cost, fp_cost=fp_cost, tn=tn, fp=fp, fn=fn, tp=tp),
        })
    return pd.DataFrame(rows)


def sensitivity_analysis(y_true, prob, ratios, base_fp=COST_FP):
    rows = []
    for label, ratio in ratios:
        fn_cost = base_fp * ratio
        sweep = threshold_sweep(y_true, prob, fn_cost=fn_cost, fp_cost=base_fp)
        best = sweep.loc[sweep["expected_cost"].idxmin()]
        # also cost at default 0.5
        d = sweep.loc[sweep["threshold"].sub(0.5).abs().idxmin()]
        rows.append({
            "scenario": label,
            "fn_cost": fn_cost,
            "fp_cost": base_fp,
            "ratio_fn_fp": ratio,
            "min_cost": float(best["expected_cost"]),
            "best_threshold": float(best["threshold"]),
            "recall_at_best": float(best["recall"]),
            "precision_at_best": float(best["precision"]),
            "cost_at_0_5": float(d["expected_cost"]),
            "recall_at_0_5": float(d["recall"]),
        })
    return pd.DataFrame(rows)
