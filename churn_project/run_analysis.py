import argparse
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

from src.data import (
    project_paths, load_raw, clean_data, add_tenure_band, split_features_target,
    get_feature_types, make_train_holdout, RANDOM_STATE, COST_FN, COST_FP
)
from src.evaluation import (
    evaluate_baseline, cv_evaluate, fit_and_evaluate_holdout,
    threshold_sweep, sensitivity_analysis
)
from src.plots import (
    plot_churn_rate, plot_numeric_churn, plot_roc_curves,
    plot_confusion_matrix, plot_threshold_cost, plot_cost_sensitivity
)

warnings.filterwarnings("ignore")

MODELS = ["Logistic Regression", "Random Forest", "XGBoost"]
STRATEGIES = ["class_weight", "smote"]


def ensure_out(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    return out


def rq1_eda(df, out):
    raw = df.copy()
    raw["ChurnFlag"] = raw["Churn"].map({"No": 0, "Yes": 1}).astype(int)
    df_band = add_tenure_band(raw)
    # churn rates
    rows = []
    for col in ["Contract", "tenure_band", "PaymentMethod", "InternetService"]:
        rates = df_band.groupby(col, observed=True)["ChurnFlag"].mean().sort_values(ascending=False)
        for k, v in rates.items():
            rows.append({"feature": col, "value": str(k), "churn_rate": float(v), "count": int((df_band[col] == k).sum())})
        plot_churn_rate(df_band, col, out / f"rq1_churn_by_{col}.png", title=f"Churn rate by {col}", target="ChurnFlag")
    # monthly charges
    plot_numeric_churn(raw, "MonthlyCharges", out / "rq1_monthlycharges_by_churn.png", title="MonthlyCharges distribution by churn", target="ChurnFlag")
    # ranked suspicious variables by absolute churn-rate spread
    rank_rows = []
    for col in ["Contract", "PaymentMethod", "InternetService", "tenure_band", "Partner", "Dependents", "PaperlessBilling", "OnlineSecurity", "TechSupport"]:
        if col == "tenure_band":
            s = df_band.groupby(col)["ChurnFlag"].mean()
        else:
            s = raw.groupby(col)["ChurnFlag"].mean()
        rank_rows.append({"feature": col, "churn_rate_spread": float(s.max() - s.min()), "highest": str(s.idxmax()), "highest_rate": float(s.max()), "lowest": str(s.idxmin()), "lowest_rate": float(s.min())})
    rank = pd.DataFrame(rank_rows).sort_values("churn_rate_spread", ascending=False)
    rank.to_csv(out / "rq1_ranked_drivers.csv", index=False)
    pd.DataFrame(rows).to_csv(out / "rq1_churn_rates.csv", index=False)
    return rank


def rq2_baseline(y_train, y_test, out):
    base_train = evaluate_baseline(y_train)
    base_test = evaluate_baseline(y_test)
    split = {
        "train_n": int(len(y_train)), "test_n": int(len(y_test)),
        "train_churn_rate": float(y_train.mean()), "test_churn_rate": float(y_test.mean()),
        "train_churn_yes": int(y_train.sum()), "train_churn_no": int((1-y_train).sum()),
        "test_churn_yes": int(y_test.sum()), "test_churn_no": int((1-y_test).sum()),
    }
    pd.DataFrame([{"split": "train", **base_train}, {"split": "test_holdout", **base_test}]).to_csv(out / "rq2_baseline.csv", index=False)
    pd.DataFrame([split]).to_csv(out / "rq2_class_imbalance.csv", index=False)
    return split, base_test


def run_matrix(X_train, y_train, X_test, y_test, numeric, categorical, out):
    cv_rows = []
    holdout_rows = []
    curves = []
    fitted = {}
    for model in MODELS:
        for strategy in STRATEGIES:
            print(f"Running {model} + {strategy} ...")
            cv_row = cv_evaluate(model, strategy, X_train, y_train, numeric, categorical, random_state=RANDOM_STATE)
            cv_rows.append({k: v for k, v in cv_row.items() if not k.startswith("_")})
            m, prob, pred, fpr, tpr, pipe = fit_and_evaluate_holdout(
                model, strategy, X_train, y_train, X_test, y_test, numeric, categorical, random_state=RANDOM_STATE, threshold=0.5
            )
            holdout_rows.append(m)
            curves.append((f"{model} ({strategy})", fpr, tpr, m["roc_auc"]))
            fitted[(model, strategy)] = {"pipe": pipe, "prob": prob, "pred": pred, "metrics": m}
            # confusion matrix per model
            cm = confusion_matrix(y_test, pred)
            plot_confusion_matrix(cm, ["No", "Yes"], out / f"cm_{model.replace(' ','_').lower()}_{strategy}.png",
                                  title=f"{model} / {strategy} (thr=0.5)")
    cv_df = pd.DataFrame(cv_rows)
    holdout_df = pd.DataFrame(holdout_rows)
    cv_df.to_csv(out / "rq3_cv_results.csv", index=False)
    holdout_df.to_csv(out / "rq4_holdout_results.csv", index=False)
    # matrix for RQ5
    matrix = holdout_df[["model", "strategy", "accuracy", "precision", "recall", "f1", "roc_auc", "expected_cost_fn500_fp50"]]
    matrix.to_csv(out / "rq5_strategy_matrix.csv", index=False)
    # ROC curves (holdout)
    plot_roc_curves(curves, out / "rq3_roc_curves_holdout.png", title="ROC Curves (locked holdout)")
    # per-strategy ROC plots for clarity
    for strategy in STRATEGIES:
        strat_curves = [c for c in curves if f"({strategy})" in c[0]]
        plot_roc_curves(strat_curves, out / f"rq3_roc_curves_{strategy}.png", title=f"ROC Curves (holdout, {strategy})")
    return cv_df, holdout_df, fitted


def pick_best(holdout_df, metric="roc_auc"):
    # pick highest ROC-AUC on holdout; tie-break by lower cost then higher recall
    df = holdout_df.sort_values(["roc_auc", "expected_cost_fn500_fp50", "recall"], ascending=[False, True, False])
    row = df.iloc[0]
    return row["model"], row["strategy"]


def rq6_shap(best_pipe, X_train, X_test, model_name, strategy, out):
    import shap
    # get transformed feature names
    pre = best_pipe.named_steps["preprocess"]
    feature_names = pre.get_feature_names_out()
    X_train_t = pre.transform(X_train)
    X_test_t = pre.transform(X_test)
    # densify for plotting convenience if sparse
    if hasattr(X_train_t, "toarray"):
        X_train_t_dense = X_train_t[:300].toarray()
        X_test_t_dense = X_test_t.toarray()
    else:
        X_train_t_dense = np.asarray(X_train_t[:300])
        X_test_t_dense = np.asarray(X_test_t)
    model = best_pipe.named_steps["model"]
    if model_name in ("Random Forest", "XGBoost"):
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_test_t_dense)
        # shap may return list for classifiers
        if isinstance(shap_values, list):
            shap_values = shap_values[1]
        if hasattr(shap_values, "ndim") and shap_values.ndim == 3:
            shap_values = shap_values[:, :, 1]
    else:
        explainer = shap.LinearExplainer(model, X_train_t_dense)
        shap_values = explainer.shap_values(X_test_t_dense)

    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values, X_test_t_dense, feature_names=feature_names, show=False, max_display=15)
    plt.tight_layout()
    plt.savefig(out / "rq6_shap_beeswarm.png", dpi=200, bbox_inches="tight")
    plt.close()

    # top 5 drivers by mean |SHAP|
    mean_abs = np.abs(shap_values).mean(axis=0)
    imp = pd.DataFrame({"feature": feature_names, "mean_abs_shap": mean_abs}).sort_values("mean_abs_shap", ascending=False)
    imp.head(20).to_csv(out / "rq6_feature_importance_top20.csv", index=False)
    imp.head(5).to_csv(out / "rq6_top5_drivers.csv", index=False)

    # also native feature importance for RF/XGB
    if hasattr(model, "feature_importances_"):
        native = pd.DataFrame({"feature": feature_names, "importance": model.feature_importances_}).sort_values("importance", ascending=False)
        native.head(20).to_csv(out / "rq6_native_importance_top20.csv", index=False)
    return imp


def rq7_cost(holdout_df, out):
    cols = ["model", "strategy", "tn", "fp", "fn", "tp", "precision", "recall", "f1", "roc_auc", "expected_cost_fn500_fp50"]
    cost = holdout_df[cols].copy()
    cost = cost.sort_values("expected_cost_fn500_fp50")
    cost.to_csv(out / "rq7_cost_table.csv", index=False)
    return cost


def rq8_threshold(best_name, best_strategy, y_test, prob, out):
    sweep = threshold_sweep(y_test, prob, fn_cost=COST_FN, fp_cost=COST_FP)
    sweep.to_csv(out / "rq8_threshold_sweep.csv", index=False)
    plot_threshold_cost(sweep, out / "rq8_cost_vs_threshold.png", title=f"Expected cost vs threshold ({best_name}, {best_strategy})")
    best = sweep.loc[sweep["expected_cost"].idxmin()].to_dict()
    default = sweep.loc[sweep["threshold"].sub(0.5).abs().idxmin()].to_dict()
    pd.DataFrame([{"label": "default_0.5", **default}, {"label": "cost_min", **best}]).to_csv(out / "rq8_threshold_recommendation.csv", index=False)
    return sweep, best, default


def rq9_tradeoff(holdout_df, out):
    # compare best LR vs best XGB by cost on holdout
    lr = holdout_df[holdout_df["model"] == "Logistic Regression"].sort_values("expected_cost_fn500_fp50").iloc[0]
    xgb = holdout_df[holdout_df["model"] == "XGBoost"].sort_values("expected_cost_fn500_fp50").iloc[0]
    trade = pd.DataFrame([lr, xgb])[["model", "strategy", "accuracy", "precision", "recall", "f1", "roc_auc", "expected_cost_fn500_fp50"]]
    trade["cost_saved_vs_other"] = [float(xgb["expected_cost_fn500_fp50"] - lr["expected_cost_fn500_fp50"]), float(lr["expected_cost_fn500_fp50"] - xgb["expected_cost_fn500_fp50"])]
    trade.to_csv(out / "rq9_lr_vs_xgb_tradeoff.csv", index=False)
    return trade


def rq10_sensitivity(y_test, prob, out):
    ratios = [("FN:FP=5:1", 5), ("FN:FP=10:1 (base)", 10), ("FN:FP=20:1", 20)]
    sens = sensitivity_analysis(y_test, prob, ratios=ratios, base_fp=COST_FP)
    sens.to_csv(out / "rq10_cost_sensitivity.csv", index=False)
    plot_cost_sensitivity(sens, out / "rq10_cost_sensitivity.png")
    return sens


def main():
    parser = argparse.ArgumentParser(description="Run churn thesis analysis (RQ1-RQ10)")
    parser.add_argument("--data", default=None, help="Path to CSV (default: churn_project/data/WA_Fn-UseC_-Telco-Customer-Churn.csv)")
    parser.add_argument("--out", default=None, help="Output directory (default: churn_project/outputs)")
    args = parser.parse_args()

    paths = project_paths()
    out = ensure_out(args.out or paths["outputs"])
    raw = load_raw(args.data)
    raw.to_csv(out / "_raw_snapshot.csv", index=False)  # traceability (local)

    # RQ1 uses human-readable churn labels
    print("RQ1: EDA ...")
    rank = rq1_eda(raw.copy(), out)

    df = clean_data(raw.copy())
    X, y = split_features_target(df)
    numeric, categorical = get_feature_types(X)
    X_train, X_test, y_train, y_test = make_train_holdout(X, y, test_size=0.2, random_state=RANDOM_STATE)

    print("RQ2: baseline / imbalance ...")
    split, base_test = rq2_baseline(y_train, y_test, out)

    print("RQ3-RQ5: model matrix ...")
    cv_df, holdout_df, fitted = run_matrix(X_train, y_train, X_test, y_test, numeric, categorical, out)

    best_model, best_strategy = pick_best(holdout_df, metric="roc_auc")
    best = fitted[(best_model, best_strategy)]
    pd.DataFrame([{"best_model": best_model, "best_strategy": best_strategy, **best["metrics"]}]).to_csv(out / "best_model_summary.csv", index=False)
    print(f"Best model (holdout AUC): {best_model} + {best_strategy}")

    print("RQ6: SHAP / feature importance ...")
    try:
        rq6_shap(best["pipe"], X_train, X_test, best_model, best_strategy, out)
    except Exception as e:
        pd.DataFrame([{"error": str(e)}]).to_csv(out / "rq6_shap_error.txt", index=False)
        print(f"RQ6 SHAP skipped: {e}")

    print("RQ7: cost evaluation ...")
    rq7_cost(holdout_df, out)

    print("RQ8: threshold sweep ...")
    rq8_threshold(best_model, best_strategy, y_test, best["prob"], out)

    print("RQ9: LR vs XGB trade-off ...")
    rq9_tradeoff(holdout_df, out)

    print("RQ10: cost sensitivity ...")
    rq10_sensitivity(y_test, best["prob"], out)

    # compact final summary
    summary = {
        "n_total": len(df), "n_train": len(X_train), "n_test": len(X_test),
        "churn_rate_total": float(y.mean()), "best_model": best_model, "best_strategy": best_strategy,
        "fn_cost": COST_FN, "fp_cost": COST_FP, "random_state": RANDOM_STATE,
    }
    pd.DataFrame([summary]).to_csv(out / "run_summary.csv", index=False)
    print("Done. Outputs in:", out)


if __name__ == "__main__":
    main()
