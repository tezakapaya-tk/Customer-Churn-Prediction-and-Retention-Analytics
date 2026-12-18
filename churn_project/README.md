# Churn Prediction Thesis Project (RQ1–RQ10)

Reproducible code for the Telco Customer Churn thesis (Ars.md requirements).

## Structure
- `data/WA_Fn-UseC_-Telco-Customer-Churn.csv` — dataset (copied from `../archive/`)
- `src/` — data prep, modeling, evaluation, plotting helpers
- `run_analysis.py` — single entry point; runs RQ1–RQ10 end-to-end
- `outputs/` — generated tables/figures (created on run)
- `requirements.txt` — Python dependencies

## Setup
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Run
```powershell
python run_analysis.py
```
Optional:
```powershell
python run_analysis.py --data data/WA_Fn-UseC_-Telco-Customer-Churn.csv --out outputs
```

## Method (matches Ars.md)
- Target: `Churn` (Yes=1/No=0). `customerID` dropped. `TotalCharges` coerced to numeric; 11 blank rows (tenure=0) filled with 0.
- Split: stratified 80/20 holdout (`random_state=42`). Holdout locked for final metrics.
- Model selection: stratified 5-fold CV on training set only.
- Models: Logistic Regression (baseline, scaled), Random Forest, XGBoost.
- Imbalance: class weighting vs SMOTE (SMOTE applied inside training folds/pipeline only).
- Metrics: Accuracy, Precision, Recall, F1, ROC-AUC (Recall/F1 prioritized).
- Cost model (RQ7/RQ8): FN=$500, FP=$50, TP/TN=$0 (assumption; sensitivity in RQ10).

## RQ -> outputs
- RQ1: `rq1_churn_rates.csv`, `rq1_ranked_drivers.csv`, `rq1_churn_by_*.png`, `rq1_monthlycharges_by_churn.png`
- RQ2: `rq2_class_imbalance.csv`, `rq2_baseline.csv`
- RQ3: `rq3_cv_results.csv`, `rq3_roc_curves_*.png`
- RQ4: `rq4_holdout_results.csv`, `cm_*_*.png`
- RQ5: `rq5_strategy_matrix.csv` (3 models x 2 strategies)
- RQ6: `rq6_shap_beeswarm.png`, `rq6_top5_drivers.csv`, `rq6_native_importance_top20.csv`
- RQ7: `rq7_cost_table.csv`
- RQ8: `rq8_threshold_sweep.csv`, `rq8_cost_vs_threshold.png`, `rq8_threshold_recommendation.csv`
- RQ9: `rq9_lr_vs_xgb_tradeoff.csv`
- RQ10: `rq10_cost_sensitivity.csv`, `rq10_cost_sensitivity.png`
- Summary: `best_model_summary.csv`, `run_summary.csv`

## Notes
- Run from the `churn_project/` folder (or pass `--data/--out`). 
- XGBoost/SHAP require the packages in `requirements.txt`; if SHAP fails the run still completes and logs `rq6_shap_error.txt`.
