import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np

sns.set_theme(style="whitegrid")


def save_fig(path):
    plt.tight_layout()
    plt.savefig(path, dpi=200, bbox_inches="tight")
    plt.close()


def plot_churn_rate(df, col, out, title=None, order=None, target="Churn"):
    data = df.copy()
    if data[target].dtype == object:
        data[target] = data[target].map({"No": 0, "Yes": 1})
    data[target] = pd.to_numeric(data[target], errors="coerce")
    rate = data.groupby(col, observed=True)[target].mean().reset_index()
    if order is not None:
        rate[col] = pd.Categorical(rate[col], categories=order, ordered=True)
        rate = rate.sort_values(col)
    plt.figure(figsize=(7, 4))
    ax = sns.barplot(data=rate, x=col, y=target, color="#4C72B0")
    ax.set_ylabel("Churn rate")
    ax.set_xlabel(col)
    ax.set_title(title or f"Churn rate by {col}")
    ax.tick_params(axis="x", rotation=25)
    for p in ax.patches:
        ax.annotate(f"{p.get_height():.2f}", (p.get_x() + p.get_width() / 2, p.get_height()),
                    ha="center", va="bottom", fontsize=8)
    save_fig(out)


def plot_numeric_churn(df, col, out, bins=20, title=None, target="Churn"):
    data = df.copy()
    if data[target].dtype == object:
        data[target] = data[target].map({"No": 0, "Yes": 1})
    plt.figure(figsize=(7, 4))
    sns.histplot(data=data, x=col, hue=target, bins=bins, kde=False, stat="density", common_norm=False)
    plt.title(title or f"{col} distribution by churn")
    save_fig(out)


def plot_roc_curves(curves, out, title="ROC Curves (holdout)"):
    plt.figure(figsize=(6, 5))
    for label, fpr, tpr, auc in curves:
        plt.plot(fpr, tpr, label=f"{label} (AUC={auc:.3f})")
    plt.plot([0, 1], [0, 1], "k--", label="Random")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(title)
    plt.legend(loc="lower right", fontsize=8)
    save_fig(out)


def plot_confusion_matrix(cm, labels, out, title):
    plt.figure(figsize=(4.5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title(title)
    save_fig(out)


def plot_threshold_cost(sweep_df, out, title="Expected cost vs threshold"):
    plt.figure(figsize=(7, 4))
    plt.plot(sweep_df["threshold"], sweep_df["expected_cost"], marker="o", ms=3)
    best = sweep_df.loc[sweep_df["expected_cost"].idxmin()]
    plt.scatter([best["threshold"]], [best["expected_cost"]], color="red", zorder=5, label=f"Min cost @ {best['threshold']:.2f}")
    plt.xlabel("Threshold")
    plt.ylabel("Expected cost ($) (FN=$500, FP=$50)")
    plt.title(title)
    plt.legend()
    save_fig(out)


def plot_cost_sensitivity(sens_df, out, title="Cost sensitivity (min cost by FN:FP ratio)"):
    plt.figure(figsize=(6, 4))
    x = np.arange(len(sens_df))
    width = 0.35
    plt.bar(x - width/2, sens_df["min_cost"], width, label="Min-cost threshold")
    plt.bar(x + width/2, sens_df["cost_at_0_5"], width, label="Default threshold 0.5")
    plt.xticks(x, sens_df["scenario"])
    plt.ylabel("Expected cost ($)")
    plt.title(title)
    plt.legend()
    save_fig(out)
