"""Create the four headline figures for the Role C report.

Outputs
-------
reports/figures/fig01_pr_curve.png
reports/figures/fig02_calibration.png
reports/figures/fig03_capacity_lift.png
reports/figures/fig04_shap_summary.png

All probabilities are corrected back to the natural-prevalence scale using the
same ``r`` correction as the model evaluation.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import joblib
import shap
from sklearn.calibration import calibration_curve
from sklearn.metrics import average_precision_score, precision_recall_curve

from config import MODEL_ATTRIBUTES, RESULTS, ROOT, TEST_CSV_PATH
from train_logistic import correct_undersampled_probabilities, load_split

FIG_DIR = ROOT / "reports" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

FRACTIONS = [0.01, 0.02, 0.05, 0.10, 0.20, 0.30]


def load_model(name: str):
    bundle = joblib.load(RESULTS / name)
    return bundle["pipeline"], float(bundle["r"])


def predict(pipe, X, r: float):
    raw = pipe.predict_proba(X)[:, 1]
    return correct_undersampled_probabilities(raw, r)


def plot_pr_curve(y, models):
    fig, ax = plt.subplots(figsize=(6.5, 5.2))
    for label, prob, color in models:
        precision, recall, _ = precision_recall_curve(y, prob)
        ap = average_precision_score(y, prob)
        ax.plot(recall, precision, color=color, lw=2, label=f"{label} (AP={ap:.3f})")

    ax.axhline(
        y.mean(),
        color="grey",
        linestyle="--",
        lw=1.5,
        label=f"Dummy / prevalence ({y.mean():.3f})",
    )
    ax.set_xlabel("Recall / catch rate")
    ax.set_ylabel("Precision")
    ax.set_title("Precision–recall curve — test set")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 0.75)
    ax.grid(alpha=0.3)
    ax.legend(loc="upper right", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig01_pr_curve.png", dpi=200)
    plt.close(fig)


def plot_calibration(y, models):
    fig, ax = plt.subplots(figsize=(6.5, 5.2))
    ax.plot([0, 1], [0, 1], color="grey", linestyle="--", lw=1.5, label="Perfect calibration")

    for label, prob, color in models:
        observed, predicted = calibration_curve(
            y, prob, n_bins=10, strategy="quantile"
        )
        ax.plot(
            predicted,
            observed,
            marker="o",
            color=color,
            lw=1.8,
            label=label,
        )

    ax.set_xlabel("Mean predicted risk")
    ax.set_ylabel("Observed readmission rate")
    ax.set_title("Calibration / reliability curve — test set")
    ax.set_xlim(0, 0.45)
    ax.set_ylim(0, 0.45)
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig02_calibration.png", dpi=200)
    plt.close(fig)


def capacity_at(y, prob, fraction):
    n = len(y)
    n_pos = int(y.sum())
    k = max(1, int(round(fraction * n)))
    order = np.argsort(-prob)
    flagged = order[:k]
    tp = int(y[flagged].sum())
    precision = tp / k
    recall = tp / n_pos if n_pos else 0.0
    lift = precision / y.mean() if y.mean() else 0.0
    return precision, recall, lift


def plot_capacity(y, models):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))

    for label, prob, color in models:
        precision = [capacity_at(y, prob, f)[0] for f in FRACTIONS]
        recall = [capacity_at(y, prob, f)[1] for f in FRACTIONS]
        lift = [capacity_at(y, prob, f)[2] for f in FRACTIONS]
        x = [f * 100 for f in FRACTIONS]

        axes[0].plot(x, precision, marker="o", color=color, lw=2, label=f"{label} precision")
        axes[0].plot(
            x, recall, marker="s", color=color, lw=2, linestyle="--",
            label=f"{label} recall",
        )
        axes[1].plot(x, lift, marker="o", color=color, lw=2, label=label)

    axes[0].set_xlabel("Top % of test patients flagged")
    axes[0].set_ylabel("Precision / recall")
    axes[0].set_title("Capacity: precision and recall")
    axes[0].set_ylim(0, 0.45)
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=8)

    axes[1].axhline(1.0, color="grey", linestyle="--", lw=1.5, label="No skill (1.0)")
    axes[1].set_xlabel("Top % of test patients flagged")
    axes[1].set_ylabel("Lift over baseline")
    axes[1].set_title("Capacity: lift")
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=9)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig03_capacity_lift.png", dpi=200)
    plt.close(fig)


def plot_shap(pipe, X, sample_size=2000):
    preprocess = pipe.named_steps["preprocess"]
    model = pipe.named_steps["model"]
    feature_names = list(preprocess.get_feature_names_out())
    X_transformed = preprocess.transform(X)

    rng = np.random.default_rng(42)
    n = min(sample_size, len(X_transformed))
    idx = rng.choice(len(X_transformed), size=n, replace=False)
    X_sample = X_transformed[idx]

    explainer = shap.TreeExplainer(model)
    values = explainer.shap_values(X_sample)
    if isinstance(values, list):
        values = values[1]
    values = np.asarray(values)
    if values.ndim == 3:
        values = values[:, :, 1]

    shap.summary_plot(
        values,
        X_sample,
        feature_names=feature_names,
        max_display=20,
        show=False,
    )
    fig = plt.gcf()
    fig.set_size_inches(9, 7)
    plt.title("SHAP summary — gradient boosting (test sample)", fontsize=12)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig04_shap_summary.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    test = load_split(TEST_CSV_PATH)
    X = test[MODEL_ATTRIBUTES]
    y = test["target"].to_numpy()

    lr_pipe, r_lr = load_model("logistic_regression.joblib")
    gb_pipe, r_gb = load_model("hist_gradient_boosting.joblib")
    if not np.isclose(r_lr, r_gb):
        raise ValueError("models were trained with different sampling fractions")

    r = r_lr
    p_lr = predict(lr_pipe, X, r)
    p_gb = predict(gb_pipe, X, r)

    models = [
        ("Logistic regression", p_lr, "#4C72B0"),
        ("Gradient boosting", p_gb, "#DD8452"),
    ]

    plot_pr_curve(y, models)
    plot_calibration(y, models)
    plot_capacity(y, models)
    plot_shap(gb_pipe, X)

    for path in sorted(FIG_DIR.glob("fig0[1-4]_*.png")):
        print(path)


if __name__ == "__main__":
    main()
