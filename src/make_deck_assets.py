"""Build slide-ready graphics for the 3-slide Role C deck.

Outputs (reports/deck/img/):
    flow.png       methodology pipeline
    capacity.png   recall vs share of admissions flagged
    error.png      recall by prior inpatient visits
    shap_bar.png   top drivers, mean |SHAP|
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")

import joblib
import matplotlib.pyplot as plt
import numpy as np
import shap
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from config import MODEL_ATTRIBUTES, RESULTS, ROOT, TEST_CSV_PATH
from train_logistic import correct_undersampled_probabilities, load_split

IMG_DIR = ROOT / "reports" / "deck" / "img"
IMG_DIR.mkdir(parents=True, exist_ok=True)

INK = "#1B2A41"
ACCENT = "#E76F51"
TEAL = "#2A9D8F"
GRAY = "#8D99AE"
LIGHT = "#F4F1EA"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.edgecolor": "#C9CED6",
        "xtick.color": INK,
        "ytick.color": INK,
        "axes.titlecolor": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    }
)


def flow() -> None:
    fig = plt.figure(figsize=(12.2, 2.65))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    boxes = [
        ("COHORT", "99,340 admissions\n69,987 patients"),
        ("SPLIT", "patient-grouped\n20 folds"),
        ("PREPROCESS", "impute + one-hot\n15 attributes"),
        ("BALANCE", "undersample train\n1.857 : 1"),
        ("MODELS", "Dummy · Logistic\nGradient boosting"),
    ]
    width, height, y = 0.158, 0.66, 0.17
    xs = [0.005 + i * 0.199 for i in range(5)]

    for i, ((head, body), x) in enumerate(zip(boxes, xs)):
        color = ACCENT if i in (1, 4) else INK
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                width,
                height,
                boxstyle="round,pad=0.006,rounding_size=0.018",
                linewidth=1.6,
                edgecolor=color,
                facecolor="white",
                zorder=2,
            )
        )
        ax.text(
            x + width / 2,
            y + height - 0.13,
            head,
            ha="center",
            va="center",
            fontsize=10.5,
            fontweight="bold",
            color=color,
            zorder=3,
        )
        ax.text(
            x + width / 2,
            y + height / 2 - 0.08,
            body,
            ha="center",
            va="center",
            fontsize=9.5,
            color=INK,
            linespacing=1.35,
            zorder=3,
        )
        if i < 4:
            ax.add_patch(
                FancyArrowPatch(
                    (x + width + 0.004, y + height / 2),
                    (xs[i + 1] - 0.004, y + height / 2),
                    arrowstyle="-|>",
                    mutation_scale=14,
                    linewidth=1.8,
                    color="#9AA5B1",
                    zorder=1,
                )
            )

    fig.savefig(IMG_DIR / "flow.png", dpi=220)
    plt.close(fig)


def capacity() -> None:
    test = load_split(TEST_CSV_PATH)
    y = test["target"].to_numpy()
    bundle = joblib.load(RESULTS / "hist_gradient_boosting.joblib")
    pipe = bundle["pipeline"]
    p = correct_undersampled_probabilities(
        pipe.predict_proba(test[MODEL_ATTRIBUTES])[:, 1], float(bundle["r"])
    )

    order = np.argsort(-p)
    y_sorted = y[order]
    positives = y.sum()
    total = len(y)

    fracs = np.arange(0.002, 0.501, 0.002)
    recall = np.cumsum(y_sorted)[(fracs * total).astype(int) - 1] / positives

    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.plot(
        fracs * 100,
        recall,
        color=ACCENT,
        lw=3.2,
        label="Gradient boosting",
        zorder=3,
    )
    ax.plot(
        [0, 50],
        [0, 0.5],
        color=GRAY,
        lw=1.4,
        ls="--",
        label="Random flagging",
        zorder=2,
    )

    for pct, note, dx, dy in [(10, "21.8% caught", 1.8, -0.15), (20, "37.8% caught", 1.2, 0.13)]:
        idx = np.searchsorted(fracs * 100, pct)
        ax.scatter([pct], [recall[idx]], s=70, color=INK, zorder=4)
        ax.annotate(
            f"top {pct}% → {note}",
            xy=(pct, recall[idx]),
            xytext=(pct + dx, recall[idx] + dy),
            fontsize=10,
            color=INK,
            arrowprops=dict(arrowstyle="-", color=GRAY, lw=1),
        )

    ax.set_xlim(0, 50)
    ax.set_ylim(0, 0.7)
    ax.set_xlabel("% of test admissions flagged (highest risk first)")
    ax.set_ylabel("Share of readmissions caught")
    ax.set_title("Capacity on the test set", fontsize=13, fontweight="bold", loc="left")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, loc="upper left", fontsize=9)
    fig.tight_layout()
    fig.savefig(IMG_DIR / "capacity.png", dpi=220)
    plt.close(fig)


def error() -> None:
    data = json.loads((RESULTS / "error_analysis.json").read_text())
    rows = data["recall_by_prior_inpatient"]

    labels = [r["group"] for r in rows]
    recalls = [r["recall"] for r in rows]
    positives = [r["positives"] for r in rows]

    fig, ax = plt.subplots(figsize=(8, 2.7))
    colors = [ACCENT if lab == "0" else INK for lab in labels]
    bars = ax.bar(labels, recalls, color=colors, width=0.55, zorder=3)

    for bar, rec in zip(bars, recalls):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.03,
            f"{rec * 100:.0f}%",
            ha="center",
            va="bottom",
            fontsize=12,
            fontweight="bold",
            color=INK,
        )

    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(
        [f"{lab}\nn={n}" for lab, n in zip(labels, positives)], fontsize=10
    )

    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Readmissions caught")
    ax.set_xlabel("Prior inpatient visits", labelpad=6)
    ax.set_title(
        "Where the misses are: recall by prior inpatient visits",
        fontsize=12,
        fontweight="bold",
        loc="left",
    )
    ax.grid(axis="y", alpha=0.25, zorder=0)
    ax.text(
        0.02,
        0.93,
        "0 visits = 51% of all readmissions",
        fontsize=9.5,
        color=ACCENT,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(IMG_DIR / "error.png", dpi=220)
    plt.close(fig)


def shap_bar() -> None:
    test = load_split(TEST_CSV_PATH)
    bundle = joblib.load(RESULTS / "hist_gradient_boosting.joblib")
    pipe = bundle["pipeline"]
    pre = pipe.named_steps["preprocess"]
    model = pipe.named_steps["model"]

    X = test[MODEL_ATTRIBUTES]
    rng = np.random.default_rng(42)
    idx = rng.choice(len(X), size=2000, replace=False)
    X_sample = X.iloc[idx]

    Xt = pre.transform(X_sample)
    values = np.asarray(shap.TreeExplainer(model).shap_values(Xt))
    if values.ndim == 3:
        values = values[:, :, 1]
    importance = np.abs(values).mean(axis=0)

    names = list(pre.get_feature_names_out())
    order = np.argsort(importance)[-10:]

    def display(name: str) -> str:
        name = name.replace("categorical__", "").replace("numeric__", "")
        if name.startswith("discharge_disposition_id_"):
            return "discharge_disp=" + name.rsplit("_", 1)[-1]
        if name.startswith("diag_1_group_"):
            return "diag_1: " + name[len("diag_1_group_"):]
        return name

    labels = [display(names[i]) for i in order]

    fig, ax = plt.subplots(figsize=(5.4, 4.2))
    ax.barh(
        np.arange(len(order)),
        importance[order],
        color=[ACCENT if i == len(order) - 1 else INK for i in range(len(order))],
        height=0.62,
        zorder=3,
    )
    ax.set_yticks(np.arange(len(order)))
    ax.set_yticklabels(labels, fontsize=8.5)
    ax.set_xlabel("mean |SHAP| (log-odds)")
    ax.set_title("What drives the model", fontsize=13, fontweight="bold", loc="left")
    ax.grid(axis="x", alpha=0.25, zorder=0)
    fig.tight_layout()
    fig.savefig(IMG_DIR / "shap_bar.png", dpi=220)
    plt.close(fig)


def pr_curve() -> None:
    test = load_split(TEST_CSV_PATH)
    y = test["target"].to_numpy()

    from sklearn.metrics import average_precision_score, precision_recall_curve

    fig, ax = plt.subplots(figsize=(6.6, 5.2))
    for name, color in [("logistic_regression.joblib", TEAL), ("hist_gradient_boosting.joblib", ACCENT)]:
        bundle = joblib.load(RESULTS / name)
        p = correct_undersampled_probabilities(
            bundle["pipeline"].predict_proba(test[MODEL_ATTRIBUTES])[:, 1], float(bundle["r"])
        )
        precision, recall, _ = precision_recall_curve(y, p)
        ap = average_precision_score(y, p)
        label = "Logistic" if "logistic" in name else "Gradient boosting"
        ax.plot(recall, precision, color=color, lw=2.6, label=f"{label}  (AP {ap:.3f})")

    ax.axhline(
        y.mean(), color=GRAY, ls="--", lw=1.6, label=f"Dummy / base rate ({y.mean():.3f})"
    )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 0.72)
    ax.set_xlabel("Recall — share of readmissions caught")
    ax.set_ylabel("Precision — share of flags correct")
    ax.set_title("Precision–recall, test set", fontsize=13, fontweight="bold", loc="left")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, loc="upper right", fontsize=9)
    fig.tight_layout()
    fig.savefig(IMG_DIR / "pr.png", dpi=220)
    plt.close(fig)


def calibration() -> None:
    test = load_split(TEST_CSV_PATH)
    y = test["target"].to_numpy()

    from sklearn.calibration import calibration_curve

    fig, ax = plt.subplots(figsize=(6.6, 5.2))
    ax.plot([0, 0.45], [0, 0.45], color=GRAY, ls="--", lw=1.6, label="Perfect calibration")

    for name, color, label in [
        ("logistic_regression.joblib", TEAL, "Logistic"),
        ("hist_gradient_boosting.joblib", ACCENT, "Gradient boosting"),
    ]:
        bundle = joblib.load(RESULTS / name)
        p = correct_undersampled_probabilities(
            bundle["pipeline"].predict_proba(test[MODEL_ATTRIBUTES])[:, 1], float(bundle["r"])
        )
        observed, predicted = calibration_curve(y, p, n_bins=10, strategy="quantile")
        ax.plot(predicted, observed, marker="o", color=color, lw=2.2, ms=5, label=label)

    ax.set_xlim(0, 0.45)
    ax.set_ylim(0, 0.45)
    ax.set_xlabel("Predicted risk")
    ax.set_ylabel("Observed readmission rate")
    ax.set_title("Calibration, test set", fontsize=13, fontweight="bold", loc="left")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, loc="upper left", fontsize=9)
    fig.tight_layout()
    fig.savefig(IMG_DIR / "calibration.png", dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    flow()
    capacity()
    error()
    shap_bar()
    pr_curve()
    calibration()
    for path in sorted(IMG_DIR.glob("*.png")):
        print(path)
