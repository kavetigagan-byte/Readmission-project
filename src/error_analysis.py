"""Error analysis for the headline gradient-boosting model.

Policy analysed: flag the top 10% of test patients by predicted risk.  This is
an operational policy that needs no arbitrary probability threshold.

Outputs
-------
results/error_analysis.json
reports/figures/fig05_error_analysis.png
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import joblib

from config import MODEL_ATTRIBUTES, RESULTS, ROOT, TEST_CSV_PATH
from train_logistic import correct_undersampled_probabilities, load_split

FIG_DIR = ROOT / "reports" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

NUMERIC_FEATURES = [
    "number_inpatient",
    "number_emergency",
    "number_outpatient",
    "time_in_hospital",
    "num_lab_procedures",
    "num_medications",
    "number_diagnoses",
    "age",
]


def group_recall(df, y, flagged, column, bins, labels):
    group = pd.cut(df[column], bins=bins, labels=labels, right=True)
    rows = []
    for label in labels:
        mask = group == label
        positives = int(y[mask].sum())
        caught = int((flagged[mask] & (y[mask] == 1)).sum())
        rows.append(
            {
                "group": label,
                "rows": int(mask.sum()),
                "positives": positives,
                "caught": caught,
                "missed": positives - caught,
                "recall": caught / positives if positives else None,
                "miss_rate": 1.0 - caught / positives if positives else None,
            }
        )
    return rows


def main():
    test = load_split(TEST_CSV_PATH)
    X = test[MODEL_ATTRIBUTES]
    y = test["target"].to_numpy()

    bundle = joblib.load(RESULTS / "hist_gradient_boosting.joblib")
    pipe = bundle["pipeline"]
    r = float(bundle["r"])
    p = correct_undersampled_probabilities(pipe.predict_proba(X)[:, 1], r)

    n = len(y)
    k = max(1, int(round(0.10 * n)))
    order = np.argsort(-p)
    flagged = np.zeros(n, dtype=bool)
    flagged[order[:k]] = True

    positive = y == 1
    caught = positive & flagged
    missed = positive & ~flagged

    positives = int(positive.sum())
    caught_n = int(caught.sum())
    missed_n = int(missed.sum())
    precision = caught_n / k
    recall = caught_n / positives
    lift = precision / y.mean()

    numeric_rows = []
    for col in NUMERIC_FEATURES:
        numeric_rows.append(
            {
                "feature": col,
                "caught_mean": float(df_mean(test, caught, col)),
                "missed_mean": float(df_mean(test, missed, col)),
                "all_positive_mean": float(df_mean(test, positive, col)),
            }
        )

    by_inpatient = group_recall(
        test,
        y,
        flagged,
        "number_inpatient",
        bins=[-1, 0, 1, 2, 100],
        labels=["0", "1", "2", "3+"],
    )
    by_age = group_recall(
        test,
        y,
        flagged,
        "age",
        bins=[0, 40, 50, 60, 70, 80, 100],
        labels=["<40", "40-49", "50-59", "60-69", "70-79", "80+"],
    )

    # Discharge groups with the most positives in the test set.
    discharge_counts = (
        test.loc[positive, "discharge_disposition_id"]
        .astype(int)
        .value_counts()
        .head(6)
    )
    by_discharge = []
    for code, count in discharge_counts.items():
        mask = test["discharge_disposition_id"].astype(int) == int(code)
        pos_mask = mask & positive
        caught_mask = pos_mask & flagged
        by_discharge.append(
            {
                "discharge_disposition_id": int(code),
                "rows": int(mask.sum()),
                "positives": int(pos_mask.sum()),
                "caught": int(caught_mask.sum()),
                "recall": int(caught_mask.sum()) / int(pos_mask.sum())
                if int(pos_mask.sum())
                else None,
            }
        )

    output = {
        "model": "HistGradientBoostingClassifier",
        "policy": "flag the top 10% of test patients by predicted risk",
        "test_rows": n,
        "flagged": k,
        "positives": positives,
        "caught": caught_n,
        "missed": missed_n,
        "precision": precision,
        "recall": recall,
        "lift": lift,
        "false_negative_rate": missed_n / positives,
        "effective_min_flagged_risk": float(p[order[k - 1]]),
        "mean_risk_caught": float(p[caught].mean()),
        "mean_risk_missed": float(p[missed].mean()),
        "numeric_comparison": numeric_rows,
        "recall_by_prior_inpatient": by_inpatient,
        "recall_by_age": by_age,
        "recall_by_discharge": by_discharge,
    }

    (RESULTS / "error_analysis.json").write_text(json.dumps(output, indent=2))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))

    for ax, rows, title in [
        (axes[0], by_inpatient, "Recall by prior inpatient visits"),
        (axes[1], by_age, "Recall by age group"),
    ]:
        labels = [r["group"] for r in rows]
        recalls = [r["recall"] or 0.0 for r in rows]
        counts = [r["positives"] for r in rows]
        bars = ax.bar(labels, recalls, color="#DD8452", alpha=0.85)
        ax.set_ylim(0, 1)
        ax.set_ylabel("Fraction of real readmissions caught")
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3)
        for bar, count in zip(bars, counts):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.02,
                f"n={count}",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    fig.suptitle(
        "Error analysis — top 10% risk policy on the test set",
        fontsize=12,
    )
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig05_error_analysis.png", dpi=200)
    plt.close(fig)

    print("policy                 :", output["policy"])
    print(f"flagged                : {k:,} / {n:,}")
    print(f"positives              : {positives:,}")
    print(f"caught / missed        : {caught_n:,} / {missed_n:,}")
    print(f"precision / recall     : {precision:.4f} / {recall:.4f}")
    print(f"false-negative rate    : {output['false_negative_rate']:.4f}")
    print(
        f"mean risk caught/missed: "
        f"{output['mean_risk_caught']:.4f} / {output['mean_risk_missed']:.4f}"
    )
    print("\nrecall by prior inpatient visits:")
    for row in by_inpatient:
        print(
            f"  {row['group']:>2}  positives={row['positives']:4d}  "
            f"recall={row['recall']:.3f}"
        )
    print("\nwrote results/error_analysis.json")
    print("wrote reports/figures/fig05_error_analysis.png")


def df_mean(df, mask, column):
    values = df.loc[mask, column]
    return values.mean() if len(values) else float("nan")


if __name__ == "__main__":
    main()
