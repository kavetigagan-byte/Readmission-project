"""The formal dummy baseline: always predict "no readmission".

This exists to prove the real models add something.  At the natural 11.39%
prevalence it is about 88.6% accurate and catches zero real readmissions.

Outputs
-------
results/dummy_baseline_metrics.json
"""

from __future__ import annotations

import json

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from config import RESULTS, TEST_CSV_PATH, VAL_CSV_PATH
from train_logistic import load_split


def dummy_metrics(y) -> dict:
    """Metrics for a constant-risk / always-negative baseline."""
    y = np.asarray(y)
    n = len(y)
    positives = int(y.sum())
    prevalence = positives / n

    # Constant probability equal to the base rate.  This is the fair
    # probability baseline for Brier and PR-AUC.
    p = np.full(n, prevalence)

    # Hard prediction: always "not readmitted".
    predicted_positive = 0

    return {
        "n_rows": int(n),
        "n_positives": positives,
        "prevalence": float(prevalence),
        "strategy": "always predict no readmission",
        "accuracy_always_no": float(1.0 - prevalence),
        "pr_auc": float(average_precision_score(y, p)),
        "roc_auc": float(roc_auc_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "brier_baseline": float(prevalence * (1.0 - prevalence)),
        "flagged_at_0_5": predicted_positive,
        "true_positives": 0,
        "recall": 0.0,
        "precision": None,
    }


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)

    val = load_split(VAL_CSV_PATH)
    test = load_split(TEST_CSV_PATH)

    output = {
        "model": "Dummy baseline",
        "validation": dummy_metrics(val["target"]),
        "test": dummy_metrics(test["target"]),
    }
    (RESULTS / "dummy_baseline_metrics.json").write_text(
        json.dumps(output, indent=2)
    )

    for split in ("validation", "test"):
        m = output[split]
        print(f"\nDummy baseline — {split}")
        print("-" * (18 + len(split)))
        print(f"rows / positives      : {m['n_rows']:,} / {m['n_positives']:,}")
        print(f"prevalence            : {m['prevalence']:.4f}")
        print(f"accuracy (always no)  : {m['accuracy_always_no']:.4f}")
        print(f"PR-AUC (baseline)     : {m['pr_auc']:.4f}")
        print(f"ROC-AUC               : {m['roc_auc']:.4f}")
        print(f"Brier (baseline)      : {m['brier']:.4f}")
        print(f"recall                : {m['recall']:.4f}")
        print(f"true positives        : {m['true_positives']}")

    print("\nwrote results/dummy_baseline_metrics.json")


if __name__ == "__main__":
    main()
