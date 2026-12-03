"""Simple end-to-end logistic regression + validation threshold selection.

What it does
------------
1. Fit logistic regression on the undersampled training set.
2. Get corrected probabilities in [0, 1] for the validation set.
3. Sweep thresholds from 0 to 1.
Two ways to choose a threshold:

* --min-precision: maximise catch rate subject to precision >= value
* --target-recall: guarantee catch rate >= value, then maximise precision
                  (this is the usual "flag most true positives" mode)

Without a constraint the max-recall threshold is 0.0 (flag everyone).

Run:
    python src/simple_logistic.py --target-recall 0.70

Then optionally, once:
    python src/simple_logistic.py --target-recall 0.70 --evaluate-test
"""

from __future__ import annotations

import argparse
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config import (
    CATEGORICAL_ATTRIBUTES,
    MODEL_ATTRIBUTES,
    NUMERIC_ATTRIBUTES,
    RESULTS,
    TEST_CSV_PATH,
    TRAIN_BALANCED_CSV_PATH,
    VAL_CSV_PATH,
)
from train_logistic import sampling_fraction


def build_model():
    """One numeric branch, one categorical branch, then logistic regression."""
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    preprocess = ColumnTransformer([
        ("numeric", numeric, NUMERIC_ATTRIBUTES),
        ("categorical", categorical, CATEGORICAL_ATTRIBUTES),
    ])
    return Pipeline([
        ("preprocess", preprocess),
        ("model", LogisticRegression(C=1.0, solver="lbfgs", max_iter=5_000)),
    ])


def correct_probabilities(p_model, r):
    """Undo the training-set undersampling shift."""
    p_model = np.clip(p_model, 1e-12, 1.0 - 1e-12)
    logit = np.log(p_model) - np.log1p(-p_model) + np.log(r)
    return np.where(
        logit >= 0,
        1.0 / (1.0 + np.exp(-logit)),
        np.exp(logit) / (1.0 + np.exp(logit)),
    )


def threshold_metrics(y, p, threshold):
    """Precision, recall/catch rate and F1 at one threshold."""
    pred = p >= threshold
    tp = int(np.sum(pred & (y == 1)))
    fp = int(np.sum(pred & (y == 0)))
    n_pred = int(pred.sum())
    n_pos = int(y.sum())
    precision = tp / n_pred if n_pred else 0.0
    recall = tp / n_pos if n_pos else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "threshold": float(threshold),
        "flagged": n_pred,
        "flagged_fraction": n_pred / len(y),
        "true_positives": tp,
        "false_positives": fp,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def choose_threshold_for_precision(y, p, min_precision):
    """Highest recall with precision >= min_precision."""
    candidates = [
        threshold_metrics(y, p, t) for t in np.linspace(0.0, 1.0, 10_001)
    ]
    valid = [m for m in candidates if m["precision"] >= min_precision]
    if not valid:
        raise ValueError(
            f"no threshold reaches precision >= {min_precision}; "
            "lower --min-precision"
        )
    return max(valid, key=lambda m: (m["recall"], m["threshold"]))


def choose_threshold_for_recall(y, p, target_recall):
    """Highest precision while keeping recall >= target_recall.

    Among valid thresholds, choose the highest one, which flags the fewest
    admissions and therefore has the best precision at that recall.
    """
    candidates = [
        threshold_metrics(y, p, t) for t in np.linspace(0.0, 1.0, 10_001)
    ]
    valid = [m for m in candidates if m["recall"] >= target_recall]
    if not valid:
        raise ValueError(
            f"no threshold reaches recall >= {target_recall}; "
            "lower --target-recall"
        )
    return max(valid, key=lambda m: (m["precision"], m["threshold"]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--min-precision", type=float, default=None,
                        help="maximise recall subject to this precision")
    parser.add_argument("--target-recall", type=float, default=None,
                        help="maximise precision subject to this recall")
    parser.add_argument("--evaluate-test", action="store_true")
    args = parser.parse_args()
    if args.min_precision is None and args.target_recall is None:
        args.min_precision = 0.25
    if args.min_precision is not None and args.target_recall is not None:
        parser.error("choose only one of --min-precision / --target-recall")

    train = pd.read_csv(TRAIN_BALANCED_CSV_PATH, keep_default_na=False)
    val = pd.read_csv(VAL_CSV_PATH, keep_default_na=False)
    X_train, y_train = train[MODEL_ATTRIBUTES], train["target"].to_numpy()
    X_val, y_val = val[MODEL_ATTRIBUTES], val["target"].to_numpy()

    r = sampling_fraction()
    model = build_model().fit(X_train, y_train)

    # Raw model probabilities are on the 35%-positive training scale.
    p_val_raw = model.predict_proba(X_val)[:, 1]
    p_val = correct_probabilities(p_val_raw, r)

    if args.target_recall is not None:
        chosen = choose_threshold_for_recall(y_val, p_val, args.target_recall)
        selection_rule = f"max precision with recall >= {args.target_recall:.2f}"
    else:
        chosen = choose_threshold_for_precision(y_val, p_val, args.min_precision)
        selection_rule = f"max recall with precision >= {args.min_precision:.2f}"

    print(f"selection rule           : {selection_rule}")
    print(f"chosen threshold         : {chosen['threshold']:.4f}")
    print(f"validation flagged       : {chosen['flagged']:,} / {len(y_val):,} "
          f"({chosen['flagged_fraction']:.2%})")
    print(f"validation precision     : {chosen['precision']:.4f}")
    print(f"validation catch rate    : {chosen['recall']:.4f}")
    print(f"validation F1            : {chosen['f1']:.4f}")

    output = {
        "r": r,
        "selection_rule": selection_rule,
        "threshold": chosen["threshold"],
        "validation": chosen,
    }

    if args.evaluate_test:
        test = pd.read_csv(TEST_CSV_PATH, keep_default_na=False)
        X_test, y_test = test[MODEL_ATTRIBUTES], test["target"].to_numpy()
        p_test = correct_probabilities(model.predict_proba(X_test)[:, 1], r)
        output["test"] = threshold_metrics(y_test, p_test, chosen["threshold"])
        print("\ntest with the SAME validation threshold:")
        t = output["test"]
        print(f"test flagged             : {t['flagged']:,} / {len(y_test):,} "
              f"({t['flagged_fraction']:.2%})")
        print(f"test precision           : {t['precision']:.4f}")
        print(f"test catch rate          : {t['recall']:.4f}")
        print(f"test F1                  : {t['f1']:.4f}")

    RESULTS.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": model, "r": r, "threshold": chosen["threshold"]},
                RESULTS / "simple_logistic.joblib")
    (RESULTS / "simple_logistic_threshold.json").write_text(
        json.dumps(output, indent=2)
    )
    print("\nwrote results/simple_logistic.joblib")
    print("wrote results/simple_logistic_threshold.json")


if __name__ == "__main__":
    main()
