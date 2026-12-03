"""Train and evaluate the project's gradient-boosting model (M2).

The model and preprocessing mirror ``src/train_logistic.py`` so the comparison
is fair:

    numeric      -> median imputation
    categorical  -> most-frequent imputation -> dense one-hot encoding
    -> HistGradientBoostingClassifier

Why dense one-hot?  The installed scikit-learn version requires dense input for
HistGradientBoostingClassifier.

Usage
-----
Validation only:

    python src/train_gbm.py

After the model has been frozen, evaluate test once:

    python src/train_gbm.py --evaluate-test

The training file is the undersampled training fold.  Probabilities are
therefore corrected back to the natural-prevalence scale with the same
``+log(r)`` correction used for logistic regression.
"""

from __future__ import annotations

import argparse
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from config import (
    CATEGORICAL_ATTRIBUTES,
    MODEL_ATTRIBUTES,
    NUMERIC_ATTRIBUTES,
    RANDOM_SEED,
    RESULTS,
    TEST_CSV_PATH,
    TRAIN_BALANCED_CSV_PATH,
    TRAIN_CSV_PATH,
    VAL_CSV_PATH,
)
from train_logistic import evaluate, load_split, print_metrics, sampling_fraction

MODEL_PATH = RESULTS / "hist_gradient_boosting.joblib"
METRICS_PATH = RESULTS / "hist_gradient_boosting_metrics.json"

HGB_PARAMS = {
    "max_iter": 300,
    "early_stopping": True,
    "random_state": RANDOM_SEED,
}


def build_pipeline() -> Pipeline:
    """Preprocessing + HistGradientBoostingClassifier.

    Trees do not need scaling, so no StandardScaler here.  The one-hot output
    is dense because HistGradientBoostingClassifier rejects sparse input.
    """
    numeric = Pipeline(
        steps=[
            ("impute", SimpleImputer(strategy="median")),
        ]
    )
    categorical = Pipeline(
        steps=[
            ("impute", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )
    preprocess = ColumnTransformer(
        transformers=[
            ("numeric", numeric, NUMERIC_ATTRIBUTES),
            ("categorical", categorical, CATEGORICAL_ATTRIBUTES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return Pipeline(
        steps=[
            ("preprocess", preprocess),
            ("model", HistGradientBoostingClassifier(**HGB_PARAMS)),
        ]
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--evaluate-test",
        action="store_true",
        help="evaluate the frozen model on test exactly once",
    )
    args = parser.parse_args()

    RESULTS.mkdir(parents=True, exist_ok=True)
    r = sampling_fraction()
    print(f"sampling fraction r={r:.6f}, log(r)={np.log(r):.6f}")

    train = load_split(TRAIN_BALANCED_CSV_PATH)
    val = load_split(VAL_CSV_PATH)
    X_train, y_train = train[MODEL_ATTRIBUTES], train["target"]
    X_val, y_val = val[MODEL_ATTRIBUTES], val["target"]

    # Leakage guard: these columns must never be features.
    forbidden = {
        "encounter_id",
        "patient_nbr",
        "target",
        "is_first_encounter",
        "n_stays_total",
    }
    assert not forbidden.intersection(MODEL_ATTRIBUTES)

    pipe = build_pipeline()
    pipe.fit(X_train, y_train)

    val_prob_raw = pipe.predict_proba(X_val)[:, 1]
    val_metrics = evaluate(y_val, val_prob_raw, r)
    print_metrics("Gradient boosting — validation", val_metrics)

    # Train metrics on the natural-prevalence training rows, so the
    # train-vs-validation gap is on a comparable prevalence scale.
    train_natural = load_split(TRAIN_CSV_PATH)
    X_train_natural = train_natural[MODEL_ATTRIBUTES]
    y_train_natural = train_natural["target"]
    train_prob_raw = pipe.predict_proba(X_train_natural)[:, 1]
    train_metrics = evaluate(y_train_natural, train_prob_raw, r)
    print_metrics("Gradient boosting — training rows (natural prevalence)", train_metrics)

    print(
        "\ntrain - validation PR-AUC gap: "
        f"{train_metrics['pr_auc'] - val_metrics['pr_auc']:.4f}"
    )

    output = {
        "model": "HistGradientBoostingClassifier",
        "params": HGB_PARAMS,
        "r": r,
        "log_r": float(np.log(r)),
        "training_file": str(TRAIN_BALANCED_CSV_PATH),
        "train_natural": train_metrics,
        "validation": val_metrics,
        "test_evaluated": False,
    }

    if args.evaluate_test:
        test = load_split(TEST_CSV_PATH)
        X_test, y_test = test[MODEL_ATTRIBUTES], test["target"]
        test_prob_raw = pipe.predict_proba(X_test)[:, 1]
        test_metrics = evaluate(y_test, test_prob_raw, r)
        output["test"] = test_metrics
        output["test_evaluated"] = True
        print_metrics("Gradient boosting — test (evaluated once, at the end)", test_metrics)

    joblib.dump(
        {
            "pipeline": pipe,
            "r": r,
            "log_r": float(np.log(r)),
            "feature_columns": MODEL_ATTRIBUTES,
            "params": HGB_PARAMS,
        },
        MODEL_PATH,
    )
    METRICS_PATH.write_text(json.dumps(output, indent=2))

    print(f"\nwrote {MODEL_PATH}")
    print(f"wrote {METRICS_PATH}")


if __name__ == "__main__":
    main()
