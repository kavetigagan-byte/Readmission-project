"""Train, tune and evaluate the project's logistic-regression model.

The production model is deliberately a scikit-learn Pipeline:

    numeric -> median imputation -> standardisation
    categorical -> most-frequent imputation -> one-hot encoding
    -> L2-regularised logistic regression

Usage
-----
Tune C on validation only:

    python src/train_logistic.py

After validating, evaluate the chosen model on test exactly once:

    python src/train_logistic.py --evaluate-test

Why the split matters
---------------------
The model is fitted on ``train_undersampled.csv``. Validation and test rows are
never undersampled. Because the training negatives were sampled, the model's
probabilities are corrected by

    p_true = sigmoid(logit(p_model) + log(r))

before Brier score or calibration are reported. Rank-based metrics (PR-AUC,
ROC-AUC) do not need the correction, but we still use corrected probabilities
so every downstream report is on the natural-prevalence scale.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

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

MODEL_PATH = RESULTS / "logistic_regression.joblib"
METRICS_PATH = RESULTS / "logistic_regression_metrics.json"
COEFFICIENTS_PATH = RESULTS / "logistic_regression_coefficients.csv"
TUNING_GRID = (0.01, 0.1, 1.0)


def load_split(path: Path) -> pd.DataFrame:
    """Read a split with A1Cresult='None' kept as a string, not NaN."""
    df = pd.read_csv(path, keep_default_na=False)
    missing = [c for c in MODEL_ATTRIBUTES + ["target"] if c not in df.columns]
    if missing:
        raise ValueError(f"{path} is missing columns: {missing}")
    return df


def sampling_fraction() -> float:
    """Load and verify r = negatives kept / negatives available."""
    report_path = RESULTS / "undersample.json"
    if not report_path.exists():
        raise FileNotFoundError(
            "results/undersample.json not found; run src/make_datasets.py first"
        )
    report = json.loads(report_path.read_text())
    r = float(report["r"])
    if not 0.0 < r <= 1.0:
        raise ValueError(f"invalid sampling fraction r={r}")

    # Independently verify the fraction from the natural and undersampled
    # training files. This catches stale result files.
    natural = pd.read_csv(TRAIN_CSV_PATH, usecols=["target"])
    balanced = pd.read_csv(TRAIN_BALANCED_CSV_PATH, usecols=["target"])
    n_neg_available = int((natural["target"] == 0).sum())
    n_neg_kept = int((balanced["target"] == 0).sum())
    verified_r = n_neg_kept / n_neg_available
    if not np.isclose(r, verified_r, atol=1e-12):
        raise ValueError(
            f"stored r={r} disagrees with files (r={verified_r}); "
            "rebuild the datasets"
        )
    return r


def build_pipeline(C: float) -> Pipeline:
    """Build preprocessing + logistic regression as one leakage-safe object."""
    numeric = Pipeline(
        steps=[
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]
    )
    categorical = Pipeline(
        steps=[
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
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
    # scikit-learn 1.9 uses l1_ratio=0 for pure L2. (The old
    # penalty="l2" spelling is deprecated in this version.)
    model = LogisticRegression(
        C=C,
        l1_ratio=0.0,
        solver="lbfgs",
        max_iter=5_000,
        random_state=RANDOM_SEED,
    )
    return Pipeline([("preprocess", preprocess), ("model", model)])


def correct_undersampled_probabilities(p_model, r: float):
    """Map probabilities learned on the 35%-positive sample back to natural scale."""
    p_model = np.clip(np.asarray(p_model, dtype=np.float64), 1e-12, 1.0 - 1e-12)
    logit = np.log(p_model) - np.log1p(-p_model)
    corrected_logit = logit + np.log(r)
    # Stable logistic for any real-valued corrected logit.
    return np.where(
        corrected_logit >= 0.0,
        1.0 / (1.0 + np.exp(-corrected_logit)),
        np.exp(corrected_logit) / (1.0 + np.exp(corrected_logit)),
    )


def calibration_slope_intercept(y_true, y_prob):
    """Fit y ~ logistic(a + b * logit(p)).

    Perfect calibration gives intercept a=0 and slope b=1. This is a standard
    weak-calibration diagnostic, not a correction applied to the model.
    """
    y_true = np.asarray(y_true)
    p = np.clip(np.asarray(y_prob, dtype=np.float64), 1e-12, 1.0 - 1e-12)
    logit_p = (np.log(p) - np.log1p(-p)).reshape(-1, 1)
    # C=np.inf means no penalty: we are measuring calibration, not shrinking.
    cal = LogisticRegression(
        C=np.inf, solver="lbfgs", max_iter=1_000, tol=1e-10
    )
    cal.fit(logit_p, y_true)
    return float(cal.intercept_[0]), float(cal.coef_[0, 0])


def capacity_table(y_true, y_score, fractions=(0.02, 0.05, 0.10, 0.20)):
    """Operational precision/recall/lift for flagging the highest-risk rows."""
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    n = len(y_true)
    n_pos = int(y_true.sum())
    prevalence = n_pos / n
    order = np.argsort(-y_score)
    rows = []
    for frac in fractions:
        k = max(1, int(round(frac * n)))
        flagged = order[:k]
        true_pos = int(y_true[flagged].sum())
        precision = true_pos / k
        recall = true_pos / n_pos if n_pos else 0.0
        rows.append(
            {
                "fraction": float(frac),
                "k": int(k),
                "true_positives": true_pos,
                "precision": float(precision),
                "recall": float(recall),
                "lift": float(precision / prevalence) if prevalence else None,
            }
        )
    return rows


def evaluate(y_true, y_prob, r: float):
    """Metrics on natural-prevalence rows using corrected probabilities."""
    y_true = np.asarray(y_true)
    p_correct = correct_undersampled_probabilities(y_prob, r)
    prevalence = float(np.mean(y_true))
    intercept, slope = calibration_slope_intercept(y_true, p_correct)
    return {
        "n_rows": int(len(y_true)),
        "n_positives": int(y_true.sum()),
        "prevalence": prevalence,
        "pr_auc": float(average_precision_score(y_true, p_correct)),
        "roc_auc": float(roc_auc_score(y_true, p_correct)),
        "brier": float(brier_score_loss(y_true, p_correct)),
        "brier_baseline": float(prevalence * (1.0 - prevalence)),
        "pr_auc_baseline": prevalence,
        "calibration_intercept": intercept,
        "calibration_slope": slope,
        "mean_predicted_risk": float(np.mean(p_correct)),
        "capacity": capacity_table(y_true, p_correct),
    }


def print_metrics(label: str, metrics: dict):
    print(f"\n{label}")
    print("-" * len(label))
    print(f"rows / positives      : {metrics['n_rows']:,} / {metrics['n_positives']:,}")
    print(f"prevalence            : {metrics['prevalence']:.4f}")
    print(f"PR-AUC (baseline)     : {metrics['pr_auc']:.4f} ({metrics['pr_auc_baseline']:.4f})")
    print(f"ROC-AUC               : {metrics['roc_auc']:.4f}")
    print(f"Brier (baseline)      : {metrics['brier']:.4f} ({metrics['brier_baseline']:.4f})")
    print(
        "calibration intercept : "
        f"{metrics['calibration_intercept']:.4f}  (ideal 0)"
    )
    print(f"calibration slope     : {metrics['calibration_slope']:.4f}  (ideal 1)")
    print(f"mean predicted risk   : {metrics['mean_predicted_risk']:.4f}")
    print("\ncapacity:")
    print(f"{'top %':>7} {'flagged':>8} {'TP':>6} {'precision':>10} {'recall':>8} {'lift':>7}")
    for row in metrics["capacity"]:
        print(
            f"{row['fraction'] * 100:>6.0f}% {row['k']:>8,} {row['true_positives']:>6,} "
            f"{row['precision']:>10.4f} {row['recall']:>8.4f} {row['lift']:>7.2f}"
        )


def save_coefficients(pipe: Pipeline):
    """Write encoded feature names and their coefficients, sorted by |coef|."""
    feature_names = pipe.named_steps["preprocess"].get_feature_names_out()
    coefficients = pipe.named_steps["model"].coef_[0]
    table = pd.DataFrame(
        {"feature": feature_names, "coefficient": coefficients}
    )
    table["abs_coefficient"] = table["coefficient"].abs()
    table = table.sort_values("abs_coefficient", ascending=False)
    table.to_csv(COEFFICIENTS_PATH, index=False)
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--evaluate-test",
        action="store_true",
        help="evaluate the selected model on test exactly once, at the end",
    )
    args = parser.parse_args()

    RESULTS.mkdir(parents=True, exist_ok=True)
    r = sampling_fraction()
    print(f"sampling fraction r={r:.6f}, log(r)={np.log(r):.6f}")

    train = load_split(TRAIN_BALANCED_CSV_PATH)
    val = load_split(VAL_CSV_PATH)
    X_train, y_train = train[MODEL_ATTRIBUTES], train["target"]
    X_val, y_val = val[MODEL_ATTRIBUTES], val["target"]

    # Basic leakage guards from the experiment specification.
    forbidden = {"encounter_id", "patient_nbr", "target", "is_first_encounter", "n_stays_total"}
    assert not forbidden.intersection(MODEL_ATTRIBUTES)
    assert train["target"].sum() == pd.read_csv(
        TRAIN_CSV_PATH, usecols=["target"]
    )["target"].sum()

    candidates = {}
    fitted = {}
    print("\nValidation tuning (selection metric: PR-AUC):")
    print(f"{'C':>8} {'val PR-AUC':>12} {'val ROC-AUC':>12} {'val Brier':>11} {'iters':>7}")
    for C in TUNING_GRID:
        pipe = build_pipeline(C)
        pipe.fit(X_train, y_train)
        val_prob_raw = pipe.predict_proba(X_val)[:, 1]
        metrics = evaluate(y_val, val_prob_raw, r)
        candidates[C] = metrics
        fitted[C] = pipe
        print(
            f"{C:>8g} {metrics['pr_auc']:>12.4f} {metrics['roc_auc']:>12.4f} "
            f"{metrics['brier']:>11.4f} {pipe.named_steps['model'].n_iter_[0]:>7d}"
        )

    best_C = max(TUNING_GRID, key=lambda c: candidates[c]["pr_auc"])
    best_pipe = fitted[best_C]
    best_val = candidates[best_C]
    print(f"\nselected C={best_C:g} by validation PR-AUC")
    print_metrics("Validation", best_val)

    joblib.dump(
        {
            "pipeline": best_pipe,
            "C": best_C,
            "r": r,
            "log_r": float(np.log(r)),
            "feature_columns": MODEL_ATTRIBUTES,
            "training_file": str(TRAIN_BALANCED_CSV_PATH),
        },
        MODEL_PATH,
    )
    coef_table = save_coefficients(best_pipe)

    output = {
        "model": "L2 logistic regression",
        "selection_metric": "validation PR-AUC",
        "best_C": best_C,
        "C_grid": list(TUNING_GRID),
        "r": r,
        "log_r": float(np.log(r)),
        "validation": best_val,
        "validation_by_C": {str(c): m for c, m in candidates.items()},
        "top_coefficients": coef_table.head(20).to_dict(orient="records"),
        "test_evaluated": False,
    }

    if args.evaluate_test:
        test = load_split(TEST_CSV_PATH)
        X_test, y_test = test[MODEL_ATTRIBUTES], test["target"]
        test_prob_raw = best_pipe.predict_proba(X_test)[:, 1]
        test_metrics = evaluate(y_test, test_prob_raw, r)
        output["test"] = test_metrics
        output["test_evaluated"] = True
        print_metrics("Test (evaluated once, at the end)", test_metrics)

    METRICS_PATH.write_text(json.dumps(output, indent=2))
    print(f"\nwrote {MODEL_PATH}")
    print(f"wrote {METRICS_PATH}")
    print(f"wrote {COEFFICIENTS_PATH}")


if __name__ == "__main__":
    main()
