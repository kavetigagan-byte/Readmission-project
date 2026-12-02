import pandas as pd

from src.config import ROOT, COHORT_PATH
from src.statistical_analysis import (
    prepare_regression_data,
    run_multivariable_regression
)


# ============================================================
# B6: SENSITIVITY ANALYSIS
# Exclude admissions with original readmission status >30
# ============================================================

RAW_DATA_PATH = ROOT / "data" / "raw" / "diabetic_data.csv"

OUTPUT_DIR = ROOT / "results" / "statistical_analysis"

SENSITIVITY_RESULTS_PATH = (
    OUTPUT_DIR / "sensitivity_adjusted_associations.csv"
)

COMPARISON_PATH = (
    OUTPUT_DIR / "sensitivity_comparison.csv"
)

SUMMARY_PATH = (
    OUTPUT_DIR / "sensitivity_model_summary.txt"
)

COHORT_SUMMARY_PATH = (
    OUTPUT_DIR / "sensitivity_cohort_summary.txt"
)


def recover_original_labels(cohort, raw):

    print("\nSTEP 1: RECOVERING ORIGINAL READMISSION LABELS")

    cohort = cohort.copy()
    raw = raw.copy()

    cohort["encounter_id"] = (
        cohort["encounter_id"].astype(str)
    )

    raw["encounter_id"] = (
        raw["encounter_id"].astype(str)
    )

    if raw["encounter_id"].duplicated().any():
        raise ValueError(
            "Duplicate encounter IDs found in raw dataset."
        )

    matched = cohort[["encounter_id"]].merge(
        raw[["encounter_id", "readmitted"]],
        on="encounter_id",
        how="left",
        validate="one_to_one"
    )

    if matched["readmitted"].isna().any():
        raise ValueError(
            "Some cohort admissions could not be matched."
        )

    allowed_labels = {"NO", ">30", "<30"}

    observed_labels = set(
        matched["readmitted"].unique()
    )

    if not observed_labels.issubset(allowed_labels):
        raise ValueError(
            f"Unexpected readmission labels: {observed_labels}"
        )

    cohort["readmitted"] = matched["readmitted"].values

    # Verify the original binary target.
    expected_target = (
        cohort["readmitted"] == "<30"
    ).astype(int)

    if not (
        cohort["target"].astype(int).to_numpy()
        == expected_target.to_numpy()
    ).all():

        raise ValueError(
            "Recovered labels do not agree with the existing target."
        )

    print("Cohort rows:", len(cohort))
    print("Successfully matched:", len(matched))
    print("Unmatched:", matched["readmitted"].isna().sum())

    print("\nOriginal label distribution:")
    print(cohort["readmitted"].value_counts())

    return cohort


def create_sensitivity_cohort(cohort):

    print("\nSTEP 2: CREATING SENSITIVITY COHORT")

    original_count = len(cohort)

    # Exclude only admissions labelled >30.
    sensitivity_cohort = cohort[
        cohort["readmitted"] != ">30"
    ].copy()

    # Recreate the binary outcome:
    # <30 = 1
    # NO  = 0

    sensitivity_cohort["target"] = (
        sensitivity_cohort["readmitted"] == "<30"
    ).astype(int)

    sensitivity_cohort = sensitivity_cohort.drop(
        columns=["readmitted"]
    )

    print("Original admissions:", original_count)
    print("Excluded (>30):", original_count - len(sensitivity_cohort))
    print("Sensitivity admissions:", len(sensitivity_cohort))

    print("\nSensitivity target distribution:")
    print(sensitivity_cohort["target"].value_counts())

    print(
        "\nSensitivity prevalence:",
        round(sensitivity_cohort["target"].mean() * 100, 3),
        "%"
    )

    return sensitivity_cohort


def save_cohort_summary(original_cohort, sensitivity_cohort):

    with open(COHORT_SUMMARY_PATH, "w", encoding="utf-8") as f:

        f.write("B6 - SENSITIVITY COHORT SUMMARY\n")
        f.write("=" * 50 + "\n\n")

        f.write(
            f"Original cohort size: {len(original_cohort)}\n"
        )

        f.write(
            f"Sensitivity cohort size: {len(sensitivity_cohort)}\n"
        )

        f.write(
            f"Excluded admissions (>30): "
            f"{len(original_cohort) - len(sensitivity_cohort)}\n\n"
        )

        f.write("Original labels:\n")
        f.write(
            original_cohort["readmitted"]
            .value_counts()
            .to_string()
        )

        f.write("\n\nSensitivity target:\n")
        f.write(
            sensitivity_cohort["target"]
            .value_counts()
            .to_string()
        )


def compare_results(sensitivity_results):

    print("\nSTEP 4: COMPARING B5 AND B6")

    original_path = (
        OUTPUT_DIR / "adjusted_associations.csv"
    )

    original_results = pd.read_csv(original_path)

    comparison = original_results.merge(
        sensitivity_results,
        on="term",
        how="outer",
        suffixes=("_original", "_sensitivity"),
        validate="one_to_one"
    )

    comparison["OR_difference"] = (
        comparison["adjusted_odds_ratio_sensitivity"]
        - comparison["adjusted_odds_ratio_original"]
    )

    comparison["OR_percentage_change"] = (
        comparison["OR_difference"]
        / comparison["adjusted_odds_ratio_original"]
    ) * 100

    comparison.to_csv(
        COMPARISON_PATH,
        index=False
    )

    print("\nB5 vs B6 comparison:")
    print(
        comparison[
            [
                "term",
                "adjusted_odds_ratio_original",
                "adjusted_odds_ratio_sensitivity",
                "OR_difference",
                "OR_percentage_change"
            ]
        ].to_string(index=False)
    )

    print("\nComparison saved:", COMPARISON_PATH)


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 65)
    print("B6 - SENSITIVITY ANALYSIS")
    print("=" * 65)

    # Load datasets.
    print("\nLoading datasets...")

    cohort = pd.read_parquet(COHORT_PATH)

    raw = pd.read_csv(
        RAW_DATA_PATH,
        dtype=str,
        keep_default_na=False
    )

    # Recover original labels.
    original_cohort = recover_original_labels(
        cohort,
        raw
    )

    # Create sensitivity cohort.
    sensitivity_cohort = create_sensitivity_cohort(
        original_cohort
    )

    save_cohort_summary(
        original_cohort,
        sensitivity_cohort
    )

    # Prepare regression data using the existing B5 function.
    print("\nSTEP 3: PREPARING REGRESSION DATA")

    regression_df = prepare_regression_data(
        sensitivity_cohort
    )

    print("Regression dataset shape:", regression_df.shape)

    print(
        "Unique patients:",
        regression_df["patient_nbr"].nunique()
    )

    # Run the same multivariable model used in B5.
    print("\nRUNNING SENSITIVITY LOGISTIC REGRESSION")

    model_result, sensitivity_results = (
        run_multivariable_regression(regression_df)
    )

    print("\nSENSITIVITY MODEL RESULTS")

    print(
        sensitivity_results.to_string(index=False)
    )

    # Save results.
    sensitivity_results.to_csv(
        SENSITIVITY_RESULTS_PATH,
        index=False
    )

    with open(
        SUMMARY_PATH,
        "w",
        encoding="utf-8"
    ) as f:

        f.write(model_result.summary().as_text())

    print("\nSensitivity results saved:")
    print(SENSITIVITY_RESULTS_PATH)

    print("\nModel summary saved:")
    print(SUMMARY_PATH)

    # Compare against original B5.
    compare_results(sensitivity_results)

    print("\n" + "=" * 65)
    print("B6 COMPLETED SUCCESSFULLY")
    print("=" * 65)


if __name__ == "__main__":
    main()