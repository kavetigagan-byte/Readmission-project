import pandas as pd

from src.config import (
    COHORT_PATH,
    MODEL_ATTRIBUTES,
    NUMERIC_ATTRIBUTES,
    CATEGORICAL_ATTRIBUTES,
    AUXILIARY_COLUMNS,
    EXPECTED_PREVALENCE
)


def inspect_cohort():

    print("=" * 70)
    print("ROLE B - COHORT VERIFICATION")
    print("=" * 70)

    # --------------------------------------------------
    # 1. Load original cohort
    # --------------------------------------------------

    print("\nLoading cohort:", COHORT_PATH)

    df = pd.read_parquet(COHORT_PATH)

    print("\nDataset shape:", df.shape)

    # --------------------------------------------------
    # 2. Verify required columns
    # --------------------------------------------------

    required_columns = (
        MODEL_ATTRIBUTES
        + ["target", "patient_nbr"]
    )

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    print("\nAll required columns are present.")

    # --------------------------------------------------
    # 3. Verify cohort size
    # --------------------------------------------------

    print("\nAdmissions:", len(df))

    print(
        "Unique patients:",
        df["patient_nbr"].nunique()
    )

    print(
        "Repeated admissions:",
        len(df) - df["patient_nbr"].nunique()
    )

    # --------------------------------------------------
    # 4. Verify target distribution
    # --------------------------------------------------

    print("\nTARGET DISTRIBUTION")

    print(df["target"].value_counts(dropna=False))

    print("\nTarget percentages:")

    print(
        df["target"].value_counts(
            normalize=True,
            dropna=False
        ) * 100
    )

    positive_rate = df["target"].mean()

    print("\nObserved prevalence:", positive_rate)

    print("Expected prevalence:", EXPECTED_PREVALENCE)

    # --------------------------------------------------
    # 5. Verify predictor attributes
    # --------------------------------------------------

    print("\nNUMERIC ATTRIBUTES")

    for col in NUMERIC_ATTRIBUTES:

        print(
            f"{col}: "
            f"min={df[col].min()}, "
            f"max={df[col].max()}, "
            f"mean={df[col].mean():.3f}"
        )

    print("\nCATEGORICAL ATTRIBUTES")

    for col in CATEGORICAL_ATTRIBUTES:

        print(f"\n{col}")

        print(df[col].value_counts(dropna=False))

    # --------------------------------------------------
    # 6. Missing value analysis
    # --------------------------------------------------

    print("\nMISSING VALUES")

    missing = df[
        MODEL_ATTRIBUTES + ["target", "patient_nbr"]
    ].isnull().sum()

    print(missing)

    # --------------------------------------------------
    # 7. Verify predictor count
    # --------------------------------------------------

    print("\nApproved predictor count:", len(MODEL_ATTRIBUTES))

    print("Numeric predictors:", len(NUMERIC_ATTRIBUTES))

    print("Categorical predictors:", len(CATEGORICAL_ATTRIBUTES))

    # --------------------------------------------------
    # 8. Check forbidden predictors
    # --------------------------------------------------

    forbidden = [
        "encounter_id",
        "is_first_encounter",
        "n_stays_total"
    ]

    print("\nForbidden predictors present in cohort:")

    for col in forbidden:
        print(f"{col}: {col in df.columns}")

    print("\n" + "=" * 70)
    print("COHORT VERIFICATION COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    inspect_cohort()