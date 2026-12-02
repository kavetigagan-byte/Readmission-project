import pandas as pd
import hashlib
import numpy as np
from pathlib import Path
import numpy as np
import statsmodels.api as sm

from scipy.stats import chi2
from statsmodels.stats.multitest import multipletests
from patsy.contrasts import Treatment
from src.config import RESULTS

from src.config import (
    COHORT_PATH,
    MODEL_ATTRIBUTES,
    NUMERIC_ATTRIBUTES,
    CATEGORICAL_ATTRIBUTES,
)


# ---------------------------------------------------------
# REFERENCE CATEGORIES
# ---------------------------------------------------------

REFERENCE_CATEGORIES = {
    "age": "75",
    "gender": "Female",
    "race": "Caucasian",
    "admission_type_id": 1,
    "discharge_disposition_id": 1,
    "diag_1_group": "Circulatory",
    "A1Cresult": "Not_measured",
    "insulin": "No",
}


# ---------------------------------------------------------
# RARE CATEGORY CANDIDATES
# ---------------------------------------------------------

RARE_CATEGORY_CANDIDATES = {
    "admission_type_id": [4, 7],
    "discharge_disposition_id": [12, 9, 15, 28, 23],
}


# ---------------------------------------------------------
# LOAD COHORT
# ---------------------------------------------------------

def load_cohort():

    print("Loading v2 cohort...")

    df = pd.read_parquet(COHORT_PATH)

    print("Loaded:", df.shape)

    return df


# ---------------------------------------------------------
# CREATE STATISTICAL DATASET
# ---------------------------------------------------------

def prepare_statistical_dataset(df):

    required_columns = (
        MODEL_ATTRIBUTES
        + ["target", "patient_nbr"]
    )

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing columns: {missing}"
        )

    analysis_df = df[required_columns].copy()

    if analysis_df["target"].isnull().any():
        raise ValueError("Target contains missing values.")

    if analysis_df["patient_nbr"].isnull().any():
        raise ValueError("Patient identifier contains missing values.")

    if not set(analysis_df["target"].unique()).issubset({0, 1}):
        raise ValueError("Target must be binary: 0 or 1.")

    return analysis_df


# ---------------------------------------------------------
# DATASET INFORMATION
# ---------------------------------------------------------

def inspect_statistical_dataset(df):

    print("\n" + "=" * 65)
    print("STATISTICAL DATASET")
    print("=" * 65)

    print("\nShape:", df.shape)

    print("\nPredictors:", len(MODEL_ATTRIBUTES))

    print("Numeric:", len(NUMERIC_ATTRIBUTES))

    print("Categorical:", len(CATEGORICAL_ATTRIBUTES))

    print("\nTarget distribution:")

    print(df["target"].value_counts())

    print("\nPatient count:")

    print(df["patient_nbr"].nunique())

    print(
        "\nPatients with repeated admissions:",
        (df.groupby("patient_nbr").size() > 1).sum()
    )


# ---------------------------------------------------------
# RARE CATEGORY REPORT
# ---------------------------------------------------------

def report_rare_categories(df):

    print("\n" + "=" * 65)
    print("RARE CATEGORY REPORT")
    print("=" * 65)

    for column, rare_values in RARE_CATEGORY_CANDIDATES.items():

        print(f"\n{column}")

        counts = df[column].value_counts(dropna=False)

        for category in rare_values:

            print(
                f"Category {category}: "
                f"{counts.get(category, 0)}"
            )


# ---------------------------------------------------------
# REFERENCE CATEGORY VALIDATION
# ---------------------------------------------------------

def validate_reference_categories(df):

    print("\n" + "=" * 65)
    print("REFERENCE CATEGORY VALIDATION")
    print("=" * 65)

    for column, reference in REFERENCE_CATEGORIES.items():

        # A1C is renamed only in regression preprocessing
        if column == "A1Cresult":
            available_values = (
                df[column]
                .astype(str)
                .replace({"None": "Not_measured"})
            )
        else:
            available_values = df[column]

        if column == "age":
            reference = int(reference)

        if reference not in available_values.values:
            raise ValueError(
                f"Reference {reference} not found in {column}"
            )

        print(f"{column}: {reference} - VALID")

def categorical_descriptive_statistics(df):

    records = []

    for column in CATEGORICAL_ATTRIBUTES:

        grouped = df.groupby(
            column,
            dropna=False
        ).agg(
            count=("target", "size"),
            readmissions=("target", "sum"),
            readmission_rate=("target", "mean")
        ).reset_index()

        grouped["variable"] = column

        grouped["category"] = (
            grouped[column].astype(str)
        )

        grouped["percentage"] = (
            grouped["count"] / len(df) * 100
        )

        grouped["readmission_rate"] *= 100

        grouped = grouped[
            [
                "variable",
                "category",
                "count",
                "percentage",
                "readmissions",
                "readmission_rate"
            ]
        ]

        records.append(grouped)

    result = pd.concat(
        records,
        ignore_index=True
    )

    return result

def numeric_descriptive_statistics(df):

    records = []

    for column in NUMERIC_ATTRIBUTES:

        for target_value in [0, 1]:

            subset = df.loc[
                df["target"] == target_value,
                column
            ]

            records.append({

                "variable": column,

                "target": target_value,

                "count": len(subset),

                "mean": subset.mean(),

                "std": subset.std(),

                "median": subset.median(),

                "q25": subset.quantile(0.25),

                "q75": subset.quantile(0.75),

                "min": subset.min(),

                "max": subset.max()

            })

    return pd.DataFrame(records)

def save_descriptive_statistics(
    categorical_stats,
    numeric_stats
):

    output_dir = RESULTS / "statistical_analysis"

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    categorical_path = (
        output_dir / "categorical_descriptive.csv"
    )

    numeric_path = (
        output_dir / "numeric_descriptive.csv"
    )

    categorical_stats.to_csv(
        categorical_path,
        index=False
    )

    numeric_stats.to_csv(
        numeric_path,
        index=False
    )

    print("\nDescriptive statistics saved.")

    print(categorical_path)

    print(numeric_path)

def prepare_regression_data(df):

    data = df.copy()

    # Convert categorical variables to strings
    for col in CATEGORICAL_ATTRIBUTES:
        data[col] = data[col].astype(str)

    # Rename the A1C category safely
    data["A1Cresult"] = data["A1Cresult"].replace(
        "None",
        "Not_measured"
    )

    # Admission type
    data["admission_type_id"] = (
        data["admission_type_id"].replace({
            "4": "Other",
            "7": "Other"
        })
    )

    # Rare discharge categories
    rare_discharge = [
        "8", "9", "10", "12", "15",
        "16", "17", "23", "24", "27", "28"
    ]

    data["discharge_disposition_id"] = (
        data["discharge_disposition_id"].replace(
            rare_discharge,
            "Other"
        )
    )

    # Merge missing diagnosis group
    data["diag_1_group"] = (
        data["diag_1_group"].replace({
            "Missing": "Other"
        })
    )

    return data

def run_univariate_regression(df):

    association_records = []
    predictor_records = []

    for variable in MODEL_ATTRIBUTES:

        print(f"\nAnalyzing: {variable}")

        if variable in CATEGORICAL_ATTRIBUTES:

            reference = str(
                REFERENCE_CATEGORIES[variable]
            )

            formula = (
                f'target ~ C({variable}, '
                f'Treatment(reference="{reference}"))'
            )

        else:

            formula = f"target ~ {variable}"

        model = sm.formula.glm(
            formula=formula,
            data=df,
            family=sm.families.Binomial()
        )

        result = model.fit(
            cov_type="cluster",
            cov_kwds={
                "groups": df["patient_nbr"]
            }
        )

        params = result.params
        standard_errors = result.bse
        pvalues = result.pvalues
        covariance = result.cov_params()

        terms = [
            term for term in params.index
            if term != "Intercept"
        ]

        # Overall predictor-level Wald test
        beta = params.loc[terms].to_numpy()

        cov = covariance.loc[
            terms, terms
        ].to_numpy()

        wald_statistic = (
            beta @ np.linalg.solve(cov, beta)
        )

        overall_p = chi2.sf(
            wald_statistic,
            df=len(terms)
        )

        predictor_records.append({
            "variable": variable,
            "overall_wald_statistic": wald_statistic,
            "degrees_of_freedom": len(terms),
            "overall_p_value": overall_p
        })

        # Reference category
        if variable in CATEGORICAL_ATTRIBUTES:

            association_records.append({
                "variable": variable,
                "category": reference,
                "reference": reference,
                "odds_ratio": 1.0,
                "ci_lower": np.nan,
                "ci_upper": np.nan,
                "p_value": np.nan,
                "overall_p_value": overall_p
            })

        # Individual coefficients
        for term in terms:

            beta_value = params[term]
            se = standard_errors[term]

            lower = beta_value - 1.96 * se
            upper = beta_value + 1.96 * se

            if variable in CATEGORICAL_ATTRIBUTES:

                category = term.split("[T.")[-1].rstrip("]")

            else:

                category = "Per unit increase"

            association_records.append({

                "variable": variable,

                "category": category,

                "reference": (
                    reference
                    if variable in CATEGORICAL_ATTRIBUTES
                    else "Per unit"
                ),

                "odds_ratio": np.exp(beta_value),

                "ci_lower": np.exp(lower),

                "ci_upper": np.exp(upper),

                "p_value": pvalues[term],

                "overall_p_value": overall_p

            })

    associations = pd.DataFrame(
        association_records
    )

    predictor_tests = pd.DataFrame(
        predictor_records
    )

    # FDR correction across 15 predictor-level tests
    predictor_tests["fdr_q_value"] = (
        multipletests(
            predictor_tests["overall_p_value"],
            method="fdr_bh"
        )[1]
    )

    return associations, predictor_tests

def run_multivariable_regression(df):

    print("\n" + "=" * 70)
    print("B5 - MULTIVARIABLE LOGISTIC REGRESSION")
    print("=" * 70)

    formula_parts = []

    # Numeric predictors
    formula_parts.extend(NUMERIC_ATTRIBUTES)

    # Categorical predictors with explicit references
    for variable in CATEGORICAL_ATTRIBUTES:

        reference = REFERENCE_CATEGORIES[variable]

        formula_parts.append(
            f'C({variable}, Treatment(reference="{reference}"))'
        )

    formula = "target ~ " + " + ".join(formula_parts)

    print("\nModel formula:")
    print(formula)

    # Fit logistic regression
    model = sm.formula.glm(
        formula=formula,
        data=df,
        family=sm.families.Binomial()
    )

    result = model.fit(
        cov_type="cluster",
        cov_kwds={
            "groups": df["patient_nbr"]
        }
    )

    print("\nModel observations:", int(result.nobs))

    print("Patient clusters:", df["patient_nbr"].nunique())

    print("\nConvergence:", result.converged)

    # Extract coefficients and clustered confidence intervals
    confidence_intervals = result.conf_int()

    records = []

    for term in result.params.index:

        if term == "Intercept":
            continue

        beta = result.params[term]

        lower = confidence_intervals.loc[term, 0]

        upper = confidence_intervals.loc[term, 1]

        p_value = result.pvalues[term]

        records.append({

            "term": term,

            "log_odds_coefficient": beta,

            "adjusted_odds_ratio": np.exp(beta),

            "ci_lower": np.exp(lower),

            "ci_upper": np.exp(upper),

            "p_value": p_value

        })

    adjusted_results = pd.DataFrame(records)

    return result, adjusted_results

def save_univariate_results(
    associations,
    predictor_tests
):

    output_dir = RESULTS / "statistical_analysis"

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    associations.to_csv(
        output_dir / "crude_associations.csv",
        index=False
    )

    predictor_tests.to_csv(
        output_dir / "univariate_predictor_tests.csv",
        index=False
    )

    print("\nUnivariate results saved.")

def save_adjusted_results(adjusted_results):

    output_dir = RESULTS / "statistical_analysis"

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        output_dir / "adjusted_associations.csv"
    )

    adjusted_results.to_csv(
        output_path,
        index=False
    )

    print("\nAdjusted associations saved:")
    print(output_path)

# ---------------------------------------------------------
# MAIN
# ---------------------------------------------------------

def main():

    df = load_cohort()

    analysis_df = prepare_statistical_dataset(df)

    inspect_statistical_dataset(analysis_df)

    report_rare_categories(analysis_df)

    validate_reference_categories(analysis_df)

    # B3: Descriptive statistics

    print("\n" + "=" * 65)
    print("B3 - DESCRIPTIVE STATISTICAL ANALYSIS")
    print("=" * 65)

    categorical_stats = (
        categorical_descriptive_statistics(analysis_df)
    )

    numeric_stats = (
        numeric_descriptive_statistics(analysis_df)
    )

    print("\nCATEGORICAL STATISTICS")

    print(categorical_stats.to_string(index=False))

    print("\nNUMERICAL STATISTICS")

    print(numeric_stats.to_string(index=False))

    save_descriptive_statistics(
        categorical_stats,
        numeric_stats
    )

    print("\nB3 COMPLETED.")

    # B4: Univariate logistic regression

    print("\n" + "=" * 65)
    print("B4 - UNIVARIATE LOGISTIC REGRESSION")
    print("=" * 65)

    regression_df = prepare_regression_data(analysis_df)

    associations, predictor_tests = (
        run_univariate_regression(regression_df)
    )

    print("\nPREDICTOR-LEVEL RESULTS")

    print(
        predictor_tests.sort_values(
            "fdr_q_value"
        ).to_string(index=False)
    )

    save_univariate_results(
        associations,
        predictor_tests
    )

    print("\nB4 COMPLETED.")
# --------------------------------------------------
# B5: MULTIVARIABLE LOGISTIC REGRESSION
# --------------------------------------------------

    model_result, adjusted_results = (
        run_multivariable_regression(regression_df)
    )

    print("\nADJUSTED ASSOCIATION RESULTS")

    print(
        adjusted_results.to_string(index=False)
    )

    save_adjusted_results(adjusted_results)

    # Save complete model summary

    summary_path = (
        RESULTS
        / "statistical_analysis"
        / "multivariable_model_summary.txt"
    )

    with open(summary_path, "w", encoding="utf-8") as f:

        f.write(model_result.summary().as_text())

    print("\nModel summary saved:", summary_path)

    print("\nB5 COMPLETED.")

if __name__ == "__main__":
    main()