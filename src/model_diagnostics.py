import pandas as pd
import numpy as np
from statsmodels.tools.tools import add_constant

from statsmodels.stats.outliers_influence import variance_inflation_factor

from src.config import (
    COHORT_PATH,
    RESULTS,
    NUMERIC_ATTRIBUTES,
    CATEGORICAL_ATTRIBUTES
)

from src.statistical_analysis import prepare_regression_data


# ============================================================
# B7 - MODEL DIAGNOSTICS
# ============================================================

OUTPUT_DIR = RESULTS / "statistical_analysis"


def calculate_vif(df):

    print("\n" + "=" * 65)
    print("B7.1 - VARIANCE INFLATION FACTOR")
    print("=" * 65)

    X = df[NUMERIC_ATTRIBUTES].copy().astype(float)
    X = X.loc[:, X.nunique() > 1]

    X = add_constant(X)

    vif_results = []

    for i, column in enumerate(X.columns):
        if column == "const":
            continue

        vif = variance_inflation_factor(X.values, i)

        vif_results.append({
            "variable": column,
            "VIF": vif
        })

    vif_df = pd.DataFrame(vif_results)

    vif_df = vif_df.sort_values(
        "VIF",
        ascending=False
    )

    print(vif_df.to_string(index=False))

    vif_df.to_csv(
        OUTPUT_DIR / "vif_results.csv",
        index=False
    )

    return vif_df


def calculate_correlations(df):

    print("\n" + "=" * 65)
    print("B7.2 - NUMERICAL CORRELATION ANALYSIS")
    print("=" * 65)

    correlation = df[NUMERIC_ATTRIBUTES].corr(
        method="spearman"
    )

    print(correlation.round(3).to_string())

    correlation.to_csv(
        OUTPUT_DIR / "numeric_correlation_matrix.csv"
    )

    # Identify strongly correlated pairs.
    pairs = []

    for i in range(len(correlation.columns)):

        for j in range(i + 1, len(correlation.columns)):

            value = correlation.iloc[i, j]

            if abs(value) >= 0.70:

                pairs.append({
                    "variable_1": correlation.columns[i],
                    "variable_2": correlation.columns[j],
                    "spearman_correlation": value
                })

    pairs_df = pd.DataFrame(pairs)

    print("\nStrong correlation pairs (|r| >= 0.70):")

    if pairs_df.empty:
        print("No strongly correlated numerical pairs found.")
    else:
        print(pairs_df.to_string(index=False))

    pairs_df.to_csv(
        OUTPUT_DIR / "strong_correlation_pairs.csv",
        index=False
    )

    return correlation, pairs_df


def categorical_stability(df):

    print("\n" + "=" * 65)
    print("B7.3 - CATEGORICAL CATEGORY STABILITY")
    print("=" * 65)

    results = []

    for variable in CATEGORICAL_ATTRIBUTES:

        counts = df[variable].value_counts(dropna=False)

        for category, count in counts.items():

            results.append({
                "variable": variable,
                "category": str(category),
                "count": count,
                "percentage": count / len(df) * 100,
                "rare_below_100": count < 100,
                "small_below_500": count < 500
            })

    stability_df = pd.DataFrame(results)

    stability_df = stability_df.sort_values(
        ["variable", "count"]
    )

    print(stability_df.to_string(index=False))

    stability_df.to_csv(
        OUTPUT_DIR / "categorical_stability.csv",
        index=False
    )

    return stability_df


def inspect_confidence_intervals():

    print("\n" + "=" * 65)
    print("B7.4 - CONFIDENCE INTERVAL DIAGNOSTICS")
    print("=" * 65)

    files = {
        "B5": OUTPUT_DIR / "adjusted_associations.csv",
        "B6": OUTPUT_DIR / "sensitivity_adjusted_associations.csv"
    }

    for model, path in files.items():

        results = pd.read_csv(path)

        results["ci_width"] = (
            results["ci_upper"] - results["ci_lower"]
        )

        results["crosses_null"] = (
            (results["ci_lower"] <= 1) &
            (results["ci_upper"] >= 1)
        )

        print(f"\n{model}:")

        print(
            "Estimates with confidence intervals crossing OR=1:",
            results["crosses_null"].sum()
        )

        print("\nWidest confidence intervals:")

        print(
            results.nlargest(10, "ci_width")[
                [
                    "term",
                    "adjusted_odds_ratio",
                    "ci_lower",
                    "ci_upper",
                    "ci_width"
                ]
            ].to_string(index=False)
        )

        results.to_csv(
            OUTPUT_DIR / f"{model.lower()}_ci_diagnostics.csv",
            index=False
        )


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 65)
    print("B7 - MODEL DIAGNOSTICS")
    print("=" * 65)

    print("\nLoading original cohort...")

    cohort = pd.read_parquet(COHORT_PATH)

    regression_df = prepare_regression_data(cohort)

    print("Dataset shape:", regression_df.shape)

    calculate_vif(regression_df)

    calculate_correlations(regression_df)

    categorical_stability(regression_df)

    inspect_confidence_intervals()

    print("\n" + "=" * 65)
    print("B7 DIAGNOSTICS COMPLETED")
    print("=" * 65)


if __name__ == "__main__":
    main()