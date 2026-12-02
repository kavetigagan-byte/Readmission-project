import re
import pandas as pd

from pathlib import Path

from src.config import RESULTS


OUTPUT_DIR = RESULTS / "statistical_analysis"


def parse_term(term):
    """
    Convert statsmodels terms into predictor and category labels.
    """

    match = re.match(
        r'C\((.*?), Treatment\(reference="(.*?)"\)\)\[T\.(.*?)\]',
        term
    )

    if match:
        variable = match.group(1)
        reference = match.group(2)
        category = match.group(3)

        return variable, category, reference

    # Numerical predictors
    return term, "Per unit increase", "Per unit"


def load_results():
    crude = pd.read_csv(OUTPUT_DIR / "crude_associations.csv")

    adjusted = pd.read_csv(
        OUTPUT_DIR / "adjusted_associations.csv"
    )

    sensitivity = pd.read_csv(
        OUTPUT_DIR / "sensitivity_adjusted_associations.csv"
    )

    tests = pd.read_csv(
        OUTPUT_DIR / "univariate_predictor_tests.csv"
    )

    return crude, adjusted, sensitivity, tests


def prepare_adjusted(df, prefix):

    rows = []

    for _, row in df.iterrows():

        variable, category, reference = parse_term(row["term"])

        rows.append({
            "variable": variable,
            "category": category,
            f"{prefix}_OR": row["adjusted_odds_ratio"],
            f"{prefix}_CI_lower": row["ci_lower"],
            f"{prefix}_CI_upper": row["ci_upper"],
            f"{prefix}_p_value": row["p_value"]
        })

    return pd.DataFrame(rows)


def main():

    print("=" * 65)
    print("B8 - BUILDING CONSOLIDATED ASSOCIATION TABLE")
    print("=" * 65)

    crude, adjusted, sensitivity, tests = load_results()

    b5 = prepare_adjusted(adjusted, "adjusted")
    b6 = prepare_adjusted(sensitivity, "sensitivity")

    result = crude.rename(columns={
        "odds_ratio": "crude_OR",
        "ci_lower": "crude_CI_lower",
        "ci_upper": "crude_CI_upper",
        "p_value": "crude_p_value"
    })

    result = result.merge(
        b5,
        on=["variable", "category"],
        how="left"
    )

    result = result.merge(
        b6,
        on=["variable", "category"],
        how="left"
    )

    result = result.merge(
        tests[[
            "variable",
            "overall_wald_statistic",
            "degrees_of_freedom",
            "fdr_q_value"
        ]],
        on="variable",
        how="left"
    )

    if "overall_p_value_x" in result.columns:
        result = result.rename(columns={
            "overall_p_value_x": "overall_p_value"
        })

    if "overall_p_value_y" in result.columns:
        result = result.drop(columns=["overall_p_value_y"])

    output_path = OUTPUT_DIR / "association_table.csv"

    result.to_csv(output_path, index=False)

    print("\nConsolidated table created.")
    print("Shape:", result.shape)
    print("\nColumns:")
    print(result.columns.tolist())

    print("\nFirst 15 rows:")
    print(result.head(15).to_string(index=False))

    print("\nMissing adjusted OR values:", result["adjusted_OR"].isna().sum())
    print("Missing sensitivity OR values:", result["sensitivity_OR"].isna().sum())

    print("\nSaved to:")
    print(output_path)

    print("\nB8.2 COMPLETED")


if __name__ == "__main__":
    main()
