import pandas as pd

raw = pd.read_csv(
    "data/raw/diabetic_data.csv",
    dtype=str,
    keep_default_na=False
)

cohort = pd.read_parquet(
    "data/processed/cohort/cohort_v2.parquet"
)

cohort["encounter_id"] = cohort["encounter_id"].astype(str)
raw["encounter_id"] = raw["encounter_id"].astype(str)

matched = cohort[["encounter_id"]].merge(
    raw[["encounter_id", "readmitted"]],
    on="encounter_id",
    how="left",
    validate="one_to_one"
)

print("COHORT ROWS:", len(cohort))
print("MATCHED ROWS:", matched["readmitted"].notna().sum())
print("UNMATCHED ROWS:", matched["readmitted"].isna().sum())

print("\nORIGINAL LABELS IN OUR COHORT:")
print(matched["readmitted"].value_counts(dropna=False))