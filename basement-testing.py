import pandas as pd

# Load your dataset
df = pd.read_csv("./data/train.csv")

# Columns to check for blanks or missing values
cols_to_check = [
    "BasementHeight",
    "BasementCondition",
    "BasementExposure",
    "BasementFacilityType1",
    "BasementFacilityType2"
]

# Replace blank strings or whitespace-only cells with NaN
df[cols_to_check] = df[cols_to_check].replace(r'^\s*$', pd.NA, regex=True)


# ---------- CASE 2 ----------
# Any basement info column blank AND (totalsf ≠ 0)
case2 = (
    df[cols_to_check].isna().any(axis=1) &
    ((df["BasementTotalSF"] != 0))
)
case2_rows = df[case2]

# ---------- OUTPUT ----------

print("\nCASE 2 → Blank parking info but non-zero capacity/area:", len(case2_rows))
print(case2_rows)

