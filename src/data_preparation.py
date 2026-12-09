
import pandas as pd

# 1. Read the original dataset
columns = [
    "Age", "Gender", "TB", "DB", "Alkphos",
    "SGPT", "SGOT", "TP", "ALB", "AG_Ratio",
    "Selector"
]

df = pd.read_csv(
    "data/indian_liver_patient.csv",
    header=None,
    names=columns
)

print("INITIAL DATASET:", df.shape)

# 2. Check duplicate records
duplicate_count = df.duplicated().sum()

print("\nDUPLICATE RECORDS:", duplicate_count)

# 3. Remove exact duplicate records
df = df.drop_duplicates().reset_index(drop=True)

print("DATASET AFTER DUPLICATE REMOVAL:", df.shape)

# 4. Check missing values
print("\nMISSING VALUES:")
print(df.isnull().sum())

# 5. Check original target distribution
print("\nORIGINAL TARGET DISTRIBUTION:")
print(df["Selector"].value_counts())

# 6. Convert target variable
# 1 = Liver Disease
# 0 = No Liver Disease

df["Liver_Disease"] = df["Selector"].map({
    1: 1,
    2: 0
})

# 7. Remove original target column
df = df.drop(columns=["Selector"])

# 8. Check new target distribution
print("\nNEW TARGET DISTRIBUTION:")
print(df["Liver_Disease"].value_counts())

# 9. Check final dataset
print("\nFINAL DATASET SHAPE:")
print(df.shape)

print("\nFINAL MISSING VALUES:")
print(df.isnull().sum())

# 10. Save processed dataset
df.to_csv(
    "data/processed_liver_data.csv",
    index=False
)

print("\nProcessed dataset saved successfully!")
