
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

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

os.makedirs("results/01_eda", exist_ok=True)

sns.set_theme(style="whitegrid")

plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="Selector")
plt.title("Liver Disease Class Distribution")
plt.xlabel("Class (1 = Disease, 2 = No Disease)")
plt.ylabel("Number of Patients")
plt.savefig("results/01_eda/class_distribution.png", dpi=300)
plt.show()
plt.close()

plt.figure(figsize=(8, 5))
sns.histplot(data=df, x="Age", bins=20, kde=True)
plt.title("Age Distribution of Patients")
plt.xlabel("Age")
plt.ylabel("Frequency")
plt.savefig("results/01_eda/age_distribution.png", dpi=300)
plt.show()
plt.close()

plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="Gender", hue="Selector")
plt.title("Liver Disease Distribution by Gender")
plt.xlabel("Gender")
plt.ylabel("Number of Patients")
plt.savefig("results/01_eda/gender_distribution.png", dpi=300)
plt.show()
plt.close()

numeric_df = df.select_dtypes(include="number")

plt.figure(figsize=(11, 8))
sns.heatmap(
    numeric_df.corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)
plt.title("Correlation Heatmap")
plt.savefig("results/01_eda/correlation_heatmap.png", dpi=300)
plt.show()
plt.close()

print("EDA analysis completed successfully!")
print("EDA results saved in results/01_eda/")
