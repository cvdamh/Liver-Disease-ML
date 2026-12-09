
import pandas as pd

# 1. CSV dosyasinin konumu
file_path = "data/indian_liver_patient.csv"

# 2. Sutun isimlerini tanimlayalim
columns = [
    "Age",
    "Gender",
    "TB",
    "DB",
    "Alkphos",
    "SGPT",
    "SGOT",
    "TP",
    "ALB",
    "AG_Ratio",
    "Selector"
]

# 3. Veri setini okuyalim
df = pd.read_csv(
    file_path,
    header=None,
    names=columns
)

# 4. Ilk 5 hastayi gosterelim
print("\nFIRST 5 PATIENTS:")
print(df.head())

# 5. Veri setinin boyutunu gosterelim
print("\nDATASET SHAPE:")
print(df.shape)

# 6. Sutun bilgilerini inceleyelim
print("\nDATASET INFORMATION:")
df.info()

# 7. Eksik degerleri kontrol edelim
print("\nMISSING VALUES:")
print(df.isnull().sum())

# 8. Hastalik siniflarini inceleyelim
print("\nTARGET DISTRIBUTION:")
print(df["Selector"].value_counts())

