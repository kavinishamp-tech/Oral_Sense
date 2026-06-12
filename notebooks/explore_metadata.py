import pandas as pd

metadata_path = r"C:\Users\Sruti Sivashankar\OneDrive\Desktop\oral_cancer_ai\data\SMART-OM\Patient_s Metadata.xlsx"

# Load metadata
df = pd.read_excel(metadata_path)

print("=== Metadata Overview ===\n")
print(f"Total rows: {len(df)}")
print(f"Total columns: {len(df.columns)}")
print(f"\nColumn names:")
for col in df.columns:
    print(f"  - {col}")

print(f"\nFirst 5 rows:")
print(df.head())

print(f"\nMissing values:")
print(df.isnull().sum())