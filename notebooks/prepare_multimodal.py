import pandas as pd
import numpy as np
import os

metadata_path = r"C:\Users\Sruti Sivashankar\OneDrive\Desktop\oral_cancer_ai\data\SMART-OM\Patient_s Metadata.xlsx"
save_path = r"C:\Users\Sruti Sivashankar\OneDrive\Desktop\oral_cancer_ai\data"

# Load metadata
df = pd.read_excel(metadata_path)
df = df.dropna(subset=['S.No']).reset_index(drop=True)

# Keep useful columns
df_clean = pd.DataFrame()
df_clean['SMITA_ID'] = df['SMITA_ID']
df_clean['Age'] = df['Age']
df_clean['Sex'] = df['Sex']
df_clean['Smoking'] = df['Smoking']
df_clean['Chewing'] = df['Chewing']
df_clean['Arecanut'] = df['Arecanut']
df_clean['Alcohol'] = df['Alcohol']

# ── Clean Sex ──────────────────────────────────────────
df_clean['Sex'] = df_clean['Sex'].str.strip().str.lower()
df_clean['Sex'] = df_clean['Sex'].map({'male': 1, 'female': 0})

# ── Clean Age ──────────────────────────────────────────
df_clean['Age'] = pd.to_numeric(df_clean['Age'], errors='coerce')
df_clean['Age'] = df_clean['Age'].fillna(df_clean['Age'].median())

# ── Clean Smoking ──────────────────────────────────────
def clean_habit(val):
    if pd.isna(val):
        return 0
    val = str(val).strip().lower()
    if val in ['-', '_', ' - ', '']:
        return 0
    try:
        v = float(val)
        return 1 if v > 0 else 0
    except:
        return 1 if val not in ['-', '_', ' - ', ''] else 0

df_clean['Smoking'] = df_clean['Smoking'].apply(clean_habit)
df_clean['Chewing'] = df_clean['Chewing'].apply(clean_habit)
df_clean['Arecanut'] = df_clean['Arecanut'].apply(clean_habit)
df_clean['Alcohol'] = df_clean['Alcohol'].apply(clean_habit)

# ── Normalize Age ──────────────────────────────────────
df_clean['Age'] = (df_clean['Age'] - df_clean['Age'].min()) / \
                  (df_clean['Age'].max() - df_clean['Age'].min())

print("=== Cleaned Metadata ===\n")
print(df_clean.head(10))
print(f"\nShape: {df_clean.shape}")
print(f"\nValue counts:")
print(f"Sex:     {df_clean['Sex'].value_counts().to_dict()}")
print(f"Smoking: {df_clean['Smoking'].value_counts().to_dict()}")
print(f"Chewing: {df_clean['Chewing'].value_counts().to_dict()}")
print(f"Arecanut:{df_clean['Arecanut'].value_counts().to_dict()}")
print(f"Alcohol: {df_clean['Alcohol'].value_counts().to_dict()}")

# Save
df_clean.to_csv(os.path.join(save_path, 'metadata_clean.csv'), index=False)
print(f"\n✅ Clean metadata saved to metadata_clean.csv!")