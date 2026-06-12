import os
import pandas as pd
from sklearn.model_selection import train_test_split

base_path = r"C:\Users\Sruti Sivashankar\Downloads\SMART-OM\SMART-OM"

folders = {
    "Normal": "01. Normal\\01. Unannotated",
    "Variations": "02. Variation from normal\\01. Unannotated",
    "OPMD": "03. OPMD\\01. Unannotated",
    "OC": "04. Oral Cancer\\01. Unannotated"
}

def get_all_images(folder_path):
    images = []
    for root, dirs, files in os.walk(folder_path):
        for file in files:
            if file.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                images.append(os.path.join(root, file))
    return images

# Collect all image paths and labels
all_data = []
for cls, subfolder in folders.items():
    full_path = os.path.join(base_path, subfolder)
    images = get_all_images(full_path)
    for img_path in images:
        all_data.append({"image_path": img_path, "label": cls})

# Create dataframe
df = pd.DataFrame(all_data)
print(f"Total images: {len(df)}")
print(f"\nClass distribution:")
print(df['label'].value_counts())

# Split into train, validation, test
train_df, temp_df = train_test_split(df, test_size=0.3, 
                    random_state=42, stratify=df['label'])
val_df, test_df = train_test_split(temp_df, test_size=0.5, 
                    random_state=42, stratify=temp_df['label'])

print(f"\nTrain size: {len(train_df)}")
print(f"Validation size: {len(val_df)}")
print(f"Test size: {len(test_df)}")

# Save splits to CSV
save_path = r"C:\Users\Sruti Sivashankar\OneDrive\Desktop\oral_cancer_ai\data"
train_df.to_csv(os.path.join(save_path, "train.csv"), index=False)
val_df.to_csv(os.path.join(save_path, "val.csv"), index=False)
test_df.to_csv(os.path.join(save_path, "test.csv"), index=False)

print("\n✅ Dataset split saved!")
print(f"  train.csv — {len(train_df)} images")
print(f"  val.csv   — {len(val_df)} images")
print(f"  test.csv  — {len(test_df)} images")