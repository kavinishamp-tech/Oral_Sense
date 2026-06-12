import os
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns
import cv2
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

# ── Paths ──────────────────────────────────────────────
data_dir      = r"C:\Users\Sruti Sivashankar\Downloads\SMART-OM\SMART-OM"
metadata_path = r"C:\Users\Sruti Sivashankar\OneDrive\Desktop\oral_cancer_ai\data\metadata_clean.csv"
model_path    = r"C:\Users\Sruti Sivashankar\OneDrive\Desktop\oral_cancer_ai\models\multimodal_model.h5"
results_dir   = r"C:\Users\Sruti Sivashankar\OneDrive\Desktop\oral_cancer_ai\results"

IMG_SIZE    = 224
class_names = ['Normal', 'Variations', 'OPMD', 'OC']

# ── Load Metadata ──────────────────────────────────────
print("Loading metadata...")
meta_df = pd.read_csv(metadata_path)

# ── Load Image Paths ───────────────────────────────────
print("Loading image paths...")
class_folders = {
    'Normal':     os.path.join(data_dir, '01. Normal', '01. Unannotated'),
    'Variations': os.path.join(data_dir, '02. Variation from normal', '01. Unannotated'),
    'OPMD':       os.path.join(data_dir, '03. OPMD', '01. Unannotated'),
    'OC':         os.path.join(data_dir, '04. Oral Cancer', '01. Unannotated')
}
label_map     = {'Normal': 0, 'Variations': 1, 'OPMD': 2, 'OC': 3}

all_images    = []
all_labels    = []
all_smita_ids = []

for cls, folder in class_folders.items():
    for root, dirs, files in os.walk(folder):
        for file in files:
            if file.lower().endswith(('.jpg', '.jpeg', '.png')):
                smita_id = file.split('_')[0] if '_' in file else None
                all_images.append(os.path.join(root, file))
                all_labels.append(label_map[cls])
                all_smita_ids.append(smita_id)

# ── Match Metadata ─────────────────────────────────────
meta_features = []
for smita_id in all_smita_ids:
    row = meta_df[meta_df['SMITA_ID'] == smita_id]
    if len(row) > 0:
        features = row[['Age', 'Sex', 'Smoking',
                         'Chewing', 'Arecanut', 'Alcohol']].values[0]
        meta_features.append(features.astype(np.float32))
    else:
        meta_features.append(np.array(
            [0.4, 0.5, 0.0, 0.0, 0.0, 0.0], dtype=np.float32
        ))

meta_features = np.array(meta_features)
all_labels    = np.array(all_labels)

# ── Get same val split ─────────────────────────────────
indices = np.arange(len(all_images))
_, val_idx = train_test_split(
    indices, test_size=0.2, random_state=42, stratify=all_labels
)

# ── Load val images ────────────────────────────────────
print("Loading validation images...")
X_img_val  = []
X_meta_val = []
y_val      = []

for i in val_idx:
    img = cv2.imread(all_images[i])
    if img is None:
        img = np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype=np.float32)
    else:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
        img = img.astype(np.float32) / 255.0
    X_img_val.append(img)
    X_meta_val.append(meta_features[i])
    y_val.append(all_labels[i])

X_img_val  = np.array(X_img_val,  dtype=np.float32)
X_meta_val = np.array(X_meta_val, dtype=np.float32)
y_val      = np.array(y_val)

# ── Load Model & Predict ───────────────────────────────
print("Loading model...")
model = tf.keras.models.load_model(model_path)

print("Running predictions...")
predictions     = model.predict(
    {'image_input': X_img_val, 'meta_input': X_meta_val}, verbose=1
)
predicted_classes = np.argmax(predictions, axis=1)

# ── Classification Report ──────────────────────────────
print("\n=== Classification Report ===")
print(classification_report(y_val, predicted_classes, target_names=class_names))

# ── Confusion Matrix ───────────────────────────────────
cm = confusion_matrix(y_val, predicted_classes)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=class_names, yticklabels=class_names)
plt.title('Multimodal Model — Confusion Matrix')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.tight_layout()
plt.savefig(os.path.join(results_dir, 'multimodal_confusion_matrix.png'))
plt.show()

print("\n✅ Multimodal evaluation complete!")
print("✅ Confusion matrix saved!")