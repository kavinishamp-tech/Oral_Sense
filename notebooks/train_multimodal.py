import os
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout, Input, Concatenate, BatchNormalization
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
import matplotlib.pyplot as plt
import cv2
from sklearn.model_selection import train_test_split

# ── Paths ──────────────────────────────────────────────
data_dir      = r"C:\Users\Sruti Sivashankar\Downloads\SMART-OM\SMART-OM"
metadata_path = r"C:\Users\Sruti Sivashankar\OneDrive\Desktop\oral_cancer_ai\data\metadata_clean.csv"
model_save    = r"C:\Users\Sruti Sivashankar\OneDrive\Desktop\oral_cancer_ai\models\multimodal_model.h5"
results_dir   = r"C:\Users\Sruti Sivashankar\OneDrive\Desktop\oral_cancer_ai\results"

IMG_SIZE   = 224
BATCH_SIZE = 16
EPOCHS     = 50

# ── Load Metadata ──────────────────────────────────────
print("Loading metadata...")
meta_df = pd.read_csv(metadata_path)
print(f"Metadata shape: {meta_df.shape}")

# ── Load Image Paths with Labels ───────────────────────
print("\nLoading image paths...")

class_folders = {
    'Normal':     os.path.join(data_dir, '01. Normal', '01. Unannotated'),
    'Variations': os.path.join(data_dir, '02. Variation from normal', '01. Unannotated'),
    'OPMD':       os.path.join(data_dir, '03. OPMD', '01. Unannotated'),
    'OC':         os.path.join(data_dir, '04. Oral Cancer', '01. Unannotated')
}

label_map = {'Normal': 0, 'Variations': 1, 'OPMD': 2, 'OC': 3}

all_images    = []
all_labels    = []
all_smita_ids = []

for cls, folder in class_folders.items():
    for root, dirs, files in os.walk(folder):
        for file in files:
            if file.lower().endswith(('.jpg', '.jpeg', '.png')):
                img_path = os.path.join(root, file)
                smita_id = file.split('_')[0] if '_' in file else None
                all_images.append(img_path)
                all_labels.append(label_map[cls])
                all_smita_ids.append(smita_id)

print(f"Total images found: {len(all_images)}")

# ── Match images with metadata ─────────────────────────
print("\nMatching images with metadata...")
meta_features = []
matched   = 0
unmatched = 0

for smita_id in all_smita_ids:
    row = meta_df[meta_df['SMITA_ID'] == smita_id]
    if len(row) > 0:
        features = row[['Age', 'Sex', 'Smoking',
                         'Chewing', 'Arecanut', 'Alcohol']].values[0]
        meta_features.append(features.astype(np.float32))
        matched += 1
    else:
        meta_features.append(np.array(
            [0.4, 0.5, 0.0, 0.0, 0.0, 0.0], dtype=np.float32
        ))
        unmatched += 1

print(f"Matched: {matched}, Unmatched: {unmatched}")

meta_features = np.array(meta_features)
all_labels    = np.array(all_labels)

# ── Train/Val Split ────────────────────────────────────
indices = np.arange(len(all_images))
train_idx, val_idx = train_test_split(
    indices, test_size=0.2, random_state=42, stratify=all_labels
)
print(f"\nTrain: {len(train_idx)}, Val: {len(val_idx)}")

# ── Load images into numpy arrays ─────────────────────
def load_image(img_path):
    img = cv2.imread(img_path)
    if img is None:
        return np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype=np.float32)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    return img.astype(np.float32) / 255.0

def build_arrays(indices, augment=False):
    imgs  = []
    metas = []
    labs  = []
    for i in indices:
        img = load_image(all_images[i])
        if augment:
            if np.random.rand() > 0.5:
                img = np.fliplr(img)
            if np.random.rand() > 0.5:
                img = np.flipud(img)
        imgs.append(img)
        metas.append(meta_features[i])
        labs.append(all_labels[i])
    return (
        np.array(imgs,  dtype=np.float32),
        np.array(metas, dtype=np.float32),
        tf.keras.utils.to_categorical(np.array(labs), num_classes=4)
    )

print("\nPre-loading training images (this takes 1-2 min)...")
X_img_train, X_meta_train, y_train = build_arrays(train_idx, augment=True)
print("Pre-loading validation images...")
X_img_val, X_meta_val, y_val       = build_arrays(val_idx,   augment=False)

print(f"Train images shape : {X_img_train.shape}")
print(f"Train meta shape   : {X_meta_train.shape}")
print(f"Train labels shape : {y_train.shape}")

# ── Build Multimodal Model ─────────────────────────────
print("\nBuilding Multimodal Model...")

image_input = Input(shape=(IMG_SIZE, IMG_SIZE, 3), name='image_input')
base_model  = MobileNetV2(
    weights='imagenet',
    include_top=False,
    input_shape=(IMG_SIZE, IMG_SIZE, 3)
)
for layer in base_model.layers[:-30]:
    layer.trainable = False
for layer in base_model.layers[-30:]:
    layer.trainable = True

x_img = base_model(image_input)
x_img = GlobalAveragePooling2D()(x_img)
x_img = Dense(256, activation='relu')(x_img)
x_img = Dropout(0.4)(x_img)

meta_input = Input(shape=(6,), name='meta_input')
x_meta = Dense(32, activation='relu')(meta_input)
x_meta = BatchNormalization()(x_meta)
x_meta = Dense(16, activation='relu')(x_meta)

combined = Concatenate()([x_img, x_meta])
x        = Dense(128, activation='relu')(combined)
x        = Dropout(0.3)(x)
output   = Dense(4, activation='softmax')(x)

multimodal_model = Model(inputs=[image_input, meta_input], outputs=output)

multimodal_model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

print(f"Model built successfully!")
print(f"Total parameters: {multimodal_model.count_params():,}")

# ── Callbacks ──────────────────────────────────────────
callbacks = [
    ModelCheckpoint(model_save, monitor='val_accuracy', save_best_only=True, verbose=1),
    EarlyStopping(monitor='val_accuracy', patience=10, restore_best_weights=True, verbose=1),
    ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=4, min_lr=1e-7, verbose=1)
]

# ── Train ──────────────────────────────────────────────
print("\n🚀 Multimodal Training started...\n")
history = multimodal_model.fit(
    x={'image_input': X_img_train, 'meta_input': X_meta_train},
    y=y_train,
    validation_data=(
        {'image_input': X_img_val, 'meta_input': X_meta_val},
        y_val
    ),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=callbacks,
    shuffle=True
)

# ── Plot ───────────────────────────────────────────────
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
ax1.plot(history.history['accuracy'],     label='Train')
ax1.plot(history.history['val_accuracy'], label='Val')
ax1.set_title('Multimodal Model Accuracy')
ax1.set_xlabel('Epoch')
ax1.set_ylabel('Accuracy')
ax1.legend()

ax2.plot(history.history['loss'],     label='Train')
ax2.plot(history.history['val_loss'], label='Val')
ax2.set_title('Multimodal Model Loss')
ax2.set_xlabel('Epoch')
ax2.set_ylabel('Loss')
ax2.legend()

plt.tight_layout()
plt.savefig(os.path.join(results_dir, 'multimodal_training.png'))
plt.show()

print("\n✅ Multimodal Training complete!")
print(f"✅ Model saved to: {model_save}")