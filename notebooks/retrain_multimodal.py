import os
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.applications import EfficientNetB4
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout, Input, Concatenate, BatchNormalization
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
import cv2

# ── Paths ──────────────────────────────────────────────
aug_dir       = r"C:\Users\Sruti Sivashankar\OneDrive\Desktop\oral_cancer_ai\data\augmented"
metadata_path = r"C:\Users\Sruti Sivashankar\OneDrive\Desktop\oral_cancer_ai\data\metadata_clean.csv"
model_save    = r"C:\Users\Sruti Sivashankar\OneDrive\Desktop\oral_cancer_ai\models\multimodal_model.h5"

IMG_SIZE   = 380
BATCH_SIZE = 16
EPOCHS     = 50

# ── Load images from augmented folder ─────────────────
print("Loading augmented images...")
label_map = {'Normal': 0, 'OC': 1, 'OPMD': 2, 'Variations': 3}
all_images = []
all_labels = []

for cls, idx in label_map.items():
    folder = os.path.join(aug_dir, cls)
    if not os.path.exists(folder):
        print(f"WARNING: {folder} not found!")
        continue
    for file in os.listdir(folder):
        if file.lower().endswith(('.jpg', '.jpeg', '.png')):
            all_images.append(os.path.join(folder, file))
            all_labels.append(idx)

print(f"Total images: {len(all_images)}")
for cls, idx in label_map.items():
    count = all_labels.count(idx)
    print(f"  {cls}: {count}")

# ── Load metadata ──────────────────────────────────────
print("\nLoading metadata...")
meta_df = pd.read_csv(metadata_path)

# ── Build meta features (use median for all — augmented images have no SMITA ID) ──
median_meta = np.array([0.4, 0.5, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
meta_features = np.tile(median_meta, (len(all_images), 1))

all_labels = np.array(all_labels)

# ── Train/Val Split ────────────────────────────────────
indices = np.arange(len(all_images))
train_idx, val_idx = train_test_split(
    indices, test_size=0.2, random_state=42, stratify=all_labels
)
print(f"\nTrain: {len(train_idx)}, Val: {len(val_idx)}")

# ── Class weights ──────────────────────────────────────
class_weights = compute_class_weight(
    class_weight='balanced',
    classes=np.unique(all_labels[train_idx]),
    y=all_labels[train_idx]
)
class_weight_dict = dict(enumerate(class_weights))
print(f"Class weights: {class_weight_dict}")

# ── Load images into arrays ────────────────────────────
def load_image(img_path, augment=False):
    img = cv2.imread(img_path)
    if img is None:
        return np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype=np.float32)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = img.astype(np.float32) / 255.0
    if augment:
        if np.random.rand() > 0.5:
            img = np.fliplr(img)
        if np.random.rand() > 0.5:
            img = np.flipud(img)
        brightness = np.random.uniform(0.8, 1.2)
        img = np.clip(img * brightness, 0, 1)
    return img

def build_arrays(indices, augment=False):
    imgs  = []
    metas = []
    labs  = []
    for i in indices:
        imgs.append(load_image(all_images[i], augment))
        metas.append(meta_features[i])
        labs.append(all_labels[i])
    return (
        np.array(imgs,  dtype=np.float32),
        np.array(metas, dtype=np.float32),
        tf.keras.utils.to_categorical(np.array(labs), num_classes=4)
    )

print("\nLoading training images...")
X_img_train, X_meta_train, y_train = build_arrays(train_idx, augment=True)
print("Loading validation images...")
X_img_val, X_meta_val, y_val       = build_arrays(val_idx, augment=False)

print(f"Train shape: {X_img_train.shape}")

# ── Focal loss ─────────────────────────────────────────
def focal_loss(gamma=2.0, alpha=0.25):
    def loss(y_true, y_pred):
        y_pred = tf.clip_by_value(y_pred, 1e-8, 1.0)
        cross_entropy = -y_true * tf.math.log(y_pred)
        weight = alpha * y_true * tf.pow(1 - y_pred, gamma)
        return tf.reduce_mean(tf.reduce_sum(weight * cross_entropy, axis=1))
    return loss

# ── Build Multimodal Model ─────────────────────────────
print("\nBuilding Multimodal Model...")

image_input = Input(shape=(IMG_SIZE, IMG_SIZE, 3), name='image_input')
base_model = EfficientNetB4(
    weights='imagenet',
    include_top=False,
    input_shape=(IMG_SIZE, IMG_SIZE, 3)
)
for layer in base_model.layers[:200]:
    layer.trainable = False
for layer in base_model.layers[200:]:
    layer.trainable = True

x_img = base_model(image_input)
x_img = GlobalAveragePooling2D()(x_img)
x_img = Dense(256, activation='relu')(x_img)
x_img = Dropout(0.5)(x_img)

meta_input = Input(shape=(6,), name='meta_input')
x_meta = Dense(32, activation='relu')(meta_input)
x_meta = BatchNormalization()(x_meta)
x_meta = Dense(16, activation='relu')(x_meta)

combined = Concatenate()([x_img, x_meta])
x        = Dense(128, activation='relu')(combined)
x        = Dropout(0.4)(x)
output   = Dense(4, activation='softmax')(x)

multimodal_model = Model(inputs=[image_input, meta_input], outputs=output)

multimodal_model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
    loss=focal_loss(gamma=2.0, alpha=0.25),
    metrics=['accuracy']
)

print(f"Total parameters: {multimodal_model.count_params():,}")

# ── Callbacks ──────────────────────────────────────────
callbacks = [
    ModelCheckpoint(model_save, monitor='val_accuracy', save_best_only=True, verbose=1),
    EarlyStopping(monitor='val_accuracy', patience=10, restore_best_weights=True, verbose=1),
    ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=4, min_lr=1e-7, verbose=1)
]

# ── Train ──────────────────────────────────────────────
print("\n🚀 Multimodal Retraining started...\n")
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
    class_weight=class_weight_dict,
    shuffle=True
)

print("\n✅ Multimodal model retrained and saved!")
print(f"✅ Saved to: {model_save}")