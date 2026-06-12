import os
import random
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras import layers, Model, Input
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

BASE_DIR = r"C:\Users\Sruti Sivashankar\OneDrive\Desktop\oral_cancer_ai"
DATA_DIR = os.path.join(BASE_DIR, "data", "histopath")
MODEL_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODEL_DIR, exist_ok=True)

IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 40
CLASS_NAMES = ["Normal", "OSCC"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASS_NAMES)}
IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")

def collect_paths():
    paths, labels = [], []
    for cls in CLASS_NAMES:
        cls_dir = os.path.join(DATA_DIR, cls)
        if not os.path.exists(cls_dir):
            continue
        for root, _, files in os.walk(cls_dir):
            if "json" in root.lower():
                continue
            for f in files:
                if f.lower().endswith(IMG_EXTS):
                    paths.append(os.path.join(root, f))
                    labels.append(CLASS_TO_IDX[cls])
    return np.array(paths), np.array(labels, dtype=np.int32)

def decode_img(path, label):
    img = tf.io.read_file(path)
    img = tf.image.decode_image(img, channels=3, expand_animations=False)
    img = tf.image.resize(img, [IMG_SIZE, IMG_SIZE])
    img = tf.cast(img, tf.float32) / 255.0
    return img, tf.cast(label, tf.float32)

def augment(img, label):
    img = tf.image.random_flip_left_right(img)
    img = tf.image.random_flip_up_down(img)
    img = tf.image.random_brightness(img, 0.1)
    img = tf.image.random_contrast(img, 0.85, 1.15)
    return img, label

def make_ds(paths, labels, training=False):
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if training:
        ds = ds.shuffle(len(paths), seed=SEED, reshuffle_each_iteration=True)
    ds = ds.map(decode_img, num_parallel_calls=tf.data.AUTOTUNE)
    if training:
        ds = ds.map(augment, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
    return ds

def conv_block(x, f, k=3, s=1):
    x = layers.Conv2D(f, k, strides=s, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    return x

def build_model1_plain_cnn():
    inp = Input((IMG_SIZE, IMG_SIZE, 3))
    x = conv_block(inp, 32); x = layers.MaxPooling2D()(x)
    x = conv_block(x, 64);   x = layers.MaxPooling2D()(x)
    x = conv_block(x, 128);  x = layers.MaxPooling2D()(x)
    x = conv_block(x, 256);  x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.4)(x)
    out = layers.Dense(1, activation="sigmoid")(x)
    return Model(inp, out, name="histo_model1_plain_cnn")

def residual_unit(x, f):
    s = x
    x = conv_block(x, f)
    x = layers.Conv2D(f, 3, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    if s.shape[-1] != f:
        s = layers.Conv2D(f, 1, padding="same", use_bias=False)(s)
        s = layers.BatchNormalization()(s)
    x = layers.Add()([x, s])
    x = layers.ReLU()(x)
    return x

def build_model2_residual_cnn():
    inp = Input((IMG_SIZE, IMG_SIZE, 3))
    x = conv_block(inp, 32); x = layers.MaxPooling2D()(x)
    x = residual_unit(x, 64); x = layers.MaxPooling2D()(x)
    x = residual_unit(x, 128); x = layers.MaxPooling2D()(x)
    x = residual_unit(x, 256)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.4)(x)
    out = layers.Dense(1, activation="sigmoid")(x)
    return Model(inp, out, name="histo_model2_residual_cnn")

def inception_block(x, f):
    a = layers.Conv2D(f, 1, padding="same", activation="relu")(x)
    b = layers.Conv2D(f, 3, padding="same", activation="relu")(x)
    c = layers.Conv2D(f, 5, padding="same", activation="relu")(x)
    d = layers.MaxPooling2D(3, strides=1, padding="same")(x)
    d = layers.Conv2D(f, 1, padding="same", activation="relu")(d)
    return layers.Concatenate()([a, b, c, d])

def build_model3_inception_cnn():
    inp = Input((IMG_SIZE, IMG_SIZE, 3))
    x = conv_block(inp, 32); x = layers.MaxPooling2D()(x)
    x = inception_block(x, 16); x = layers.MaxPooling2D()(x)
    x = inception_block(x, 32); x = layers.MaxPooling2D()(x)
    x = inception_block(x, 32)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.5)(x)
    out = layers.Dense(1, activation="sigmoid")(x)
    return Model(inp, out, name="histo_model3_inception_cnn")

class MCDropout(layers.Dropout):
    def call(self, inputs, training=None):
        return super().call(inputs, training=True)

def build_model4_mc_dropout_cnn():
    inp = Input((IMG_SIZE, IMG_SIZE, 3))
    x = conv_block(inp, 32); x = layers.MaxPooling2D()(x); x = MCDropout(0.2)(x)
    x = conv_block(x, 64);   x = layers.MaxPooling2D()(x); x = MCDropout(0.2)(x)
    x = conv_block(x, 128);  x = layers.MaxPooling2D()(x); x = MCDropout(0.3)(x)
    x = conv_block(x, 256);  x = layers.GlobalAveragePooling2D()(x); x = MCDropout(0.4)(x)
    out = layers.Dense(1, activation="sigmoid")(x)
    return Model(inp, out, name="histo_model4_mc_dropout_cnn")

def compile_model(m):
    m.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss="binary_crossentropy",
        metrics=["accuracy", tf.keras.metrics.AUC(name="auc")]
    )

def train_one(model, train_ds, val_ds, class_weight_dict, save_name):
    compile_model(model)
    save_path = os.path.join(MODEL_DIR, save_name)
    callbacks = [
        ModelCheckpoint(save_path, monitor="val_accuracy", save_best_only=True, verbose=1),
        EarlyStopping(monitor="val_accuracy", patience=8, restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6, verbose=1),
    ]
    model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS, callbacks=callbacks, class_weight=class_weight_dict, verbose=1)

def main():
    paths, labels = collect_paths()
    if len(paths) == 0:
        raise RuntimeError("No histopath images found in data/histopath/{Normal,OSCC}")

    print(f"Total images: {len(paths)}")
    print(f"Normal: {(labels==0).sum()} | OSCC: {(labels==1).sum()}")

    x_train, x_tmp, y_train, y_tmp = train_test_split(paths, labels, test_size=0.25, random_state=SEED, stratify=labels)
    x_val, x_test, y_val, y_test = train_test_split(x_tmp, y_tmp, test_size=0.5, random_state=SEED, stratify=y_tmp)

    train_ds = make_ds(x_train, y_train, training=True)
    val_ds = make_ds(x_val, y_val, training=False)
    test_ds = make_ds(x_test, y_test, training=False)

    cw = compute_class_weight(class_weight="balanced", classes=np.unique(y_train), y=y_train)
    class_weight_dict = {i: float(w) for i, w in enumerate(cw)}
    print("Class weights:", class_weight_dict)

    models = [
        (build_model1_plain_cnn(), "histo_model1_plain_cnn.keras"),
        (build_model2_residual_cnn(), "histo_model2_residual_cnn.keras"),
        (build_model3_inception_cnn(), "histo_model3_inception_cnn.keras"),
        (build_model4_mc_dropout_cnn(), "histo_model4_mc_dropout_cnn.keras"),
    ]

    results = {}
    for m, fname in models:
        print(f"\n{'='*60}\nTraining {m.name}\n{'='*60}")
        train_one(m, train_ds, val_ds, class_weight_dict, fname)
        loss, acc, auc = m.evaluate(test_ds, verbose=0)
        results[m.name] = (acc, auc)
        print(f"{m.name}: Test Acc={acc*100:.2f}% | Test AUC={auc:.4f}")

    print("\nFINAL RESULTS SUMMARY")
    for k, (acc, auc) in results.items():
        print(f"{k:30s} Acc={acc*100:.2f}%  AUC={auc:.4f}")

if __name__ == "__main__":
    main()