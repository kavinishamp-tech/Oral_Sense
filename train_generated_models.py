import os
import json
import glob
import random
import hashlib
import subprocess
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, f1_score
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras import layers, Model, Input
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint

from forbidden_rules import validate_config
import tensorflow as tf
tf.keras.backend.clear_session()

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)
# ==================== GPU CONFIGURATION ====================
physical_devices = tf.config.list_physical_devices('GPU')
if len(physical_devices) > 0:
    tf.config.experimental.set_memory_growth(physical_devices[0], True)
    print("✅ GPU Enabled")
else:
    print("⚠️  No GPU found - Training on CPU (will be slow)")
# ========================================================

BASE_DIR = r"C:\Users\Sruti Sivashankar\OneDrive\Desktop\oral_cancer_ai"
DATA_DIR = os.path.join(BASE_DIR, "data", "histopath")
CFG_DIR = os.path.join(BASE_DIR, "results", "generated_architectures")
MODEL_OUT = os.path.join(BASE_DIR, "models", "generated")
MANIFEST_OUT = os.path.join(BASE_DIR, "results", "manifests")

os.makedirs(MODEL_OUT, exist_ok=True)
os.makedirs(MANIFEST_OUT, exist_ok=True)

IMG_SIZE = 128
BATCH_SIZE = 32
EPOCHS = 12
CLASS_NAMES = ["Normal", "OSCC"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASS_NAMES)}
IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")


def sha256_of_list(items):
    s = "\n".join(sorted(items)).encode("utf-8")
    return hashlib.sha256(s).hexdigest()


def get_git_commit():
    try:
        out = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=BASE_DIR).decode().strip()
        return out
    except Exception:
        return "unknown"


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
    img = tf.image.random_brightness(img, 0.12)
    img = tf.image.random_contrast(img, 0.85, 1.15)
    return img, label


def make_ds(paths, labels, training=False):
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if training:
        ds = ds.shuffle(len(paths), seed=SEED, reshuffle_each_iteration=True)
    ds = ds.map(decode_img, num_parallel_calls=tf.data.AUTOTUNE)
    if training:
        ds = ds.map(augment, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(BATCH_SIZE)
    return ds

def conv_block(x, filters, kernel_size, activation, dropout):
    x = layers.Conv2D(filters, kernel_size, padding="same", use_bias=False, kernel_initializer="he_normal")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation(activation)(x)
    if dropout > 0:
        x = layers.Dropout(dropout)(x)
    return x


def build_model_from_config(cfg):
    inp = Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    x = inp
    for b in cfg["blocks"]:
        if b["op"] == "conv_block":
            x = conv_block(
                x=x,
                filters=min(int(b["filters"]), 64),
                kernel_size=int(b["kernel_size"]),
                activation=str(b["activation"]),
                dropout=float(b.get("dropout", 0.0)),
            )
        elif b["op"] == "pool":
            if b["type"] == "max":
                x = layers.MaxPooling2D(pool_size=int(b["size"]), strides=int(b["stride"]))(x)
            else:
                x = layers.AveragePooling2D(pool_size=int(b["size"]), strides=int(b["stride"]))(x)

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.BatchNormalization()(x)           # Added - helps stabilize training
    x = layers.Dropout(0.3)(x)                   # Added - extra regularization
    
    x = layers.Dense(int(cfg["head"]["dense_units"]), 
                     activation=cfg["head"]["dense_activation"])(x)
    x = layers.Dropout(float(cfg["head"]["dropout"]))(x)
    out = layers.Dense(1, activation="sigmoid")(x)
    
    model = Model(inputs=inp, outputs=out, name=cfg["model_name"])
    return model


def evaluate_metrics(model, ds, y_true):
    probs = model.predict(ds, verbose=0).reshape(-1)
    preds = (probs >= 0.5).astype(np.int32)
    auc = roc_auc_score(y_true, probs)
    f1 = f1_score(y_true, preds)
    return float(auc), float(f1)


def main():
    cfg_files = sorted(glob.glob(os.path.join(CFG_DIR, "*.json")))
    cfg_files = cfg_files[:8]
    if not cfg_files:
        raise RuntimeError("No generated configs found.")

    paths, labels = collect_paths()
    if len(paths) == 0:
        raise RuntimeError("No histopath images found in data/histopath/{Normal,OSCC}")

    x_train, x_tmp, y_train, y_tmp = train_test_split(
        paths, labels, test_size=0.25, random_state=SEED, stratify=labels
    )
    x_val, x_test, y_val, y_test = train_test_split(
        x_tmp, y_tmp, test_size=0.5, random_state=SEED, stratify=y_tmp
    )

    train_ds = make_ds(x_train, y_train, training=True)
    val_ds = make_ds(x_val, y_val, training=False)
    test_ds = make_ds(x_test, y_test, training=False)

    class_weights = compute_class_weight("balanced", classes=np.unique(y_train), y=y_train)
    class_weight_dict = {i: float(w) for i, w in enumerate(class_weights)}

    split_info = {
        "train_count": int(len(x_train)),
        "val_count": int(len(x_val)),
        "test_count": int(len(x_test)),
        "train_sha256": sha256_of_list(x_train.tolist()),
        "val_sha256": sha256_of_list(x_val.tolist()),
        "test_sha256": sha256_of_list(x_test.tolist()),
    }

    for cfg_path in cfg_files:
        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)

        ok, reasons = validate_config(cfg)
        if not ok:
            print(f"[SKIP] {cfg_path} forbidden: {reasons}")
            continue

        model = build_model_from_config(cfg)
        model.compile(
            optimizer=tf.keras.optimizers.Adam(5e-5),
            loss="binary_crossentropy",
            metrics=["accuracy", tf.keras.metrics.AUC(name="auc")]
        )

        model_path = os.path.join(MODEL_OUT, f"{cfg['model_name']}.keras")
        callbacks = [
            ModelCheckpoint(model_path, monitor="val_auc", mode="max", 
                            save_best_only=True, verbose=1),
            EarlyStopping(monitor="val_auc", mode="max", 
                          patience=7, restore_best_weights=True, verbose=1),
            ReduceLROnPlateau(monitor="val_loss", factor=0.5, 
                              patience=3, min_lr=1e-6, verbose=1)
        ]

        history = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=EPOCHS,
            class_weight=class_weight_dict,
            callbacks=callbacks,
            verbose=1
        )

        val_auc, val_f1 = evaluate_metrics(model, val_ds, y_val)
        test_auc, test_f1 = evaluate_metrics(model, test_ds, y_test)

        manifest = {
            "model_name": cfg["model_name"],
            "config_file": cfg_path,
            "saved_model_path": model_path,
            "seed": int(cfg.get("seed", SEED)),
            "training": {
                "epochs": EPOCHS,
                "batch_size": BATCH_SIZE,
                "optimizer": "Adam(5e-5)",
                "loss": "binary_crossentropy",
                "class_weight": class_weight_dict
            },
            "dataset": split_info,
            "metrics": {
                "val_auc": val_auc,
                "val_f1": val_f1,
                "test_auc": test_auc,
                "test_f1": test_f1,
                "best_val_auc_from_fit": float(max(history.history.get("val_auc", [0.0])))
            },
            "compliance": {
                "pretrained": False,
                "transfer_learning": False,
                "forbidden_check_passed": True
            },
            "git_commit": get_git_commit()
        }

        manifest_path = os.path.join(MANIFEST_OUT, f"{cfg['model_name']}.json")
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)

        print(f"[DONE] {cfg['model_name']} | val_auc={val_auc:.4f} val_f1={val_f1:.4f}")

    print("\nTraining complete for all allowed generated models.")


if __name__ == "__main__":
    main()