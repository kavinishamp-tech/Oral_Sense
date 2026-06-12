import hashlib
import json
import os
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    auc,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "histopath"
MODEL_PATH = ROOT / "models" / "generated" / "generated_histocnn_004.keras"
RESULTS_DIR = ROOT / "results"
METRICS_PATH = RESULTS_DIR / "generated_histocnn_004_extended_metrics.json"
ROC_PATH = RESULTS_DIR / "generated_histocnn_004_roc_curve.png"
CM_PATH = RESULTS_DIR / "generated_histocnn_004_confusion_matrix.png"

SEED = 42
IMG_SIZE = 128
BATCH_SIZE = 32
CLASS_NAMES = ["Normal", "OSCC"]
CLASS_TO_IDX = {name: idx for idx, name in enumerate(CLASS_NAMES)}
IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")


def sha256_of_list(items):
    text = "\n".join(sorted(str(item) for item in items)).encode("utf-8")
    return hashlib.sha256(text).hexdigest()


def collect_paths():
    paths = []
    labels = []
    for class_name in CLASS_NAMES:
        class_dir = DATA_DIR / class_name
        for root, _, files in os.walk(class_dir):
            if "json" in root.lower():
                continue
            for file_name in files:
                if file_name.lower().endswith(IMG_EXTS):
                    paths.append(str(Path(root) / file_name))
                    labels.append(CLASS_TO_IDX[class_name])
    return np.array(paths), np.array(labels, dtype=np.int32)


def decode_img(path, label):
    img = tf.io.read_file(path)
    img = tf.image.decode_image(img, channels=3, expand_animations=False)
    img = tf.image.resize(img, [IMG_SIZE, IMG_SIZE])
    img = tf.cast(img, tf.float32) / 255.0
    return img, tf.cast(label, tf.float32)


def make_ds(paths, labels):
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    ds = ds.map(decode_img, num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)


def evaluate_split(model, name, paths, labels):
    ds = make_ds(paths, labels)
    probs = model.predict(ds, verbose=0).reshape(-1)
    preds = (probs >= 0.5).astype(np.int32)
    precision, recall, f1, support = precision_recall_fscore_support(
        labels, preds, labels=[0, 1], zero_division=0
    )
    fpr, tpr, thresholds = roc_curve(labels, probs)
    return {
        "name": name,
        "count": int(len(labels)),
        "sha256": sha256_of_list(paths.tolist()),
        "accuracy": float(accuracy_score(labels, preds)),
        "precision": float(precision_score(labels, preds, zero_division=0)),
        "recall": float(recall_score(labels, preds, zero_division=0)),
        "f1": float(f1_score(labels, preds, zero_division=0)),
        "auc": float(roc_auc_score(labels, probs)),
        "macro_precision": float(np.mean(precision)),
        "macro_recall": float(np.mean(recall)),
        "macro_f1": float(np.mean(f1)),
        "class_metrics": {
            CLASS_NAMES[i]: {
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "support": int(support[i]),
            }
            for i in range(len(CLASS_NAMES))
        },
        "confusion_matrix": confusion_matrix(labels, preds, labels=[0, 1]).tolist(),
        "roc": {
            "fpr": [float(v) for v in fpr],
            "tpr": [float(v) for v in tpr],
            "thresholds": [float(v) for v in thresholds],
            "auc": float(auc(fpr, tpr)),
        },
        "y_true": labels.tolist(),
        "y_prob": [float(v) for v in probs],
        "y_pred": preds.tolist(),
    }


def plot_roc(val_metrics, test_metrics):
    plt.figure(figsize=(7, 6))
    for split in (val_metrics, test_metrics):
        plt.plot(
            split["roc"]["fpr"],
            split["roc"]["tpr"],
            linewidth=2,
            label=f"{split['name']} AUC = {split['auc']:.4f}",
        )
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve - generated_histocnn_004")
    plt.legend(loc="lower right")
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(ROC_PATH, dpi=200)
    plt.close()


def plot_confusion_matrix(test_metrics):
    cm = np.array(test_metrics["confusion_matrix"])
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=CLASS_NAMES)
    fig, ax = plt.subplots(figsize=(6, 5))
    disp.plot(cmap="Blues", values_format="d", ax=ax, colorbar=False)
    ax.set_title("Test Confusion Matrix - generated_histocnn_004")
    plt.tight_layout()
    plt.savefig(CM_PATH, dpi=200)
    plt.close(fig)


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    tf.random.set_seed(SEED)

    paths, labels = collect_paths()
    if len(paths) == 0:
        raise RuntimeError(f"No histopath images found under {DATA_DIR}")
    if not MODEL_PATH.exists():
        raise RuntimeError(f"Model not found: {MODEL_PATH}")

    x_train, x_tmp, y_train, y_tmp = train_test_split(
        paths, labels, test_size=0.25, random_state=SEED, stratify=labels
    )
    x_val, x_test, y_val, y_test = train_test_split(
        x_tmp, y_tmp, test_size=0.5, random_state=SEED, stratify=y_tmp
    )

    model = tf.keras.models.load_model(MODEL_PATH, compile=False)
    val_metrics = evaluate_split(model, "Validation", x_val, y_val)
    test_metrics = evaluate_split(model, "Test", x_test, y_test)

    plot_roc(val_metrics, test_metrics)
    plot_confusion_matrix(test_metrics)

    report = {
        "model_name": "generated_histocnn_004",
        "model_path": str(MODEL_PATH),
        "threshold": 0.5,
        "dataset": {
            "train_count": int(len(x_train)),
            "val_count": int(len(x_val)),
            "test_count": int(len(x_test)),
            "train_sha256": sha256_of_list(x_train.tolist()),
            "val_sha256": sha256_of_list(x_val.tolist()),
            "test_sha256": sha256_of_list(x_test.tolist()),
        },
        "metrics": {
            "validation": {k: v for k, v in val_metrics.items() if k not in {"roc", "y_true", "y_prob", "y_pred"}},
            "test": {k: v for k, v in test_metrics.items() if k not in {"roc", "y_true", "y_prob", "y_pred"}},
        },
        "figures": {
            "roc_curve": str(ROC_PATH),
            "confusion_matrix": str(CM_PATH),
        },
    }
    METRICS_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["metrics"], indent=2))
    print(f"Saved {METRICS_PATH}")
    print(f"Saved {ROC_PATH}")
    print(f"Saved {CM_PATH}")


if __name__ == "__main__":
    main()
