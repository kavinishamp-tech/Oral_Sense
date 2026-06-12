import numpy as np
import shap
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import tensorflow as tf
import os

# ── Paths ──────────────────────────────────────────────
MULTI_MODEL_PATH = r"C:\Users\Sruti Sivashankar\OneDrive\Desktop\oral_cancer_ai\models\multimodal_model.h5"
RESULTS_DIR      = r"C:\Users\Sruti Sivashankar\OneDrive\Desktop\oral_cancer_ai\results"

# ── Load model ─────────────────────────────────────────
print("Loading multimodal model...")
multi_model = tf.keras.models.load_model(MULTI_MODEL_PATH, compile=False)
multi_model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
print("Model loaded!")

FEATURE_NAMES = ['Age', 'Sex', 'Smoking', 'Chewing', 'Areca Nut', 'Alcohol']
CLASS_NAMES   = ['Normal', 'OC', 'OPMD', 'Variations']
DUMMY_IMAGE   = np.zeros((1, 224, 224, 3), dtype=np.float32)

# ── Background population ──────────────────────────────
background = np.array([
    [0.3, 1, 0, 0, 0, 0],
    [0.4, 0, 0, 0, 0, 0],
    [0.5, 1, 1, 0, 0, 0],
    [0.6, 1, 0, 1, 1, 0],
    [0.7, 1, 1, 1, 1, 1],
    [0.4, 0, 0, 0, 1, 0],
    [0.5, 1, 0, 0, 1, 1],
    [0.3, 0, 0, 0, 0, 0],
    [0.6, 1, 1, 0, 1, 0],
    [0.8, 1, 1, 1, 1, 1],
], dtype=np.float32)

# ── Prediction wrapper ─────────────────────────────────
def predict_meta(meta_batch):
    results = []
    for row in meta_batch:
        meta = row.reshape(1, -1).astype(np.float32)
        pred = multi_model(
            {'image_input': DUMMY_IMAGE, 'meta_input': meta},
            training=False
        ).numpy()[0]
        results.append(pred)
    return np.array(results)

# ── Test patients ──────────────────────────────────────
test_patients = np.array([
    [0.44, 1, 1, 1, 1, 0],
    [0.25, 0, 0, 0, 0, 0],
    [0.62, 1, 0, 1, 1, 1],
    [0.35, 1, 1, 0, 0, 1],
], dtype=np.float32)

test_labels = [
    "45yr Male · Smoking+Chewing+Areca",
    "30yr Female · No Habits",
    "60yr Male · Chewing+Areca+Alcohol",
    "38yr Male · Smoking+Alcohol"
]

print("\nRunning SHAP — this takes 2-3 minutes...")
explainer  = shap.KernelExplainer(predict_meta, background)
shap_values = explainer.shap_values(test_patients, nsamples=100)
print("SHAP done!")

# ── Plot 1: OC feature importance ─────────────────────
plt.figure(figsize=(10, 5))
vals = np.abs(shap_values[1]).mean(axis=0)
max_val = max(vals)
colors = ['#c0392b' if v == max_val else '#1e5fa8' for v in vals]
bars = plt.barh(FEATURE_NAMES, vals, color=colors, height=0.5)
for bar, val in zip(bars, vals):
    plt.text(bar.get_width() + 0.001, bar.get_y() + bar.get_height()/2,
             f'{val:.4f}', va='center', fontsize=10)
plt.xlabel('Mean |SHAP Value|')
plt.title('Feature Importance for OC Risk — SHAP Analysis', fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, 'shap_oc_importance.png'), dpi=150)
plt.close()
print("✅ shap_oc_importance.png saved")

# ── Plot 2: All 4 classes ──────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
colors_cls = ['#0d9e6e', '#c0392b', '#ea6a1a', '#d97706']
for i, (cls, col) in enumerate(zip(CLASS_NAMES, colors_cls)):
    ax  = axes[i//2][i%2]
    vals = np.abs(shap_values[i]).mean(axis=0)
    ax.barh(FEATURE_NAMES, vals, color=col, height=0.5, alpha=0.85)
    ax.set_title(f'SHAP — {cls}', fontweight='bold', color=col)
    ax.set_xlabel('Mean |SHAP Value|')
plt.suptitle('SHAP Feature Importance — All 4 Risk Classes', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, 'shap_all_classes.png'), dpi=150)
plt.close()
print("✅ shap_all_classes.png saved")

# ── Plot 3: Per patient waterfall ──────────────────────
for idx, (patient, label) in enumerate(zip(test_patients, test_labels)):
    pred      = predict_meta(patient.reshape(1, -1))[0]
    top_cls   = int(np.argmax(pred))
    top_prob  = pred[top_cls] * 100
    sv        = shap_values[top_cls][idx]
    bar_colors = ['#c0392b' if v > 0 else '#0d9e6e' for v in sv]

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.barh(FEATURE_NAMES, sv, color=bar_colors, height=0.5)
    for bar, val in zip(bars, sv):
        ax.text(
            bar.get_width() + (0.001 if val >= 0 else -0.001),
            bar.get_y() + bar.get_height()/2,
            f'{val:+.4f}', va='center',
            ha='left' if val >= 0 else 'right', fontsize=10, fontweight='bold'
        )
    ax.axvline(0, color='black', linewidth=0.8)
    ax.set_xlabel('SHAP Value')
    ax.set_title(
        f'{label}\nPredicted: {CLASS_NAMES[top_cls]} ({top_prob:.1f}%)',
        fontweight='bold'
    )
    ax.text(0.98, 0.02,
        '🔴 Red = increases risk  |  🟢 Green = reduces risk',
        transform=ax.transAxes, fontsize=9,
        color='gray', ha='right', va='bottom')
    plt.tight_layout()
    fname = f'shap_patient_{idx+1}.png'
    plt.savefig(os.path.join(RESULTS_DIR, fname), dpi=150)
    plt.close()
    print(f"✅ {fname} saved — {label}")

print("\n✅ ALL SHAP plots saved to results/ folder!")
print("Files: shap_oc_importance.png, shap_all_classes.png, shap_patient_1-4.png")