import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import cv2

model_path = r"C:\Users\Sruti Sivashankar\OneDrive\Desktop\oral_cancer_ai\models\best_model.h5"
results_dir = r"C:\Users\Sruti Sivashankar\OneDrive\Desktop\oral_cancer_ai\results"
data_dir = r"C:\Users\Sruti Sivashankar\OneDrive\Desktop\oral_cancer_ai\data\augmented"

class_names = ['Normal', 'OC', 'OPMD', 'Variations']

# Load model
print("Loading model...")
model = tf.keras.models.load_model(model_path)

# Find last conv layer
last_conv_layer = None
for layer in reversed(model.layers):
    if isinstance(layer, tf.keras.layers.Conv2D):
        last_conv_layer = layer.name
        break
print(f"Using layer: {last_conv_layer}")

def get_gradcam_heatmap(img_array, model, last_conv_layer_name):
    grad_model = tf.keras.models.Model(
        inputs=model.input,
        outputs=[
            model.get_layer(last_conv_layer_name).output,
            model.output
        ]
    )
    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)
        pred_index = tf.argmax(predictions[0])
        class_channel = predictions[:, pred_index]

    grads = tape.gradient(class_channel, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)
    return heatmap.numpy(), pred_index.numpy(), predictions[0].numpy()

def overlay_heatmap(img, heatmap):
    heatmap = cv2.resize(heatmap, (img.shape[1], img.shape[0]))
    heatmap = np.uint8(255 * heatmap)
    heatmap_colored = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
    superimposed = cv2.addWeighted(img, 0.6, heatmap_colored, 0.4, 0)
    return superimposed

# Get one sample image from each class
print("\nGenerating Grad-CAM visualizations...")
fig, axes = plt.subplots(4, 3, figsize=(14, 18))
fig.suptitle("Grad-CAM Explainability — AI Focus Areas", fontsize=16)

for row, cls in enumerate(class_names):
    cls_folder = os.path.join(data_dir, cls)
    img_files = [f for f in os.listdir(cls_folder)
                 if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    img_path = os.path.join(cls_folder, img_files[0])

    # Load and preprocess
    img = cv2.imread(img_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (224, 224))
    img_array = np.expand_dims(img / 255.0, axis=0).astype(np.float32)

    # Get heatmap
    heatmap, pred_idx, probs = get_gradcam_heatmap(
        img_array, model, last_conv_layer
    )
    superimposed = overlay_heatmap(img, heatmap)

    # Plot original
    axes[row, 0].imshow(img)
    axes[row, 0].set_title(f"Original\nTrue: {cls}")
    axes[row, 0].axis('off')

    # Plot heatmap
    axes[row, 1].imshow(heatmap, cmap='jet')
    axes[row, 1].set_title("Grad-CAM Heatmap")
    axes[row, 1].axis('off')

    # Plot overlay
    confidence = probs[pred_idx] * 100
    axes[row, 2].imshow(superimposed)
    axes[row, 2].set_title(
        f"Overlay\nPred: {class_names[pred_idx]} ({confidence:.1f}%)"
    )
    axes[row, 2].axis('off')

plt.tight_layout()
save_path = os.path.join(results_dir, 'gradcam_results.png')
plt.savefig(save_path, dpi=150, bbox_inches='tight')
plt.show()
print(f"\n✅ Grad-CAM saved to: {save_path}")