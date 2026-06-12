import os
import cv2
import matplotlib.pyplot as plt
import numpy as np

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

print("=== Dataset Exploration ===\n")

fig, axes = plt.subplots(4, 3, figsize=(12, 16))
fig.suptitle("SMART-OM Dataset - Sample Images", fontsize=16)

for row, (cls, subfolder) in enumerate(folders.items()):
    full_path = os.path.join(base_path, subfolder)
    all_images = get_all_images(full_path)
    
    print(f"{cls}: {len(all_images)} images")
    
    # Show first image info
    img = cv2.imread(all_images[0])
    print(f"  Image size: {img.shape}")
    
    # Display 3 sample images per class
    for col in range(3):
        img = cv2.imread(all_images[col])
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        axes[row, col].imshow(img)
        axes[row, col].set_title(f"{cls} - Sample {col+1}")
        axes[row, col].axis('off')

plt.tight_layout()
plt.savefig(r"C:\Users\Sruti Sivashankar\OneDrive\Desktop\oral_cancer_ai\results\sample_images.png")
plt.show()
print("\n✅ Sample images saved to results folder!")