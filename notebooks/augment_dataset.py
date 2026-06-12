import os
import cv2
import numpy as np
from tqdm import tqdm

base_path = r"C:\Users\Sruti Sivashankar\Downloads\SMART-OM\SMART-OM"

folders = {
    "Normal": "01. Normal\\01. Unannotated",
    "Variations": "02. Variation from normal\\01. Unannotated",
    "OPMD": "03. OPMD\\01. Unannotated",
    "OC": "04. Oral Cancer\\01. Unannotated"
}

# Save augmented images here
save_base = r"C:\Users\Sruti Sivashankar\OneDrive\Desktop\oral_cancer_ai\data\augmented"
os.makedirs(save_base, exist_ok=True)

for cls in folders:
    os.makedirs(os.path.join(save_base, cls), exist_ok=True)

def get_all_images(folder_path):
    images = []
    for root, dirs, files in os.walk(folder_path):
        for file in files:
            if file.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                images.append(os.path.join(root, file))
    return images

def augment_image(img):
    augmented = []
    # Flip horizontal
    augmented.append(cv2.flip(img, 1))
    # Flip vertical
    augmented.append(cv2.flip(img, 0))
    # Rotate 90
    augmented.append(cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE))
    # Rotate 180
    augmented.append(cv2.rotate(img, cv2.ROTATE_180))
    # Brightness increase
    bright = cv2.convertScaleAbs(img, alpha=1.2, beta=30)
    augmented.append(bright)
    # Brightness decrease
    dark = cv2.convertScaleAbs(img, alpha=0.8, beta=-30)
    augmented.append(dark)
    return augmented

# Target number of images per class
TARGET = 500

print("=== Data Augmentation ===\n")

for cls, subfolder in folders.items():
    full_path = os.path.join(base_path, subfolder)
    images = get_all_images(full_path)
    save_folder = os.path.join(save_base, cls)
    
    print(f"\n{cls}: {len(images)} original images")
    
    # First copy all original images
    for i, img_path in enumerate(tqdm(images, desc=f"Copying {cls}")):
        img = cv2.imread(img_path)
        if img is not None:
            img = cv2.resize(img, (224, 224))
            cv2.imwrite(os.path.join(save_folder, f"orig_{i}.jpg"), img)
    
    # Augment only if below TARGET
    if len(images) < TARGET:
        needed = TARGET - len(images)
        aug_count = 0
        i = 0
        print(f"  Need {needed} more images — augmenting...")
        while aug_count < needed:
            img = cv2.imread(images[i % len(images)])
            if img is not None:
                img = cv2.resize(img, (224, 224))
                augmented = augment_image(img)
                for j, aug_img in enumerate(augmented):
                    if aug_count >= needed:
                        break
                    cv2.imwrite(
                        os.path.join(save_folder, f"aug_{aug_count}.jpg"),
                        aug_img
                    )
                    aug_count += 1
            i += 1
    
    # Count final
    final_count = len(os.listdir(save_folder))
    print(f"  ✅ {cls}: {final_count} images after augmentation")

print("\n✅ Augmentation complete!")