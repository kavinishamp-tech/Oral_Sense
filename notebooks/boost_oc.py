import cv2
import os
import numpy as np
import random

src     = r"C:\Users\Sruti Sivashankar\OneDrive\Desktop\oral_cancer_ai\data\augmented\OC"
target  = 2000

imgs    = [f for f in os.listdir(src) if f.endswith('.jpg')]
current = len(imgs)
needed  = target - current

print(f"Current OC images: {current}")
print(f"Need to add: {needed}")
print("Augmenting... please wait...")

count = 0
for i in range(needed):
    img_path = os.path.join(src, random.choice(imgs))
    img      = cv2.imread(img_path)

    if img is None:
        continue

    # Random rotation
    angle = random.uniform(-30, 30)
    M     = cv2.getRotationMatrix2D((112, 112), angle, 1.0)
    img   = cv2.warpAffine(img, M, (224, 224))

    # Random brightness
    factor = random.uniform(0.6, 1.4)
    img    = np.clip(img * factor, 0, 255).astype(np.uint8)

    # Random flip
    if random.random() > 0.5:
        img = cv2.flip(img, 1)

    # Random zoom
    if random.random() > 0.5:
        scale  = random.uniform(0.85, 1.15)
        center = (112, 112)
        Mz     = cv2.getRotationMatrix2D(center, 0, scale)
        img    = cv2.warpAffine(img, Mz, (224, 224))

    out = os.path.join(src, f'extra_oc_{i}.jpg')
    cv2.imwrite(out, img)
    count += 1

    if count % 100 == 0:
        print(f"  Added {count}/{needed} images...")

final = len(os.listdir(src))
print(f"\nDone! Added {count} images.")
print(f"OC folder now has: {final} images")