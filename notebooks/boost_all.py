import cv2
import os
import numpy as np
import random

BASE    = r"C:\Users\Sruti Sivashankar\OneDrive\Desktop\oral_cancer_ai\data\augmented"
TARGET  = 2000
CLASSES = ['OPMD', 'Variations']  # OC already done, Normal already 500 → will add separately

for cls in CLASSES:
    src     = os.path.join(BASE, cls)
    imgs    = [f for f in os.listdir(src) if f.endswith('.jpg')]
    current = len(imgs)
    needed  = TARGET - current

    if needed <= 0:
        print(f"{cls}: already has {current} images, skipping")
        continue

    print(f"\n{cls}: {current} → adding {needed} images...")
    count = 0
    for i in range(needed):
        img_path = os.path.join(src, random.choice(imgs))
        img      = cv2.imread(img_path)
        if img is None:
            continue

        angle  = random.uniform(-30, 30)
        M      = cv2.getRotationMatrix2D((112, 112), angle, 1.0)
        img    = cv2.warpAffine(img, M, (224, 224))
        factor = random.uniform(0.6, 1.4)
        img    = np.clip(img * factor, 0, 255).astype(np.uint8)
        if random.random() > 0.5:
            img = cv2.flip(img, 1)
        if random.random() > 0.5:
            scale = random.uniform(0.85, 1.15)
            Mz    = cv2.getRotationMatrix2D((112, 112), 0, scale)
            img   = cv2.warpAffine(img, Mz, (224, 224))

        cv2.imwrite(os.path.join(src, f'extra_{cls.lower()}_{i}.jpg'), img)
        count += 1
        if count % 200 == 0:
            print(f"  {count}/{needed}...")

    print(f"{cls} done → now has {len(os.listdir(src))} images")

# Also boost Normal from 500 to 2000
src     = os.path.join(BASE, 'Normal')
imgs    = [f for f in os.listdir(src) if f.endswith('.jpg')]
current = len(imgs)
needed  = TARGET - current
print(f"\nNormal: {current} → adding {needed} images...")
count = 0
for i in range(needed):
    img_path = os.path.join(src, random.choice(imgs))
    img      = cv2.imread(img_path)
    if img is None:
        continue
    angle  = random.uniform(-20, 20)
    M      = cv2.getRotationMatrix2D((112, 112), angle, 1.0)
    img    = cv2.warpAffine(img, M, (224, 224))
    factor = random.uniform(0.7, 1.3)
    img    = np.clip(img * factor, 0, 255).astype(np.uint8)
    if random.random() > 0.5:
        img = cv2.flip(img, 1)
    cv2.imwrite(os.path.join(src, f'extra_normal_{i}.jpg'), img)
    count += 1
    if count % 200 == 0:
        print(f"  {count}/{needed}...")

print(f"Normal done → now has {len(os.listdir(src))} images")

print("\n✅ All classes balanced!")
for cls in ['Normal', 'OC', 'OPMD', 'Variations']:
    count = len(os.listdir(os.path.join(BASE, cls)))
    print(f"  {cls}: {count}")