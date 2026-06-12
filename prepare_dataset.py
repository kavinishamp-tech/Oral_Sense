import os
import shutil
import random
from pathlib import Path

BASE_DIR   = r"C:\Users\Sruti Sivashankar\OneDrive\Desktop\oral_cancer_ai"
OUTPUT_DIR = os.path.join(BASE_DIR, "data", "split")
SEED       = 42
random.seed(SEED)
VALID_EXT  = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

SOURCE_FOLDERS = {
    "OSCC": [
        r"C:\Users\Sruti Sivashankar\OneDrive\Desktop\oral_cancer_ai\data\histopath\OSCC",
        r"C:\Users\Sruti Sivashankar\Downloads\Peradeniya\First Set\100x OSCC Histopathological Images",
        r"C:\Users\Sruti Sivashankar\Downloads\Peradeniya\Second Set\400x OSCC Histopathological Images",
    ],
    "Normal": [
        r"C:\Users\Sruti Sivashankar\OneDrive\Desktop\oral_cancer_ai\data\histopath\Normal",
        r"C:\Users\Sruti Sivashankar\Downloads\Peradeniya\First Set\100x Normal Oral Cavity Histopathological Images",
        r"C:\Users\Sruti Sivashankar\Downloads\Peradeniya\Second Set\400x Normal Oral Cavity Histopathological Images",
    ]
}

# Delete old split folder and recreate fresh
import shutil as sh
split_dir = os.path.join(BASE_DIR, "data", "split")
if os.path.exists(split_dir):
    sh.rmtree(split_dir)
    print("🗑️  Old split folder deleted")

for split in ["train", "val", "test"]:
    for cls in ["OSCC", "Normal"]:
        os.makedirs(os.path.join(OUTPUT_DIR, split, cls), exist_ok=True)
print("✅ Output folders created")

all_images = {"OSCC": [], "Normal": []}
print("\n📂 Scanning all datasets...")
for cls, folders in SOURCE_FOLDERS.items():
    for folder in folders:
        p = Path(folder)
        if not p.exists():
            print(f"   ⚠️  Not found: {folder}")
            continue
        imgs = [str(f) for f in p.rglob("*") if f.suffix.lower() in VALID_EXT]
        all_images[cls].extend(imgs)
        print(f"   ✅ {cls} ← {p.name}: {len(imgs)} images")

print("\n🔍 Removing duplicates...")
for cls in ["OSCC", "Normal"]:
    seen, unique = set(), []
    for img in all_images[cls]:
        fname = os.path.basename(img)
        if fname not in seen:
            seen.add(fname)
            unique.append(img)
    removed = len(all_images[cls]) - len(unique)
    all_images[cls] = unique
    print(f"   {cls}: {len(unique)} unique ({removed} duplicates removed)")

min_count = min(len(all_images["OSCC"]), len(all_images["Normal"]))
print(f"\n⚖️  Balancing to {min_count} images per class...")
for cls in ["OSCC", "Normal"]:
    random.shuffle(all_images[cls])
    all_images[cls] = all_images[cls][:min_count]
    print(f"   {cls}: {len(all_images[cls])} images")

print("\n📁 Splitting and copying 70/15/15...")
for cls in ["OSCC", "Normal"]:
    imgs    = all_images[cls][:]
    random.shuffle(imgs)
    total   = len(imgs)
    n_train = int(total * 0.70)
    n_val   = int(total * 0.15)
    split_data = {
        "train": imgs[:n_train],
        "val":   imgs[n_train: n_train + n_val],
        "test":  imgs[n_train + n_val:]
    }
    for split, files in split_data.items():
        for i, src in enumerate(files):
            ext = Path(src).suffix.lower()
            dst = os.path.join(OUTPUT_DIR, split, cls,
                               f"{cls}_{split}_{i:04d}{ext}")
            shutil.copy2(src, dst)
        print(f"   ✅ {split}/{cls}: {len(files)} images copied")

print("\n" + "="*55)
print("  DATASET READY!")
print("="*55)
total = 0
for split in ["train", "val", "test"]:
    for cls in ["OSCC", "Normal"]:
        path  = os.path.join(OUTPUT_DIR, split, cls)
        count = len(os.listdir(path))
        total += count
        print(f"   {split}/{cls}: {count} images")
print(f"\n   Total images: {total}")
print("="*55)
print("\n✅ Now run: python train_scratch.py")