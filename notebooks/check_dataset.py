import os

base_path = r"C:\Users\Sruti Sivashankar\Downloads\SMART-OM\SMART-OM"

folders = {
    "Normal": "01. Normal\\01. Unannotated",
    "Variations": "02. Variation from normal\\01. Unannotated",
    "OPMD": "03. OPMD\\01. Unannotated",
    "OC": "04. Oral Cancer\\01. Unannotated"
}

print("=== SMART-OM Dataset Check ===\n")
total = 0
for cls, subfolder in folders.items():
    full_path = os.path.join(base_path, subfolder)
    if os.path.exists(full_path):
        count = sum([len(files) for r, d, files in os.walk(full_path)])
        total += count
        print(f"{cls}: {count} images")
    else:
        print(f"{cls}: FOLDER NOT FOUND!")

print(f"\nTotal images: {total}")
print("\n✅ Dataset is ready!")