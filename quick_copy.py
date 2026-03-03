"""Quick organiser — copies remaining val/test splits. Train was already done."""
import os, shutil, sys
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

SRC = Path(r"C:\Users\rolln\.cache\kagglehub\datasets\sovitrath\diabetic-retinopathy-224x224-2019-data\versions\4\colored_images")
DST = Path(r"C:\maj_proj\dataset")

LABEL_MAP = {"No_DR": 0, "Mild": 1, "Moderate": 2, "Severe": 3, "Proliferate_DR": 4}

# Collect all images
rows = []
for class_dir in sorted(SRC.iterdir()):
    if not class_dir.is_dir():
        continue
    label = LABEL_MAP.get(class_dir.name)
    if label is None:
        continue
    for img in class_dir.iterdir():
        if img.suffix.lower() in (".png", ".jpg", ".jpeg"):
            rows.append({"diagnosis": label, "path": str(img)})

df = pd.DataFrame(rows)
print(f"Total images: {len(df)}")

train_df, temp_df = train_test_split(df, test_size=0.30, random_state=42, stratify=df["diagnosis"])
val_df, test_df = train_test_split(temp_df, test_size=0.50, random_state=42, stratify=temp_df["diagnosis"])

print(f"train={len(train_df)} val={len(val_df)} test={len(test_df)}")

# Create dirs
for s in ("train", "val", "test"):
    for c in range(5):
        os.makedirs(str(DST / s / str(c)), exist_ok=True)

# Check what's already copied
existing_train = sum(len(os.listdir(str(DST / "train" / str(c)))) for c in range(5))
existing_val = sum(len(os.listdir(str(DST / "val" / str(c)))) for c in range(5))
existing_test = sum(len(os.listdir(str(DST / "test" / str(c)))) for c in range(5))
print(f"Already copied: train={existing_train} val={existing_val} test={existing_test}")

for split_name, split_df in [("train", train_df), ("val", val_df), ("test", test_df)]:
    dest_base = DST / split_name
    count = 0
    for _, row in split_df.iterrows():
        src = row["path"]
        fname = os.path.basename(src)
        dest = str(dest_base / str(row["diagnosis"]) / fname)
        if not os.path.exists(dest):
            shutil.copy2(src, dest)
            count += 1
    print(f"  {split_name}: copied {count} new files")

# Summary
print("\n=== Dataset Summary ===")
for s in ("train", "val", "test"):
    for c in range(5):
        d = DST / s / str(c)
        n = len(os.listdir(str(d)))
        print(f"  {s}/{c}: {n}")
print("DONE")
