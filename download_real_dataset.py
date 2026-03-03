"""
Download the APTOS 2019 Blindness Detection dataset (real retinal fundus images)
and organise it into ImageFolder layout for training.

Source: https://www.kaggle.com/competitions/aptos2019-blindness-detection

The APTOS dataset contains 3,662 training images graded 0-4:
    0 — No DR
    1 — Mild
    2 — Moderate
    3 — Severe
    4 — Proliferative DR

This script will:
    1. Download via kagglehub  (auto-authenticates or prompts for credentials)
    2. Read train.csv
    3. Stratified split into train (70%) / val (15%) / test (15%)
    4. Copy images into dataset/{train,val,test}/{0,1,2,3,4}/

Usage:
    python download_real_dataset.py
"""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from config import DATASET_DIR

# Target directory for the organised dataset
REAL_DATASET_DIR = DATASET_DIR  # reuse the same config path

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15
RANDOM_STATE = 42


def download_aptos() -> Path:
    """Download APTOS 2019 dataset via kagglehub. Returns path to downloaded data."""
    import kagglehub

    print("Downloading APTOS 2019 Blindness Detection dataset (resized 224×224) …")
    print("(If prompted, enter your Kaggle credentials.)")
    print("(You can find your API token at https://www.kaggle.com/settings → API → Create New Token)")
    print()

    # Use the pre-resized 224x224 version (~300 MB instead of 8 GB)
    dataset_path = kagglehub.dataset_download("sovitrath/diabetic-retinopathy-224x224-2019-data")
    print(f"\nDataset downloaded to: {dataset_path}")
    return Path(dataset_path)


def find_csv_and_images(download_dir: Path):
    """Locate the data structure inside the download — either ImageFolder or CSV."""
    known_labels = {"Mild", "Moderate", "No_DR", "Severe",
                    "Proliferative_DR", "Proliferate_DR"}

    # Check for colored_images / gaussian_filtered_images folder
    for folder_name in ("colored_images", "gaussian_filtered_images"):
        candidate = download_dir / folder_name
        if candidate.is_dir():
            subdirs = [d for d in candidate.iterdir() if d.is_dir()]
            if any(d.name in known_labels for d in subdirs):
                print(f"Found class-folder layout at: {candidate}")
                return None, candidate

    # Check for train/{0,1,2,3,4} layout
    train_dir = download_dir / "train"
    if train_dir.is_dir():
        subdirs = [d for d in train_dir.iterdir() if d.is_dir()]
        if any(d.name.isdigit() for d in subdirs):
            print(f"Found ImageFolder layout at: {download_dir}")
            return None, download_dir

    # Check for CSV
    csv_path = download_dir / "train.csv"
    if csv_path.exists():
        # Find image directory
        for img_dir_name in ("train_images", "images", "train"):
            img_dir = download_dir / img_dir_name
            if img_dir.is_dir():
                img_count = sum(1 for f in img_dir.iterdir() if f.suffix.lower() in (".png", ".jpg", ".jpeg"))
                print(f"Found CSV: {csv_path}")
                print(f"Found {img_count} images in: {img_dir}")
                return csv_path, img_dir

    raise FileNotFoundError(f"No recognised dataset format under {download_dir}")


def find_image_file(image_dir: Path, id_code: str) -> Path | None:
    """Find the actual image file for a given id_code (without extension)."""
    for ext in (".png", ".jpg", ".jpeg"):
        candidate = image_dir / f"{id_code}{ext}"
        if candidate.exists():
            return candidate
    return None


def organise_dataset(csv_path: Path | None, image_dir: Path, output_dir: Path) -> None:
    """Split and copy images into ImageFolder layout."""

    # Label name → numeric mapping for text-labelled folders
    LABEL_MAP = {
        "No_DR": 0, "No DR": 0, "Mild": 1, "Moderate": 2,
        "Severe": 3, "Proliferative_DR": 4, "Proliferative DR": 4,
        "Proliferate_DR": 4, "Proliferate DR": 4,
        "0": 0, "1": 1, "2": 2, "3": 3, "4": 4,
    }

    if csv_path is None:
        # ImageFolder layout detected — collect all images with their labels
        print("Organising from ImageFolder layout …")
        rows = []
        for class_dir in sorted(image_dir.iterdir()):
            if not class_dir.is_dir():
                continue
            label = LABEL_MAP.get(class_dir.name)
            if label is None:
                print(f"  Skipping unknown folder: {class_dir.name}")
                continue
            for img_path in class_dir.iterdir():
                if img_path.suffix.lower() in (".png", ".jpg", ".jpeg", ".bmp", ".tiff"):
                    rows.append({"id_code": img_path.stem, "diagnosis": label, "path": img_path})
        valid_df = pd.DataFrame(rows)
        print(f"Found {len(valid_df)} images across {valid_df['diagnosis'].nunique()} classes")
        print(f"Label distribution:\n{valid_df['diagnosis'].value_counts().sort_index()}\n")
    else:
        # CSV-based layout
        df = pd.read_csv(csv_path)
        print(f"\nCSV has {len(df)} rows.")
        print(f"Label distribution:\n{df['diagnosis'].value_counts().sort_index()}\n")

        valid_rows = []
        missing = 0
        for _, row in df.iterrows():
            img_path = find_image_file(image_dir, row["id_code"])
            if img_path:
                valid_rows.append({"id_code": row["id_code"], "diagnosis": row["diagnosis"], "path": img_path})
            else:
                missing += 1

        if missing > 0:
            print(f"Warning: {missing} images referenced in CSV were not found on disk.")

        valid_df = pd.DataFrame(valid_rows)
        print(f"Valid images: {len(valid_df)}")

    if len(valid_df) == 0:
        raise RuntimeError("No valid images found!")

    # Stratified split
    train_df, temp_df = train_test_split(
        valid_df, test_size=(VAL_RATIO + TEST_RATIO),
        random_state=RANDOM_STATE, stratify=valid_df["diagnosis"],
    )
    relative_test = TEST_RATIO / (VAL_RATIO + TEST_RATIO)
    val_df, test_df = train_test_split(
        temp_df, test_size=relative_test,
        random_state=RANDOM_STATE, stratify=temp_df["diagnosis"],
    )

    print(f"\nSplit sizes: train={len(train_df)}, val={len(val_df)}, test={len(test_df)}")

    # Clear old dataset
    if output_dir.exists():
        print(f"Removing old dataset at {output_dir} …")
        shutil.rmtree(output_dir)

    # Pre-create all directories
    for split_name in ("train", "val", "test"):
        for cls in range(5):
            d = output_dir / split_name / str(cls)
            os.makedirs(str(d), exist_ok=True)

    # Copy images
    for split_name, split_df in [("train", train_df), ("val", val_df), ("test", test_df)]:
        for _, row in split_df.iterrows():
            cls = str(row["diagnosis"])
            dest_dir = output_dir / split_name / cls
            src = Path(row["path"])
            dest = dest_dir / src.name
            shutil.copy2(str(src), str(dest))
        print(f"  {split_name}: {len(split_df)} images copied")

    # Print final summary
    print("\n═══ Dataset Summary ═══")
    for split_name in ("train", "val", "test"):
        split_dir = output_dir / split_name
        if split_dir.is_dir():
            for cls_dir in sorted(split_dir.iterdir()):
                if cls_dir.is_dir():
                    n = len(list(cls_dir.iterdir()))
                    print(f"  {split_name}/{cls_dir.name}: {n} images")


def main() -> None:
    print("═══════════════════════════════════════════════════════")
    print("  Download & Organise Real DR Dataset (APTOS 2019)")
    print("═══════════════════════════════════════════════════════\n")

    # Step 1: Download
    download_dir = download_aptos()

    # Step 2: Find CSV and images
    csv_path, image_dir = find_csv_and_images(download_dir)

    # Step 3: Organise into ImageFolder layout
    organise_dataset(csv_path, image_dir, REAL_DATASET_DIR)

    print("\n✅ Real dataset ready for training!")
    print(f"   Location: {REAL_DATASET_DIR}")
    print("\n   Next: python run_training.py")


if __name__ == "__main__":
    main()
