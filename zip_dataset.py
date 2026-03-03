"""
Zip the dataset folder for upload to Google Colab.
Creates dataset.zip containing the dataset/ folder structure.

Usage:
    python zip_dataset.py
"""
import os
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent
DATASET_DIR = PROJECT_ROOT / "dataset"
OUTPUT_ZIP = PROJECT_ROOT / "dataset.zip"


def zip_dataset():
    if not DATASET_DIR.is_dir():
        print(f"ERROR: Dataset directory not found: {DATASET_DIR}")
        return

    print(f"Zipping {DATASET_DIR} ...")

    # Count files
    total_files = 0
    for split in ["train", "val", "test"]:
        split_dir = DATASET_DIR / split
        if split_dir.is_dir():
            count = sum(1 for _ in split_dir.rglob("*") if _.is_file())
            print(f"  {split}: {count} files")
            total_files += count

    print(f"  Total: {total_files} files")
    print(f"  Creating {OUTPUT_ZIP} ...")

    with zipfile.ZipFile(OUTPUT_ZIP, "w", zipfile.ZIP_DEFLATED) as zf:
        done = 0
        for root, dirs, files in os.walk(DATASET_DIR):
            for file in files:
                file_path = Path(root) / file
                arcname = file_path.relative_to(PROJECT_ROOT)
                zf.write(file_path, arcname)
                done += 1
                if done % 200 == 0:
                    print(f"    {done}/{total_files} ...")

    size_mb = OUTPUT_ZIP.stat().st_size / (1024 * 1024)
    print(f"\n✅ Done! Created: {OUTPUT_ZIP} ({size_mb:.1f} MB)")
    print(f"   Upload this file to Google Colab using the notebook.")


if __name__ == "__main__":
    zip_dataset()
