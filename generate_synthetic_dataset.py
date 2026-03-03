"""
Generate a synthetic retinal-fundus-like dataset in ImageFolder layout.

Creates:
    dataset/{train,val,test}/{0,1,2,3,4}/<images>.png

Each image is a 256×256 synthetic circle with colour/noise variations
per class so the model has a *learnable* signal (not pure random noise).

Class-specific traits:
    0 (No DR)       — clean orange disc, smooth
    1 (Mild)        — orange disc + faint red micro-dots
    2 (Moderate)    — disc + denser red dots + small blotches
    3 (Severe)      — disc + large haemorrhage blobs
    4 (Proliferative) — disc + bright neovascularisation streaks

Usage:
    python generate_synthetic_dataset.py
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

import cv2
import numpy as np

_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from config import DATASET_DIR

# Counts per split per class
TRAIN_PER_CLASS = 120
VAL_PER_CLASS = 25
TEST_PER_CLASS = 25

IMG_SIZE = 256
SEED = 42


def _make_base_fundus(rng: np.random.Generator) -> np.ndarray:
    """Orange-ish circular fundus on a black background."""
    img = np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
    cx, cy = IMG_SIZE // 2, IMG_SIZE // 2
    radius = rng.integers(85, 105)
    # BGR: blueish-orange background
    base_color = (
        int(rng.integers(20, 50)),
        int(rng.integers(80, 130)),
        int(rng.integers(160, 220)),
    )
    cv2.circle(img, (cx, cy), int(radius), base_color, -1)
    # Slight Gaussian blur for realism
    img = cv2.GaussianBlur(img, (5, 5), 1.5)
    return img


def _add_micro_dots(img: np.ndarray, rng: np.random.Generator, n: int) -> None:
    """Small red dots (micro-aneurysms)."""
    cx, cy = IMG_SIZE // 2, IMG_SIZE // 2
    for _ in range(n):
        angle = rng.uniform(0, 2 * np.pi)
        r = rng.integers(20, 80)
        x = int(cx + r * np.cos(angle))
        y = int(cy + r * np.sin(angle))
        radius = int(rng.integers(1, 4))
        color = (0, 0, int(rng.integers(180, 255)))  # red in BGR
        cv2.circle(img, (x, y), radius, color, -1)


def _add_blotches(img: np.ndarray, rng: np.random.Generator, n: int) -> None:
    """Irregular dark-red blotches (haemorrhages)."""
    cx, cy = IMG_SIZE // 2, IMG_SIZE // 2
    for _ in range(n):
        angle = rng.uniform(0, 2 * np.pi)
        r = rng.integers(15, 75)
        x = int(cx + r * np.cos(angle))
        y = int(cy + r * np.sin(angle))
        axes = (int(rng.integers(4, 12)), int(rng.integers(4, 12)))
        rotation = int(rng.integers(0, 180))
        color = (int(rng.integers(0, 30)), int(rng.integers(0, 40)), int(rng.integers(100, 180)))
        cv2.ellipse(img, (x, y), axes, rotation, 0, 360, color, -1)


def _add_streaks(img: np.ndarray, rng: np.random.Generator, n: int) -> None:
    """Bright yellowish streaks (neovascularisation proxy)."""
    cx, cy = IMG_SIZE // 2, IMG_SIZE // 2
    for _ in range(n):
        angle = rng.uniform(0, 2 * np.pi)
        r1 = rng.integers(10, 50)
        r2 = rng.integers(50, 90)
        x1 = int(cx + r1 * np.cos(angle))
        y1 = int(cy + r1 * np.sin(angle))
        x2 = int(cx + r2 * np.cos(angle + rng.uniform(-0.3, 0.3)))
        y2 = int(cy + r2 * np.sin(angle + rng.uniform(-0.3, 0.3)))
        color = (int(rng.integers(0, 60)), int(rng.integers(200, 255)), int(rng.integers(200, 255)))
        cv2.line(img, (x1, y1), (x2, y2), color, int(rng.integers(1, 3)))


def generate_image(cls: int, rng: np.random.Generator) -> np.ndarray:
    """Create one synthetic fundus image for a given DR class."""
    img = _make_base_fundus(rng)

    if cls == 0:
        pass  # clean
    elif cls == 1:
        _add_micro_dots(img, rng, rng.integers(3, 8))
    elif cls == 2:
        _add_micro_dots(img, rng, rng.integers(8, 18))
        _add_blotches(img, rng, rng.integers(2, 5))
    elif cls == 3:
        _add_micro_dots(img, rng, rng.integers(12, 25))
        _add_blotches(img, rng, rng.integers(5, 12))
    elif cls == 4:
        _add_micro_dots(img, rng, rng.integers(10, 20))
        _add_blotches(img, rng, rng.integers(4, 8))
        _add_streaks(img, rng, rng.integers(5, 12))

    # Add a little Gaussian noise
    noise = rng.normal(0, 5, img.shape).astype(np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    return img


def main() -> None:
    rng = np.random.default_rng(SEED)
    splits = {
        "train": TRAIN_PER_CLASS,
        "val": VAL_PER_CLASS,
        "test": TEST_PER_CLASS,
    }

    total = sum(v * 5 for v in splits.values())
    print(f"Generating {total} synthetic fundus images …")

    for split_name, count in splits.items():
        for cls in range(5):
            out_dir = DATASET_DIR / split_name / str(cls)
            out_dir.mkdir(parents=True, exist_ok=True)
            for i in range(count):
                img = generate_image(cls, rng)
                path = out_dir / f"{split_name}_c{cls}_{i:04d}.png"
                cv2.imwrite(str(path), img)

    print(f"Done — dataset written to {DATASET_DIR}")
    # Print summary
    for split_name in splits:
        split_dir = DATASET_DIR / split_name
        for cls_dir in sorted(split_dir.iterdir()):
            n = len(list(cls_dir.glob("*.png")))
            print(f"  {split_name}/{cls_dir.name}: {n} images")


if __name__ == "__main__":
    main()
