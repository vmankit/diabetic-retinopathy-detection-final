"""
Preprocessing pipeline for Diabetic Retinopathy Detection.

Exact order (enforced):
  1. Remove black borders (contour detection)
  2. Resize to 224 × 224
  3. CLAHE on L-channel (clipLimit=2.0, tileGridSize=8×8)
  4. Ben Graham filter (Gaussian blur → subtract → normalise)
  5. Convert to tensor + ImageNet normalisation
  6. **Train only:** random rotation, horizontal flip, random zoom

Every step is an independent, composable function.
"""

from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from utils.logger import get_logger

logger = get_logger(__name__)


# ═══════════════════════════════════════════════════════════════════════════
# 1. Individual preprocessing functions (operate on BGR numpy arrays)
# ═══════════════════════════════════════════════════════════════════════════

def remove_black_borders(image: np.ndarray) -> np.ndarray:
    """
    Remove black borders around a retinal fundus image using contour detection.

    Args:
        image: BGR uint8 image.

    Returns:
        Cropped BGR image with borders removed.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 10, 255, cv2.THRESH_BINARY)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return image

    largest = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(largest)

    # Guard against degenerate crops
    if w < 10 or h < 10:
        return image

    return image[y : y + h, x : x + w]


def resize_image(
    image: np.ndarray,
    size: Tuple[int, int] = (224, 224),
) -> np.ndarray:
    """Resize image to *size* (width, height) using area interpolation."""
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA)


def apply_clahe(
    image: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: Tuple[int, int] = (8, 8),
) -> np.ndarray:
    """
    Apply CLAHE to the L-channel of the LAB colour space.

    Args:
        image: BGR uint8 image.
        clip_limit: CLAHE contrast-limiting threshold.
        tile_grid_size: Grid size for histogram equalisation.

    Returns:
        Enhanced BGR uint8 image.
    """
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)

    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    l_ch = clahe.apply(l_ch)

    lab = cv2.merge([l_ch, a_ch, b_ch])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def ben_graham_filter(image: np.ndarray, sigma: int = 10) -> np.ndarray:
    """
    Ben Graham preprocessing: amplify local structure.

    ``result = 4 * image - 4 * GaussianBlur(image) + 128``

    Args:
        image: BGR uint8 image.
        sigma: Gaussian kernel sigma.

    Returns:
        Processed BGR uint8 image.
    """
    blurred = cv2.GaussianBlur(image, (0, 0), sigmaX=sigma)
    result = cv2.addWeighted(image, 4, blurred, -4, 128)
    return result


# ═══════════════════════════════════════════════════════════════════════════
# 2. Full pipeline (steps 1–4, returns BGR numpy)
# ═══════════════════════════════════════════════════════════════════════════

def preprocess_image(
    image: np.ndarray,
    size: Tuple[int, int] = (224, 224),
    clahe_clip: float = 2.0,
    clahe_grid: Tuple[int, int] = (8, 8),
    bg_sigma: int = 10,
) -> np.ndarray:
    """
    Apply the full preprocessing pipeline (steps 1-4) on a BGR image.

    Returns:
        Preprocessed BGR uint8 image.
    """
    image = remove_black_borders(image)
    image = resize_image(image, size)
    image = apply_clahe(image, clahe_clip, clahe_grid)
    image = ben_graham_filter(image, bg_sigma)
    return image


# ═══════════════════════════════════════════════════════════════════════════
# 3. PyTorch-compatible transform class
# ═══════════════════════════════════════════════════════════════════════════

class DRPreprocessTransform:
    """
    Callable transform that wraps the full OpenCV preprocessing pipeline
    and optional torchvision augmentations into a single object suitable
    for ``torchvision.datasets.ImageFolder(transform=...)``.

    Receives a **PIL Image** (RGB), returns a **torch.Tensor**.
    """

    def __init__(
        self,
        image_size: Tuple[int, int] = (224, 224),
        clahe_clip: float = 2.0,
        clahe_grid: Tuple[int, int] = (8, 8),
        bg_sigma: int = 10,
        is_training: bool = False,
    ) -> None:
        self.image_size = image_size
        self.clahe_clip = clahe_clip
        self.clahe_grid = clahe_grid
        self.bg_sigma = bg_sigma
        self.is_training = is_training

        # Step 5 + optional step 6
        normalize = transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        )

        if is_training:
            self.tensor_transforms = transforms.Compose([
                transforms.ToPILImage(),
                transforms.RandomRotation(degrees=30),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomAffine(degrees=0, scale=(0.8, 1.2)),
                transforms.ToTensor(),
                normalize,
            ])
        else:
            self.tensor_transforms = transforms.Compose([
                transforms.ToPILImage(),
                transforms.ToTensor(),
                normalize,
            ])

    def __call__(self, image) -> torch.Tensor:
        """
        Args:
            image: PIL Image (RGB) or np.ndarray.

        Returns:
            Preprocessed and normalised tensor of shape (3, 224, 224).
        """
        # Convert to numpy BGR for OpenCV pipeline
        if isinstance(image, Image.Image):
            image_np = np.array(image)  # RGB uint8
        else:
            image_np = image

        if image_np.ndim == 2:
            image_np = cv2.cvtColor(image_np, cv2.COLOR_GRAY2BGR)
        elif image_np.shape[2] == 3:
            image_np = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)

        # Steps 1-4
        processed_bgr = preprocess_image(
            image_np,
            size=self.image_size,
            clahe_clip=self.clahe_clip,
            clahe_grid=self.clahe_grid,
            bg_sigma=self.bg_sigma,
        )

        # Convert back to RGB for torchvision
        processed_rgb = cv2.cvtColor(processed_bgr, cv2.COLOR_BGR2RGB)

        # Steps 5-6 (tensor conversion, normalisation, augmentation)
        return self.tensor_transforms(processed_rgb)

    def __repr__(self) -> str:
        return (
            f"DRPreprocessTransform(size={self.image_size}, "
            f"training={self.is_training})"
        )


# ═══════════════════════════════════════════════════════════════════════════
# 4. Convenience factory functions
# ═══════════════════════════════════════════════════════════════════════════

def get_train_transform() -> DRPreprocessTransform:
    """Return the training transform (with augmentations)."""
    from config import (
        IMAGE_SIZE, CLAHE_CLIP_LIMIT, CLAHE_TILE_GRID_SIZE, BEN_GRAHAM_SIGMA,
    )
    return DRPreprocessTransform(
        image_size=IMAGE_SIZE,
        clahe_clip=CLAHE_CLIP_LIMIT,
        clahe_grid=CLAHE_TILE_GRID_SIZE,
        bg_sigma=BEN_GRAHAM_SIGMA,
        is_training=True,
    )


def get_val_transform() -> DRPreprocessTransform:
    """Return the validation / test / inference transform (no augmentation)."""
    from config import (
        IMAGE_SIZE, CLAHE_CLIP_LIMIT, CLAHE_TILE_GRID_SIZE, BEN_GRAHAM_SIGMA,
    )
    return DRPreprocessTransform(
        image_size=IMAGE_SIZE,
        clahe_clip=CLAHE_CLIP_LIMIT,
        clahe_grid=CLAHE_TILE_GRID_SIZE,
        bg_sigma=BEN_GRAHAM_SIGMA,
        is_training=False,
    )


# ═══════════════════════════════════════════════════════════════════════════
# 5. Single-image inference helper
# ═══════════════════════════════════════════════════════════════════════════

def preprocess_for_inference(image_path: str) -> Tuple[torch.Tensor, np.ndarray]:
    """
    Read an image from disk and return both the model-ready tensor
    and the preprocessed BGR numpy (for Grad-CAM overlay).

    Args:
        image_path: Path to the fundus image.

    Returns:
        (tensor, preprocessed_bgr) — tensor shape (1, 3, 224, 224).
    """
    image_bgr = cv2.imread(str(image_path))
    if image_bgr is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")

    processed_bgr = preprocess_image(image_bgr)
    processed_rgb = cv2.cvtColor(processed_bgr, cv2.COLOR_BGR2RGB)

    transform = get_val_transform()
    tensor = transform.tensor_transforms(processed_rgb)
    return tensor.unsqueeze(0), processed_bgr
