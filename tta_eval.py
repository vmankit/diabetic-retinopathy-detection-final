"""
Test-Time Augmentation (TTA) — boost accuracy without retraining.
Apply N augmented versions of each image at inference and average predictions.
"""
import os, sys, io, time, json, random
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

from utils.seed import set_global_seed; set_global_seed(42)

import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.datasets import ImageFolder
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from tqdm import tqdm
import cv2; from PIL import Image

from config import (DATASET_DIR, BEST_MODEL_PATH, CLASS_NAMES,
    NUM_CLASSES, get_device, IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD)
from preprocessing.pipeline import preprocess_image
from model.resnet_model import DRModel

DEVICE = get_device(); BS = 16

# ── Base transform (no augmentation) ──
class BaseTransform:
    def __init__(self):
        self.tf = transforms.Compose([
            transforms.ToPILImage(),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])
    def __call__(self, img):
        a = np.array(img) if isinstance(img, Image.Image) else img
        if a.ndim==2: a = cv2.cvtColor(a, cv2.COLOR_GRAY2BGR)
        elif a.shape[2]==3: a = cv2.cvtColor(a, cv2.COLOR_RGB2BGR)
        return self.tf(cv2.cvtColor(preprocess_image(a, size=IMAGE_SIZE), cv2.COLOR_BGR2RGB))

# ── TTA transforms (various augmentations) ──
class TTATransform:
    def __init__(self, tta_type="none"):
        self.tta_type = tta_type
        _n = transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)

        if tta_type == "none":
            self.tf = transforms.Compose([transforms.ToPILImage(), transforms.ToTensor(), _n])
        elif tta_type == "hflip":
            self.tf = transforms.Compose([transforms.ToPILImage(), transforms.RandomHorizontalFlip(p=1.0), transforms.ToTensor(), _n])
        elif tta_type == "vflip":
            self.tf = transforms.Compose([transforms.ToPILImage(), transforms.RandomVerticalFlip(p=1.0), transforms.ToTensor(), _n])
        elif tta_type == "rot90":
            self.tf = transforms.Compose([transforms.ToPILImage(), transforms.RandomRotation((90,90)), transforms.ToTensor(), _n])
        elif tta_type == "rot180":
            self.tf = transforms.Compose([transforms.ToPILImage(), transforms.RandomRotation((180,180)), transforms.ToTensor(), _n])
        elif tta_type == "rot270":
            self.tf = transforms.Compose([transforms.ToPILImage(), transforms.RandomRotation((270,270)), transforms.ToTensor(), _n])
        elif tta_type == "hflip_rot90":
            self.tf = transforms.Compose([transforms.ToPILImage(), transforms.RandomHorizontalFlip(p=1.0), transforms.RandomRotation((90,90)), transforms.ToTensor(), _n])
        elif tta_type == "bright_up":
            self.tf = transforms.Compose([transforms.ToPILImage(), transforms.ColorJitter(brightness=(1.15,1.15)), transforms.ToTensor(), _n])
        elif tta_type == "bright_dn":
            self.tf = transforms.Compose([transforms.ToPILImage(), transforms.ColorJitter(brightness=(0.85,0.85)), transforms.ToTensor(), _n])
        elif tta_type == "center_crop":
            self.tf = transforms.Compose([transforms.ToPILImage(), transforms.CenterCrop(200), transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)), transforms.ToTensor(), _n])

    def __call__(self, img):
        a = np.array(img) if isinstance(img, Image.Image) else img
        if a.ndim==2: a = cv2.cvtColor(a, cv2.COLOR_GRAY2BGR)
        elif a.shape[2]==3: a = cv2.cvtColor(a, cv2.COLOR_RGB2BGR)
        return self.tf(cv2.cvtColor(preprocess_image(a, size=IMAGE_SIZE), cv2.COLOR_BGR2RGB))


TTA_TYPES = ["none", "hflip", "vflip", "rot90", "rot180", "rot270",
             "hflip_rot90", "bright_up", "bright_dn", "center_crop"]

print(f"Loading model from {BEST_MODEL_PATH} ...")
model = DRModel(num_classes=NUM_CLASSES, hidden_dim=512, dropout_rate=0.3,
                freeze_backbone=True, pretrained=True).to(DEVICE)
ckpt = torch.load(str(BEST_MODEL_PATH), map_location=DEVICE, weights_only=False)
model.load_state_dict(ckpt["model_state_dict"])
model.eval()
print(f"  Loaded: epoch={ckpt.get('epoch','?')} val_acc={ckpt.get('val_acc','?'):.4f}")

# ── Evaluate with TTA ──
def evaluate_tta(split_name, split_dir, n_tta=10):
    print(f"\n=== {split_name} Evaluation with {n_tta}-fold TTA ===")

    # Get all sample paths and labels
    base_ds = ImageFolder(str(split_dir))
    paths = [s[0] for s in base_ds.samples]
    labels = [s[1] for s in base_ds.samples]
    n = len(labels)
    print(f"  {n} samples")

    # Accumulate softmax probabilities across TTA variants
    all_probs = np.zeros((n, NUM_CLASSES), dtype=np.float64)

    for tta_i, tta_type in enumerate(TTA_TYPES[:n_tta]):
        tf = TTATransform(tta_type)
        ds = ImageFolder(str(split_dir), transform=tf)
        ld = DataLoader(ds, BS, shuffle=False, num_workers=0)

        probs = []
        with torch.no_grad():
            for x, _ in ld:
                x = x.to(DEVICE)
                logits = model(x)
                probs.append(F.softmax(logits, dim=1).cpu().numpy())
        probs = np.concatenate(probs, axis=0)
        all_probs += probs
        preds = np.argmax(all_probs, axis=1)
        acc = accuracy_score(labels, preds)
        f1 = f1_score(labels, preds, average="weighted", zero_division=0)
        print(f"  TTA {tta_i+1}/{n_tta} ({tta_type:15s}) cumulative acc={acc:.4f} f1={f1:.4f}")

    # Final predictions
    final_preds = np.argmax(all_probs, axis=1)
    final_acc = accuracy_score(labels, final_preds)
    final_f1 = f1_score(labels, final_preds, average="weighted", zero_division=0)

    print(f"\n  {split_name} FINAL (TTA-{n_tta}): acc={final_acc:.4f} f1={final_f1:.4f}")
    print(f"\n  Per-class report:")
    print(classification_report(labels, final_preds, target_names=CLASS_NAMES, zero_division=0))

    return final_acc, final_f1

# ── Run ──
t0 = time.time()
test_acc, test_f1 = evaluate_tta("Test", DATASET_DIR/"test", n_tta=10)
val_acc, val_f1   = evaluate_tta("Val",  DATASET_DIR/"val",  n_tta=10)
dt = time.time() - t0

print("\n" + "="*55)
print(f"  Val  (TTA-10): acc={val_acc:.4f}  f1={val_f1:.4f}")
print(f"  Test (TTA-10): acc={test_acc:.4f}  f1={test_f1:.4f}")
print(f"  Time: {dt:.0f}s")
b = max(val_acc, test_acc)
if b >= 0.90: print("  >>> 90%+ ACHIEVED <<<")
elif b >= 0.85: print("  >>> 85%+ achieved <<<")
elif b >= 0.80: print("  >>> 80%+ achieved <<<")
print("="*55)
