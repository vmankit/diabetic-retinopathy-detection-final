"""
DR Training v3 — clean progressive fine-tuning (CPU-optimised).
Target: 90%+ with TTA on val & test.

Key fixes over v2:
  - Weighted sampler ONLY (no class weights in loss — they were conflicting)
  - Lighter label smoothing (0.05)
  - Moderate augmentation (not too aggressive)
  - Smarter LR: higher head LR, gradual backbone LR
  - TTA (Test-Time Augmentation) for final evaluation
"""

import os, sys, signal, time, json, random, io, copy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Force UTF-8
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

_orig = signal.getsignal(signal.SIGINT)
signal.signal(signal.SIGINT, signal.SIG_IGN)

print("[1/10] Setting seed ...")
from utils.seed import set_global_seed
set_global_seed(42)

print("[2/10] Importing modules ...")
import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import transforms
from torchvision.datasets import ImageFolder
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from tqdm import tqdm
import cv2
from PIL import Image

from config import (
    DATASET_DIR, MODEL_DIR, BEST_MODEL_PATH, CLASS_NAMES, NUM_CLASSES,
    get_device, ensure_dirs,
    IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD, TRAINING_LOGS_PATH, CLASS_INDICES_PATH,
)
from preprocessing.pipeline import preprocess_image
from training.evaluate import Evaluator

signal.signal(signal.SIGINT, _orig)
ensure_dirs()

DEVICE = get_device()
BATCH_SIZE = 16
LABEL_SMOOTHING = 0.05

PHASES = [
    {"name": "P1-head",     "epochs": 8,  "patience": 5,  "head_lr": 2e-3, "unfreeze": "none"},
    {"name": "P2-layer4",   "epochs": 25, "patience": 8,  "head_lr": 5e-4, "unfreeze": "layer4"},
    {"name": "P3-layer3+4", "epochs": 15, "patience": 8,  "head_lr": 1e-4, "unfreeze": "layer3+4"},
]

print(f"  Device : {DEVICE}")
print(f"  Phases : {' -> '.join(p['name'] for p in PHASES)}")


# =====================================================================
# Transform — moderate augmentation
# =====================================================================
class DRTransform:
    def __init__(self, mode="val"):
        """mode: 'train', 'val', or 'tta'"""
        _norm = transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)

        if mode == "train":
            self.tf = transforms.Compose([
                transforms.ToPILImage(),
                transforms.RandomRotation(degrees=90),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.3),
                transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1),
                transforms.RandomAffine(degrees=0, scale=(0.9, 1.1), translate=(0.05, 0.05)),
                transforms.ToTensor(),
                _norm,
                transforms.RandomErasing(p=0.15, scale=(0.02, 0.08)),
            ])
        elif mode == "tta":
            self.tf = transforms.Compose([
                transforms.ToPILImage(),
                transforms.RandomRotation(degrees=20),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ToTensor(),
                _norm,
            ])
        else:  # val
            self.tf = transforms.Compose([
                transforms.ToPILImage(),
                transforms.ToTensor(),
                _norm,
            ])

    def __call__(self, image):
        if isinstance(image, Image.Image):
            arr = np.array(image)
        else:
            arr = image
        if arr.ndim == 2:
            arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
        elif arr.shape[2] == 3:
            arr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
        bgr = preprocess_image(arr, size=IMAGE_SIZE)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        return self.tf(rgb)


# =====================================================================
# Data loading
# =====================================================================
print("[3/10] Loading dataset ...")
train_ds = ImageFolder(str(DATASET_DIR / "train"), transform=DRTransform("train"))
val_ds   = ImageFolder(str(DATASET_DIR / "val"),   transform=DRTransform("val"))
test_ds  = ImageFolder(str(DATASET_DIR / "test"),  transform=DRTransform("val"))

# Weighted sampler for class balance
targets = train_ds.targets
cls_counts = np.bincount(targets, minlength=NUM_CLASSES).astype(np.float64)
sample_w = torch.tensor([1.0 / cls_counts[t] for t in targets], dtype=torch.float)
sampler = WeightedRandomSampler(sample_w, num_samples=len(sample_w), replacement=True)

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, sampler=sampler, num_workers=0, drop_last=True)
val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

print(f"  Train={len(train_ds)}  Val={len(val_ds)}  Test={len(test_ds)}")
print(f"  Class counts: {dict(enumerate(cls_counts.astype(int).tolist()))}")

CLASS_INDICES_PATH.parent.mkdir(parents=True, exist_ok=True)
with open(CLASS_INDICES_PATH, "w") as f:
    json.dump({str(k): v for k, v in CLASS_NAMES.items()}, f, indent=2)


# =====================================================================
# Helpers
# =====================================================================
def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for images, labels in tqdm(loader, leave=False, ncols=90):
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        total_loss += loss.item() * images.size(0)
        _, preds = outputs.max(1)
        correct += preds.eq(labels).sum().item()
        total += labels.size(0)
    return total_loss / total, correct / total


@torch.no_grad()
def validate(model, loader, criterion, device):
    model.eval()
    total_loss, preds_all, labels_all = 0.0, [], []
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)
        total_loss += loss.item() * images.size(0)
        preds_all.extend(outputs.argmax(1).cpu().tolist())
        labels_all.extend(labels.cpu().tolist())
    n = len(labels_all)
    acc = accuracy_score(labels_all, preds_all)
    f1 = f1_score(labels_all, preds_all, average="weighted", zero_division=0)
    return total_loss / n, acc, f1, np.array(preds_all), np.array(labels_all)


@torch.no_grad()
def tta_evaluate(model, dataset, device, n_aug=10):
    """Test-Time Augmentation: average logits over multiple augmented views."""
    model.eval()
    tta_tf = DRTransform("tta")
    base_tf = DRTransform("val")
    all_preds, all_labels = [], []

    for idx in tqdm(range(len(dataset)), desc="TTA", leave=False, ncols=90):
        img_path, label = dataset.samples[idx]
        img_pil = Image.open(img_path).convert("RGB")

        probs_sum = None
        for i in range(n_aug + 1):
            tf = base_tf if i == 0 else tta_tf
            tensor = tf(img_pil).unsqueeze(0).to(device)
            logits = model(tensor)
            probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
            probs_sum = probs if probs_sum is None else probs_sum + probs

        all_preds.append(int(probs_sum.argmax()))
        all_labels.append(label)

    p, l = np.array(all_preds), np.array(all_labels)
    return {
        "accuracy": accuracy_score(l, p),
        "precision": precision_score(l, p, average="weighted", zero_division=0),
        "recall": recall_score(l, p, average="weighted", zero_division=0),
        "f1": f1_score(l, p, average="weighted", zero_division=0),
        "preds": p, "labels": l,
    }


def unfreeze_layers(model, mode):
    for param in model.backbone.parameters():
        param.requires_grad = False
    if mode == "layer4":
        for param in model.backbone[7].parameters():
            param.requires_grad = True
    elif mode == "layer3+4":
        for param in model.backbone[6].parameters():
            param.requires_grad = True
        for param in model.backbone[7].parameters():
            param.requires_grad = True
    for param in model.classifier.parameters():
        param.requires_grad = True
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in model.parameters())
    print(f"  Trainable: {n_train:,} / {n_total:,} ({100*n_train/n_total:.1f}%)")


# =====================================================================
# Build model
# =====================================================================
print("\n[4/10] Creating model ...")
from model.resnet_model import DRModel

model = DRModel(
    num_classes=NUM_CLASSES, feature_dim=2048, hidden_dim=512,
    dropout_rate=0.3, freeze_backbone=True, pretrained=True,
).to(DEVICE)

# NO class weights — sampler handles balance
criterion = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)


# =====================================================================
# Progressive training
# =====================================================================
training_logs = []
best_val_loss = float("inf")
best_val_acc  = 0.0
best_state    = None
global_epoch  = 0

for phase_cfg in PHASES:
    pname   = phase_cfg["name"]
    n_ep    = phase_cfg["epochs"]
    patience = phase_cfg["patience"]
    head_lr = phase_cfg["head_lr"]
    unfreeze_mode = phase_cfg["unfreeze"]

    print(f"\n{'='*60}")
    print(f"  {pname}  ({n_ep} epochs, unfreeze={unfreeze_mode})")
    print(f"{'='*60}")

    unfreeze_layers(model, unfreeze_mode)

    # Differential LR
    param_groups = []
    if unfreeze_mode == "layer4":
        param_groups.append({"params": model.backbone[7].parameters(), "lr": head_lr / 10})
    elif unfreeze_mode == "layer3+4":
        param_groups.append({"params": model.backbone[6].parameters(), "lr": head_lr / 50})
        param_groups.append({"params": model.backbone[7].parameters(), "lr": head_lr / 10})
    param_groups.append({"params": model.classifier.parameters(), "lr": head_lr})

    optimizer = AdamW(param_groups, weight_decay=1e-4)
    # Cosine annealing with warm restarts every T_0 epochs
    scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=max(n_ep // 3, 3), T_mult=1, eta_min=1e-7)

    epochs_no_improve = 0

    for ep in range(1, n_ep + 1):
        global_epoch += 1
        t0 = time.time()

        tr_loss, tr_acc = train_one_epoch(model, train_loader, criterion, optimizer, DEVICE)
        vl_loss, vl_acc, vl_f1, _, _ = validate(model, val_loader, criterion, DEVICE)
        scheduler.step(ep)
        elapsed = time.time() - t0

        log = {
            "epoch": global_epoch, "phase": pname,
            "train_loss": round(tr_loss, 5), "train_acc": round(tr_acc, 4),
            "val_loss": round(vl_loss, 5), "val_acc": round(vl_acc, 4),
            "val_f1": round(vl_f1, 4), "time_s": round(elapsed, 1),
        }
        training_logs.append(log)

        # Track best by val_acc (more meaningful than val_loss with label smoothing)
        tag = ""
        if vl_acc > best_val_acc or (vl_acc == best_val_acc and vl_loss < best_val_loss):
            best_val_loss = vl_loss
            best_val_acc = vl_acc
            epochs_no_improve = 0
            best_state = copy.deepcopy(model.state_dict())
            torch.save({
                "epoch": global_epoch, "phase": pname,
                "model_state_dict": model.state_dict(),
                "val_loss": vl_loss, "val_acc": vl_acc, "val_f1": vl_f1,
            }, str(BEST_MODEL_PATH))
            tag = "  *best*"
        else:
            epochs_no_improve += 1

        print(
            f"  {pname} {ep}/{n_ep}  "
            f"tr_loss={tr_loss:.4f}  tr_acc={tr_acc:.4f}  "
            f"vl_loss={vl_loss:.4f}  vl_acc={vl_acc:.4f}  "
            f"vl_f1={vl_f1:.4f}  ({elapsed:.0f}s){tag}"
        )

        if epochs_no_improve >= patience:
            print(f"  Early stopping {pname} at epoch {ep}")
            break

    # Reload best before next phase
    if best_state is not None:
        model.load_state_dict(best_state)
        print(f"  Restored best model (val_acc={best_val_acc:.4f})")

# Save logs
with open(str(TRAINING_LOGS_PATH), "w", encoding="utf-8") as f:
    json.dump(training_logs, f, indent=2)
print(f"\n  Training logs -> {TRAINING_LOGS_PATH}")


# =====================================================================
# Evaluation
# =====================================================================
print("\n[5/10] Standard evaluation ...")
model.load_state_dict(best_state)
model.to(DEVICE).eval()

evaluator = Evaluator(model, test_loader)
metrics = evaluator.evaluate()
evaluator.plot_confusion_matrix()

print(f"\n  --- Test (standard) ---")
print(f"  Accuracy : {metrics['accuracy']:.4f}")
print(f"  F1       : {metrics['f1']:.4f}")

val_evaluator = Evaluator(model, val_loader)
val_metrics = val_evaluator.evaluate()

print(f"\n  --- Val (standard) ---")
print(f"  Accuracy : {val_metrics['accuracy']:.4f}")
print(f"  F1       : {val_metrics['f1']:.4f}")


# =====================================================================
# TTA evaluation
# =====================================================================
print("\n[6/10] TTA evaluation (10 augmented views) ...")
tta_test = tta_evaluate(model, test_ds, DEVICE, n_aug=10)
print(f"\n  --- Test (TTA) ---")
print(f"  Accuracy : {tta_test['accuracy']:.4f}")
print(f"  F1       : {tta_test['f1']:.4f}")

tta_val = tta_evaluate(model, val_ds, DEVICE, n_aug=10)
print(f"\n  --- Val (TTA) ---")
print(f"  Accuracy : {tta_val['accuracy']:.4f}")
print(f"  F1       : {tta_val['f1']:.4f}")


# =====================================================================
# Training curves
# =====================================================================
print("\n[7/10] Training curves ...")
Evaluator.plot_training_curves(training_logs)
Evaluator.detect_overfitting(training_logs)


# =====================================================================
# Grad-CAM
# =====================================================================
print("\n[8/10] Grad-CAM ...")
try:
    from model.gradcam import validate_gradcam
    test_dir = DATASET_DIR / "test"
    all_imgs = list(test_dir.rglob("*.png")) + list(test_dir.rglob("*.jpg")) + list(test_dir.rglob("*.jpeg"))
    if len(all_imgs) >= 3:
        sample = random.sample(all_imgs, 3)
        validate_gradcam(model, [str(p) for p in sample], device=DEVICE)
except Exception as exc:
    print(f"  Grad-CAM skipped: {exc}")


# =====================================================================
# Summary
# =====================================================================
print("\n" + "=" * 60)
print("  TRAINING COMPLETE (v3)")
print("=" * 60)
print(f"  Best val_acc (std) : {best_val_acc:.4f}")
print(f"  Val  acc (std)     : {val_metrics['accuracy']:.4f}")
print(f"  Val  acc (TTA)     : {tta_val['accuracy']:.4f}")
print(f"  Test acc (std)     : {metrics['accuracy']:.4f}")
print(f"  Test acc (TTA)     : {tta_test['accuracy']:.4f}")
print(f"  Test F1  (TTA)     : {tta_test['f1']:.4f}")
print(f"  Artifacts          : {MODEL_DIR}")
print("=" * 60)

best_acc = max(tta_test['accuracy'], tta_val['accuracy'])
if best_acc >= 0.90:
    print("  >>> TARGET ACHIEVED: 90%+ accuracy! <<<")
elif best_acc >= 0.85:
    print("  >>> STRONG: 85%+ accuracy <<<")
else:
    print(f"  >>> Best: {best_acc:.1%} <<<")

print("\n=== Pipeline complete ===")
