"""
High-accuracy DR training — progressive fine-tuning.
Target: 90 %+ validation & test accuracy.

Strategy
────────
  Phase 1 (5 epochs):  Frozen backbone  →  warm up classifier head
  Phase 2 (25 epochs): Unfrozen backbone →  differential-LR fine-tuning

Key improvements over baseline (71.6 %):
  • Backbone unfreezing with 50× lower LR for backbone vs head
  • WeightedRandomSampler → class-balanced batches
  • Aggressive augmentation (180° rotation, v/h flip, colour jitter, erasing)
  • Mixup regularisation (α = 0.2)
  • Label smoothing (0.1)
  • Gradient clipping (max_norm = 1.0)
  • Cosine-annealing LR scheduler
  • AdamW optimiser (decoupled weight decay)

Usage:
  python train_boost.py        (foreground)
  run_train.bat                (background — logs to training_output.txt)
"""

import os, sys, signal, time, json, random

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Force UTF-8 output (avoids cp1252 UnicodeEncodeError on Windows)
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

# ── Ignore SIGINT during heavy imports (Windows terminal workaround) ─────
_orig_handler = signal.getsignal(signal.SIGINT)
signal.signal(signal.SIGINT, signal.SIG_IGN)

# ──────────────────────────────────────────────────────────────────────────
print("[1/9] Setting seed …")
from utils.seed import set_global_seed
set_global_seed(42)

print("[2/9] Importing modules …")
import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import transforms
from torchvision.datasets import ImageFolder
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    classification_report, confusion_matrix,
)
from tqdm import tqdm
import cv2
from PIL import Image

from config import (
    DATASET_DIR, MODEL_DIR, BEST_MODEL_PATH, CLASS_NAMES, NUM_CLASSES,
    get_device, ensure_dirs,
    IMAGE_SIZE, CLAHE_CLIP_LIMIT, CLAHE_TILE_GRID_SIZE, BEN_GRAHAM_SIGMA,
    IMAGENET_MEAN, IMAGENET_STD, TRAINING_LOGS_PATH, CLASS_INDICES_PATH,
)
from preprocessing.pipeline import preprocess_image
from model.resnet_model import DRModel
from training.evaluate import Evaluator

signal.signal(signal.SIGINT, _orig_handler)
ensure_dirs()

DEVICE = get_device()
BATCH_SIZE = 16
P1_EPOCHS = 5          # Phase 1 — head warmup
P2_EPOCHS = 25         # Phase 2 — fine-tune (with early stopping)
PATIENCE = 10          # early-stopping patience (phase 2)
MIXUP_ALPHA = 0.2
LABEL_SMOOTHING = 0.1

print(f"  Device : {DEVICE}")
print(f"  Phases : P1={P1_EPOCHS} epochs (frozen)  P2={P2_EPOCHS} epochs (unfrozen)")
print(f"  Mixup alpha={MIXUP_ALPHA}  Label-smoothing={LABEL_SMOOTHING}")


# ═════════════════════════════════════════════════════════════════════════
# Enhanced preprocessing transform
# ═════════════════════════════════════════════════════════════════════════
class BoostTransform:
    """Stronger training augmentation for retinal fundus images."""

    def __init__(self, is_training: bool = True):
        _norm = transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)

        if is_training:
            self.tf = transforms.Compose([
                transforms.ToPILImage(),
                transforms.RandomRotation(degrees=180),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.5),
                transforms.ColorJitter(
                    brightness=0.3, contrast=0.3,
                    saturation=0.2, hue=0.05,
                ),
                transforms.RandomAffine(
                    degrees=0, scale=(0.85, 1.15), translate=(0.08, 0.08),
                ),
                transforms.RandomPerspective(distortion_scale=0.15, p=0.3),
                transforms.ToTensor(),
                _norm,
                transforms.RandomErasing(p=0.25, scale=(0.02, 0.12)),
            ])
        else:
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


# ═════════════════════════════════════════════════════════════════════════
# Mixup helper
# ═════════════════════════════════════════════════════════════════════════
def mixup_data(x, y, alpha=0.2):
    """Returns mixed inputs, pairs of targets, and lambda."""
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1.0
    idx = torch.randperm(x.size(0), device=x.device)
    mixed = lam * x + (1 - lam) * x[idx]
    return mixed, y, y[idx], lam


def mixup_criterion(criterion, pred, y_a, y_b, lam):
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)


# ═════════════════════════════════════════════════════════════════════════
# Data loading with weighted sampling
# ═════════════════════════════════════════════════════════════════════════
print("[3/9] Loading dataset with enhanced augmentation …")
train_tf = BoostTransform(is_training=True)
val_tf   = BoostTransform(is_training=False)

train_ds = ImageFolder(str(DATASET_DIR / "train"), transform=train_tf)
val_ds   = ImageFolder(str(DATASET_DIR / "val"),   transform=val_tf)
test_ds  = ImageFolder(str(DATASET_DIR / "test"),  transform=val_tf)

# Weighted random sampler → every batch is roughly class-balanced
targets = train_ds.targets
cls_counts = np.bincount(targets, minlength=NUM_CLASSES).astype(np.float64)
cls_weights = 1.0 / cls_counts
sample_w = torch.tensor([cls_weights[t] for t in targets], dtype=torch.float)
sampler = WeightedRandomSampler(sample_w, num_samples=len(sample_w), replacement=True)

train_loader = DataLoader(
    train_ds, batch_size=BATCH_SIZE, sampler=sampler,
    num_workers=0, pin_memory=True, drop_last=True,
)
val_loader  = DataLoader(val_ds,  batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)
test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)

print(f"  Train={len(train_ds)}  Val={len(val_ds)}  Test={len(test_ds)}")
print(f"  Class counts: {dict(enumerate(cls_counts.astype(int).tolist()))}")

# Save class indices
CLASS_INDICES_PATH.parent.mkdir(parents=True, exist_ok=True)
with open(CLASS_INDICES_PATH, "w") as f:
    json.dump({str(k): v for k, v in CLASS_NAMES.items()}, f, indent=2)


# ═════════════════════════════════════════════════════════════════════════
# Helper: one training + validation cycle
# ═════════════════════════════════════════════════════════════════════════
def train_one_epoch(model, loader, criterion, optimizer, device, use_mixup=False):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for images, labels in tqdm(loader, leave=False, ncols=100):
        images, labels = images.to(device), labels.to(device)

        if use_mixup and MIXUP_ALPHA > 0:
            images, y_a, y_b, lam = mixup_data(images, labels, MIXUP_ALPHA)
            outputs = model(images)
            loss = mixup_criterion(criterion, outputs, y_a, y_b, lam)
            # Accuracy on original labels (approximate with lambda)
            _, preds = outputs.max(1)
            correct += (lam * preds.eq(y_a).sum().item()
                        + (1 - lam) * preds.eq(y_b).sum().item())
        else:
            outputs = model(images)
            loss = criterion(outputs, labels)
            _, preds = outputs.max(1)
            correct += preds.eq(labels).sum().item()

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item() * images.size(0)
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
    f1  = f1_score(labels_all, preds_all, average="weighted", zero_division=0)
    return total_loss / n, acc, f1, np.array(preds_all), np.array(labels_all)


# ═════════════════════════════════════════════════════════════════════════
#  PHASE 1 — Head warmup (frozen backbone)
# ═════════════════════════════════════════════════════════════════════════
print(f"\n[4/9] PHASE 1  —  classifier warmup  ({P1_EPOCHS} epochs, backbone frozen)")
model = DRModel(
    num_classes=NUM_CLASSES, feature_dim=2048, hidden_dim=512,
    dropout_rate=0.4, freeze_backbone=True, pretrained=True,
).to(DEVICE)

criterion = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)
opt_p1 = AdamW(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=1e-3, weight_decay=1e-4,
)

best_val_loss = float("inf")
training_logs = []

for ep in range(1, P1_EPOCHS + 1):
    t0 = time.time()
    tr_loss, tr_acc = train_one_epoch(
        model, train_loader, criterion, opt_p1, DEVICE, use_mixup=False,
    )
    vl_loss, vl_acc, vl_f1, vl_preds, vl_labels = validate(
        model, val_loader, criterion, DEVICE,
    )
    elapsed = time.time() - t0

    log = {
        "epoch": ep, "phase": 1,
        "train_loss": round(tr_loss, 5), "train_acc": round(tr_acc, 4),
        "val_loss": round(vl_loss, 5), "val_acc": round(vl_acc, 4),
        "val_f1": round(vl_f1, 4), "time_s": round(elapsed, 1),
    }
    training_logs.append(log)

    tag = ""
    if vl_loss < best_val_loss:
        best_val_loss = vl_loss
        torch.save({
            "epoch": ep, "model_state_dict": model.state_dict(),
            "val_loss": vl_loss, "val_acc": vl_acc, "val_f1": vl_f1,
        }, str(BEST_MODEL_PATH))
        tag = "  *best*"

    print(
        f"  P1 {ep}/{P1_EPOCHS}  "
        f"train_loss={tr_loss:.4f}  train_acc={tr_acc:.4f}  "
        f"val_loss={vl_loss:.4f}  val_acc={vl_acc:.4f}  "
        f"val_f1={vl_f1:.4f}  ({elapsed:.0f}s){tag}"
    )


# ═════════════════════════════════════════════════════════════════════════
#  PHASE 2 — Full fine-tuning (unfrozen backbone, differential LR)
# ═════════════════════════════════════════════════════════════════════════
print(f"\n[5/9] PHASE 2  —  full fine-tuning  ({P2_EPOCHS} epochs, backbone unfrozen)")
model.unfreeze_backbone()

n_total  = sum(p.numel() for p in model.parameters())
n_train  = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"  Trainable params: {n_train:,} / {n_total:,}")

# Differential LR: backbone 50× lower than head
opt_p2 = AdamW([
    {"params": model.backbone.parameters(), "lr": 1e-5,  "weight_decay": 1e-4},
    {"params": model.classifier.parameters(), "lr": 5e-4, "weight_decay": 1e-4},
])
scheduler = CosineAnnealingLR(opt_p2, T_max=P2_EPOCHS, eta_min=1e-7)

epochs_no_improve = 0

for ep in range(1, P2_EPOCHS + 1):
    global_ep = ep + P1_EPOCHS
    t0 = time.time()

    tr_loss, tr_acc = train_one_epoch(
        model, train_loader, criterion, opt_p2, DEVICE, use_mixup=True,
    )
    vl_loss, vl_acc, vl_f1, vl_preds, vl_labels = validate(
        model, val_loader, criterion, DEVICE,
    )
    scheduler.step()
    elapsed = time.time() - t0

    lr_bb   = opt_p2.param_groups[0]["lr"]
    lr_head = opt_p2.param_groups[1]["lr"]

    log = {
        "epoch": global_ep, "phase": 2,
        "train_loss": round(tr_loss, 5), "train_acc": round(tr_acc, 4),
        "val_loss": round(vl_loss, 5), "val_acc": round(vl_acc, 4),
        "val_f1": round(vl_f1, 4), "time_s": round(elapsed, 1),
        "lr_backbone": lr_bb, "lr_head": lr_head,
    }
    training_logs.append(log)

    tag = ""
    if vl_loss < best_val_loss:
        best_val_loss = vl_loss
        epochs_no_improve = 0
        torch.save({
            "epoch": global_ep, "model_state_dict": model.state_dict(),
            "optimizer_state_dict": opt_p2.state_dict(),
            "val_loss": vl_loss, "val_acc": vl_acc, "val_f1": vl_f1,
        }, str(BEST_MODEL_PATH))
        tag = "  *best*"
    else:
        epochs_no_improve += 1

    print(
        f"  P2 {ep}/{P2_EPOCHS}  "
        f"train_loss={tr_loss:.4f}  train_acc={tr_acc:.4f}  "
        f"val_loss={vl_loss:.4f}  val_acc={vl_acc:.4f}  "
        f"val_f1={vl_f1:.4f}  lr_bb={lr_bb:.1e}  ({elapsed:.0f}s){tag}"
    )

    if epochs_no_improve >= PATIENCE:
        print(f"  Early stopping at P2 epoch {ep} (patience={PATIENCE})")
        break

# Save training logs
with open(str(TRAINING_LOGS_PATH), "w", encoding="utf-8") as f:
    json.dump(training_logs, f, indent=2)
print(f"  Training logs saved -> {TRAINING_LOGS_PATH}")


# ═════════════════════════════════════════════════════════════════════════
#  EVALUATION on test set
# ═════════════════════════════════════════════════════════════════════════
print("\n[6/9] Loading best model & evaluating on test set …")
best_model = DRModel(num_classes=NUM_CLASSES, freeze_backbone=False)
ckpt = torch.load(str(BEST_MODEL_PATH), map_location=DEVICE, weights_only=False)
best_model.load_state_dict(ckpt["model_state_dict"])
best_model.to(DEVICE).eval()

evaluator = Evaluator(best_model, test_loader)
metrics = evaluator.evaluate()
evaluator.plot_confusion_matrix()

print(f"\n  ──── Test Results ────")
print(f"  Accuracy  : {metrics['accuracy']:.4f}")
print(f"  Precision : {metrics['precision']:.4f}")
print(f"  Recall    : {metrics['recall']:.4f}")
print(f"  F1 (wt)   : {metrics['f1']:.4f}")


# ═════════════════════════════════════════════════════════════════════════
#  Validation-set evaluation (for the 90 %+ check)
# ═════════════════════════════════════════════════════════════════════════
print("\n[7/9] Evaluating on validation set …")
val_evaluator = Evaluator(best_model, val_loader)
val_metrics = val_evaluator.evaluate()

print(f"\n  ──── Validation Results ────")
print(f"  Accuracy  : {val_metrics['accuracy']:.4f}")
print(f"  Precision : {val_metrics['precision']:.4f}")
print(f"  Recall    : {val_metrics['recall']:.4f}")
print(f"  F1 (wt)   : {val_metrics['f1']:.4f}")


# ═════════════════════════════════════════════════════════════════════════
#  Training curves + overfitting check
# ═════════════════════════════════════════════════════════════════════════
print("\n[8/9] Plotting training curves …")
Evaluator.plot_training_curves(training_logs)
Evaluator.detect_overfitting(training_logs)


# ═════════════════════════════════════════════════════════════════════════
#  Grad-CAM on 3 random test images
# ═════════════════════════════════════════════════════════════════════════
print("\n[9/9] Grad-CAM validation …")
try:
    from model.gradcam import validate_gradcam

    test_dir = DATASET_DIR / "test"
    all_imgs = (
        list(test_dir.rglob("*.png"))
        + list(test_dir.rglob("*.jpg"))
        + list(test_dir.rglob("*.jpeg"))
    )
    if len(all_imgs) >= 3:
        sample = random.sample(all_imgs, 3)
        validate_gradcam(best_model, [str(p) for p in sample], device=DEVICE)
except Exception as exc:
    print(f"  Grad-CAM skipped: {exc}")


# ═════════════════════════════════════════════════════════════════════════
#  Summary
# ═════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("  TRAINING COMPLETE")
print("=" * 60)
print(f"  Best val_loss   : {best_val_loss:.4f}")
print(f"  Val  accuracy   : {val_metrics['accuracy']:.4f}  (target >= 0.90)")
print(f"  Test accuracy   : {metrics['accuracy']:.4f}  (target >= 0.90)")
print(f"  Test F1 (wt)    : {metrics['f1']:.4f}")
print(f"  Artifacts dir   : {MODEL_DIR}")
print("=" * 60)

if val_metrics["accuracy"] >= 0.90 and metrics["accuracy"] >= 0.90:
    print("  >>> TARGET ACHIEVED: 90%+ on both val and test! <<<")
elif val_metrics["accuracy"] >= 0.85 and metrics["accuracy"] >= 0.85:
    print("  >>> STRONG RESULT: 85%+ on both val and test. <<<")
else:
    print("  >>> Accuracy below target. Consider more epochs or larger model. <<<")

print("\n=== Pipeline complete ===")
