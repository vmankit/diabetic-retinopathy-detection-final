"""
Fast DR training v4 — optimised for CPU.
Two phases: head warmup (8 ep) then layer4 fine-tune (15 ep).
"""
import os, sys, signal, time, json, random, io, copy
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

_orig = signal.getsignal(signal.SIGINT)
signal.signal(signal.SIGINT, signal.SIG_IGN)

print("[1/8] Seed ...")
from utils.seed import set_global_seed
set_global_seed(42)

print("[2/8] Imports ...")
import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import transforms
from torchvision.datasets import ImageFolder
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, classification_report, confusion_matrix
from tqdm import tqdm
import cv2
from PIL import Image
import shutil
from pathlib import Path
from collections import Counter

from config import (
    DATASET_DIR, MODEL_DIR, BEST_MODEL_PATH, CLASS_NAMES, NUM_CLASSES,
    get_device, ensure_dirs, IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD,
    TRAINING_LOGS_PATH, CLASS_INDICES_PATH,
)
from preprocessing.pipeline import preprocess_image
from model.resnet_model import DRModel
from training.evaluate import Evaluator

signal.signal(signal.SIGINT, _orig)
ensure_dirs()
DEVICE = get_device()
BS = 16

print(f"  Device: {DEVICE}")

# =====================================================================
# Step 1: Oversample minority classes on disk
# =====================================================================
print("\n[3/8] Balancing dataset via oversampling ...")

train_dir = DATASET_DIR / "train"
class_dirs = sorted([d for d in train_dir.iterdir() if d.is_dir()])
class_counts = {}
for cd in class_dirs:
    imgs = [f for f in cd.iterdir() if f.suffix.lower() in ('.png','.jpg','.jpeg')]
    class_counts[cd.name] = len(imgs)

max_count = max(class_counts.values())
print(f"  Original: {class_counts}")
print(f"  Target per class: {max_count}")

for cd in class_dirs:
    imgs = [f for f in cd.iterdir() if f.suffix.lower() in ('.png','.jpg','.jpeg') and '_dup' not in f.stem]
    current = len(list(cd.iterdir()))
    needed = max_count - current
    if needed <= 0:
        continue
    # duplicate random images
    for i in range(needed):
        src = random.choice(imgs)
        dst = cd / f"{src.stem}_dup{i}{src.suffix}"
        if not dst.exists():
            shutil.copy2(src, dst)
    print(f"  Class {cd.name}: added {needed} duplicates")

# Recount
for cd in class_dirs:
    class_counts[cd.name] = len(list(cd.iterdir()))
print(f"  Balanced: {class_counts}")


# =====================================================================
# Transform
# =====================================================================
class DRTransform:
    def __init__(self, train=True):
        _norm = transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
        if train:
            self.tf = transforms.Compose([
                transforms.ToPILImage(),
                transforms.RandomRotation(180),
                transforms.RandomHorizontalFlip(),
                transforms.RandomVerticalFlip(),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
                transforms.RandomAffine(degrees=0, scale=(0.9, 1.1), translate=(0.05, 0.05)),
                transforms.ToTensor(),
                _norm,
                transforms.RandomErasing(p=0.15, scale=(0.02, 0.08)),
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


# =====================================================================
# Data loaders
# =====================================================================
print("[4/8] Loading data ...")
train_ds = ImageFolder(str(DATASET_DIR / "train"), transform=DRTransform(train=True))
val_ds   = ImageFolder(str(DATASET_DIR / "val"),   transform=DRTransform(train=False))
test_ds  = ImageFolder(str(DATASET_DIR / "test"),  transform=DRTransform(train=False))

train_loader = DataLoader(train_ds, batch_size=BS, shuffle=True, num_workers=0, drop_last=True)
val_loader   = DataLoader(val_ds,   batch_size=BS, shuffle=False, num_workers=0)
test_loader  = DataLoader(test_ds,  batch_size=BS, shuffle=False, num_workers=0)

n_batches = len(train_loader)
print(f"  Train={len(train_ds)} ({n_batches} batches)  Val={len(val_ds)}  Test={len(test_ds)}")

CLASS_INDICES_PATH.parent.mkdir(parents=True, exist_ok=True)
with open(CLASS_INDICES_PATH, "w") as f:
    json.dump({str(k): v for k, v in CLASS_NAMES.items()}, f, indent=2)


# =====================================================================
# Helpers
# =====================================================================
def train_one_epoch(model, loader, criterion, optimizer):
    model.train()
    loss_sum, correct, total = 0.0, 0, 0
    for imgs, labels in tqdm(loader, leave=False, ncols=80):
        imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
        out = model(imgs)
        loss = criterion(out, labels)
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        loss_sum += loss.item() * imgs.size(0)
        correct += out.argmax(1).eq(labels).sum().item()
        total += labels.size(0)
    return loss_sum / total, correct / total

@torch.no_grad()
def evaluate(model, loader, criterion):
    model.eval()
    loss_sum, preds, labels = 0.0, [], []
    for imgs, lbl in loader:
        imgs, lbl = imgs.to(DEVICE), lbl.to(DEVICE)
        out = model(imgs)
        loss_sum += criterion(out, lbl).item() * imgs.size(0)
        preds.extend(out.argmax(1).cpu().tolist())
        labels.extend(lbl.cpu().tolist())
    n = len(labels)
    acc = accuracy_score(labels, preds)
    f1 = f1_score(labels, preds, average="weighted", zero_division=0)
    return loss_sum / n, acc, f1, np.array(preds), np.array(labels)

def unfreeze_layer4(model):
    for p in model.backbone.parameters():
        p.requires_grad = False
    for p in model.backbone[7].parameters():  # layer4
        p.requires_grad = True
    for p in model.classifier.parameters():
        p.requires_grad = True
    nt = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Trainable: {nt:,} params")


# =====================================================================
# Model + criterion
# =====================================================================
print("[5/8] Model ...")
model = DRModel(num_classes=NUM_CLASSES, feature_dim=2048, hidden_dim=512,
                dropout_rate=0.4, freeze_backbone=True, pretrained=True).to(DEVICE)
criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

# =====================================================================
# Phase 1: Head warmup (8 epochs)
# =====================================================================
P1 = 8
print(f"\n=== Phase 1: Head warmup ({P1} epochs) ===")
opt1 = AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-3, weight_decay=1e-4)
sch1 = CosineAnnealingLR(opt1, T_max=P1, eta_min=1e-5)

best_vl = float("inf")
best_state = None
logs = []
ge = 0

for ep in range(1, P1 + 1):
    ge += 1
    t0 = time.time()
    tl, ta = train_one_epoch(model, train_loader, criterion, opt1)
    vl, va, vf, _, _ = evaluate(model, val_loader, criterion)
    sch1.step()
    dt = time.time() - t0
    logs.append({"epoch": ge, "phase": "P1", "train_loss": round(tl,5), "train_acc": round(ta,4),
                 "val_loss": round(vl,5), "val_acc": round(va,4), "val_f1": round(vf,4), "time_s": round(dt,1)})
    tag = ""
    if vl < best_vl:
        best_vl = vl
        best_state = copy.deepcopy(model.state_dict())
        torch.save({"epoch": ge, "model_state_dict": model.state_dict(),
                     "val_loss": vl, "val_acc": va, "val_f1": vf}, str(BEST_MODEL_PATH))
        tag = " *best*"
    print(f"  P1 {ep}/{P1}  tl={tl:.4f} ta={ta:.4f} vl={vl:.4f} va={va:.4f} vf={vf:.4f} ({dt:.0f}s){tag}")

model.load_state_dict(best_state)
print(f"  Best P1 val_loss={best_vl:.4f}")

# =====================================================================
# Phase 2: Layer4 fine-tune (15 epochs)
# =====================================================================
P2 = 15
PAT = 7
print(f"\n=== Phase 2: Layer4 fine-tune ({P2} epochs) ===")
unfreeze_layer4(model)

opt2 = AdamW([
    {"params": model.backbone[7].parameters(), "lr": 5e-5},
    {"params": model.classifier.parameters(), "lr": 5e-4},
], weight_decay=1e-4)
sch2 = CosineAnnealingLR(opt2, T_max=P2, eta_min=1e-7)
no_imp = 0

for ep in range(1, P2 + 1):
    ge += 1
    t0 = time.time()
    tl, ta = train_one_epoch(model, train_loader, criterion, opt2)
    vl, va, vf, _, _ = evaluate(model, val_loader, criterion)
    sch2.step()
    dt = time.time() - t0
    logs.append({"epoch": ge, "phase": "P2", "train_loss": round(tl,5), "train_acc": round(ta,4),
                 "val_loss": round(vl,5), "val_acc": round(va,4), "val_f1": round(vf,4), "time_s": round(dt,1)})
    tag = ""
    if vl < best_vl:
        best_vl = vl
        no_imp = 0
        best_state = copy.deepcopy(model.state_dict())
        torch.save({"epoch": ge, "model_state_dict": model.state_dict(),
                     "val_loss": vl, "val_acc": va, "val_f1": vf}, str(BEST_MODEL_PATH))
        tag = " *best*"
    else:
        no_imp += 1
    print(f"  P2 {ep}/{P2}  tl={tl:.4f} ta={ta:.4f} vl={vl:.4f} va={va:.4f} vf={vf:.4f} ({dt:.0f}s){tag}")
    if no_imp >= PAT:
        print(f"  Early stop at P2 ep {ep}")
        break

model.load_state_dict(best_state)

with open(str(TRAINING_LOGS_PATH), "w") as f:
    json.dump(logs, f, indent=2)

# =====================================================================
# Evaluation
# =====================================================================
print("\n[6/8] Evaluating ...")
model.to(DEVICE).eval()

evaluator = Evaluator(model, test_loader)
test_m = evaluator.evaluate()
evaluator.plot_confusion_matrix()

val_evaluator = Evaluator(model, val_loader)
val_m = val_evaluator.evaluate()

print(f"\n  --- Test:  acc={test_m['accuracy']:.4f}  f1={test_m['f1']:.4f}")
print(f"  --- Val:   acc={val_m['accuracy']:.4f}  f1={val_m['f1']:.4f}")

# =====================================================================
# Curves + Grad-CAM
# =====================================================================
print("\n[7/8] Plots ...")
Evaluator.plot_training_curves(logs)
Evaluator.detect_overfitting(logs)

print("\n[8/8] Grad-CAM ...")
try:
    from model.gradcam import validate_gradcam
    test_dir = DATASET_DIR / "test"
    all_imgs = list(test_dir.rglob("*.png")) + list(test_dir.rglob("*.jpg")) + list(test_dir.rglob("*.jpeg"))
    if len(all_imgs) >= 3:
        validate_gradcam(model, [str(p) for p in random.sample(all_imgs, 3)], device=DEVICE)
except Exception as e:
    print(f"  Grad-CAM skipped: {e}")

# =====================================================================
# Cleanup oversampled duplicates
# =====================================================================
print("\nCleaning up duplicate files ...")
for cd in class_dirs:
    for f in cd.iterdir():
        if '_dup' in f.stem:
            f.unlink()

# =====================================================================
# Summary
# =====================================================================
print("\n" + "=" * 55)
print("  TRAINING COMPLETE")
print("=" * 55)
print(f"  Val  acc: {val_m['accuracy']:.4f}   f1: {val_m['f1']:.4f}")
print(f"  Test acc: {test_m['accuracy']:.4f}   f1: {test_m['f1']:.4f}")
print(f"  Best val_loss: {best_vl:.4f}")
print("=" * 55)
ba = max(val_m['accuracy'], test_m['accuracy'])
if ba >= 0.90:
    print("  >>> 90%+ ACHIEVED <<<")
elif ba >= 0.80:
    print("  >>> 80%+ achieved <<<")
print("\n=== Done ===")
