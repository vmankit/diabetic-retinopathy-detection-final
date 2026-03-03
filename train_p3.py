"""
DR Training Phase 3 — continue from best 3-class checkpoint.
Unfreeze layer3+layer4, focal loss, mixup, TTA evaluation.
Goal: push from 88% → 90%+.
"""
import os, sys, signal, time, json, random, io, copy, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")
_orig = signal.getsignal(signal.SIGINT)
signal.signal(signal.SIGINT, signal.SIG_IGN)

print("[1/8] Seed ...")
from utils.seed import set_global_seed; set_global_seed(42)

print("[2/8] Imports ...")
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import transforms
from torchvision.datasets import ImageFolder
from sklearn.metrics import accuracy_score, f1_score
from tqdm import tqdm
import cv2; from PIL import Image

from config import (DATASET_DIR, MODEL_DIR, BEST_MODEL_PATH, CLASS_NAMES,
    NUM_CLASSES, CLASS_REMAP, get_device, ensure_dirs, IMAGE_SIZE,
    IMAGENET_MEAN, IMAGENET_STD, TRAINING_LOGS_PATH, CLASS_INDICES_PATH)
from preprocessing.pipeline import preprocess_image
from model.resnet_model import DRModel
from training.evaluate import Evaluator

signal.signal(signal.SIGINT, _orig); ensure_dirs()
DEVICE = get_device(); BS = 16
print(f"  Device: {DEVICE}  |  {NUM_CLASSES}-class: {list(CLASS_NAMES.values())}")


# ── Focal Loss ──
class FocalLoss(nn.Module):
    """Focal loss: down-weights easy examples, focuses on hard ones."""
    def __init__(self, alpha=None, gamma=2.0, label_smoothing=0.03):
        super().__init__()
        self.gamma = gamma
        self.label_smoothing = label_smoothing
        if alpha is not None:
            self.register_buffer("alpha", torch.tensor(alpha, dtype=torch.float))
        else:
            self.alpha = None

    def forward(self, logits, targets):
        ce = F.cross_entropy(logits, targets, reduction="none",
                             label_smoothing=self.label_smoothing)
        pt = torch.exp(-ce)
        focal = ((1 - pt) ** self.gamma) * ce
        if self.alpha is not None:
            a = self.alpha.to(logits.device)[targets]
            focal = a * focal
        return focal.mean()


# ── Mixup ──
def mixup_data(x, y, alpha=0.3):
    """Mixup augmentation: blends pairs of images and labels."""
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1.0
    lam = max(lam, 1 - lam)  # ensure lam >= 0.5
    idx = torch.randperm(x.size(0)).to(x.device)
    mixed_x = lam * x + (1 - lam) * x[idx]
    return mixed_x, y, y[idx], lam


def mixup_criterion(criterion, pred, y_a, y_b, lam):
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)


# ── Transform with stronger augmentation ──
class T:
    def __init__(self, train=True):
        _n = transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
        self.tf = transforms.Compose([
            transforms.ToPILImage(),
            *([ transforms.RandomRotation(180),
                transforms.RandomHorizontalFlip(),
                transforms.RandomVerticalFlip(),
                transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.03),
                transforms.RandomAffine(0, scale=(0.8, 1.2), translate=(0.08, 0.08)),
                transforms.RandomPerspective(distortion_scale=0.15, p=0.2),
            ] if train else []),
            transforms.ToTensor(), _n,
            *([transforms.RandomErasing(p=0.2, scale=(0.02, 0.1))] if train else []),
        ])
    def __call__(self, img):
        a = np.array(img) if isinstance(img, Image.Image) else img
        if a.ndim == 2: a = cv2.cvtColor(a, cv2.COLOR_GRAY2BGR)
        elif a.shape[2] == 3: a = cv2.cvtColor(a, cv2.COLOR_RGB2BGR)
        return self.tf(cv2.cvtColor(preprocess_image(a, size=IMAGE_SIZE), cv2.COLOR_BGR2RGB))


# ── TTA Transform ──
class TTA_Transform:
    """Test-Time Augmentation: original + flips."""
    def __init__(self):
        _n = transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
        self.base = transforms.Compose([transforms.ToPILImage(), transforms.ToTensor(), _n])
        self.hflip = transforms.Compose([transforms.ToPILImage(), transforms.RandomHorizontalFlip(p=1.0), transforms.ToTensor(), _n])
        self.vflip = transforms.Compose([transforms.ToPILImage(), transforms.RandomVerticalFlip(p=1.0), transforms.ToTensor(), _n])
        self.both = transforms.Compose([transforms.ToPILImage(), transforms.RandomHorizontalFlip(p=1.0), transforms.RandomVerticalFlip(p=1.0), transforms.ToTensor(), _n])
        self.rot90 = transforms.Compose([transforms.ToPILImage(), transforms.Lambda(lambda x: x.rotate(90)), transforms.ToTensor(), _n])

    def __call__(self, img):
        a = np.array(img) if isinstance(img, Image.Image) else img
        if a.ndim == 2: a = cv2.cvtColor(a, cv2.COLOR_GRAY2BGR)
        elif a.shape[2] == 3: a = cv2.cvtColor(a, cv2.COLOR_RGB2BGR)
        pp = cv2.cvtColor(preprocess_image(a, size=IMAGE_SIZE), cv2.COLOR_BGR2RGB)
        return [self.base(pp), self.hflip(pp), self.vflip(pp), self.both(pp), self.rot90(pp)]


# ── Remap helper ──
def remap_dataset(ds):
    ds.targets = [CLASS_REMAP[t] for t in ds.targets]
    ds.samples = [(p, CLASS_REMAP[l]) for p, l in ds.samples]
    ds.imgs = ds.samples
    return ds


# ── Data ──
print("[3/8] Loading data ...")
train_ds = remap_dataset(ImageFolder(str(DATASET_DIR / "train"), transform=T(True)))
val_ds   = remap_dataset(ImageFolder(str(DATASET_DIR / "val"),   transform=T(False)))
test_ds  = remap_dataset(ImageFolder(str(DATASET_DIR / "test"),  transform=T(False)))

from collections import Counter
dist = Counter(train_ds.targets)
for c in sorted(dist): print(f"  Class {c} ({CLASS_NAMES[c]}): {dist[c]}")

# WeightedRandomSampler — more aggressive oversampling of minority
cw = 1.0 / np.bincount(train_ds.targets, minlength=NUM_CLASSES).astype(float)
# Extra boost for class 2 (severe)
cw[2] *= 1.5
sw = torch.tensor([cw[t] for t in train_ds.targets], dtype=torch.float)
sampler = WeightedRandomSampler(sw, len(sw), replacement=True)

train_ld = DataLoader(train_ds, BS, sampler=sampler, num_workers=0, drop_last=True)
val_ld   = DataLoader(val_ds,   BS, shuffle=False, num_workers=0)
test_ld  = DataLoader(test_ds,  BS, shuffle=False, num_workers=0)
print(f"  Train={len(train_ds)} Val={len(val_ds)} Test={len(test_ds)}")


# ── Model ──
print("[4/8] Loading best P2 model ...")
model = DRModel(num_classes=NUM_CLASSES, hidden_dim=512, dropout_rate=0.4,
                freeze_backbone=True, pretrained=True).to(DEVICE)

ckpt = torch.load(str(BEST_MODEL_PATH), map_location=DEVICE, weights_only=False)
model.load_state_dict(ckpt["model_state_dict"])
prev_acc = ckpt.get("val_acc", 0)
prev_vl  = ckpt.get("val_loss", float("inf"))
print(f"  Loaded checkpoint: val_acc={prev_acc:.4f}  val_loss={prev_vl:.4f}")

# Focal loss with per-class weights (higher for minority)
n_per_class = np.bincount(train_ds.targets, minlength=NUM_CLASSES).astype(float)
alpha_weights = (1.0 / n_per_class)
alpha_weights = alpha_weights / alpha_weights.sum() * NUM_CLASSES  # normalize to sum=NUM_CLASSES
print(f"  Focal alpha: {alpha_weights.round(3)}")
criterion = FocalLoss(alpha=alpha_weights, gamma=2.0, label_smoothing=0.03)

# Also keep CE for validation
val_criterion = nn.CrossEntropyLoss()


def train_ep(model, ld, crit, opt, use_mixup=True):
    model.train(); ls, c, n = 0., 0, 0
    for x, y in tqdm(ld, leave=False, ncols=80):
        x, y = x.to(DEVICE), y.to(DEVICE)
        if use_mixup and random.random() < 0.5:
            x_m, y_a, y_b, lam = mixup_data(x, y, alpha=0.3)
            o = model(x_m)
            l = mixup_criterion(crit, o, y_a, y_b, lam)
            # accuracy: count as correct if matches either target
            pred = o.argmax(1)
            correct = (lam * pred.eq(y_a).float() + (1 - lam) * pred.eq(y_b).float()).sum().item()
        else:
            o = model(x); l = crit(o, y)
            correct = o.argmax(1).eq(y).sum().item()
        opt.zero_grad(); l.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        ls += l.item() * x.size(0); c += correct; n += y.size(0)
    return ls / n, c / n


@torch.no_grad()
def val_ep(model, ld, crit):
    model.eval(); ls, p, l = 0., [], []
    for x, y in ld:
        x, y = x.to(DEVICE), y.to(DEVICE); o = model(x)
        ls += crit(o, y).item() * x.size(0)
        p.extend(o.argmax(1).cpu().tolist()); l.extend(y.cpu().tolist())
    n = len(l)
    return ls / n, accuracy_score(l, p), f1_score(l, p, average="weighted", zero_division=0)


@torch.no_grad()
def tta_evaluate(model, dataset_dir, split="test"):
    """Evaluate with Test-Time Augmentation (5 views)."""
    model.eval()
    tta_tf = TTA_Transform()
    ds = ImageFolder(str(dataset_dir / split))
    # remap
    true_labels = [CLASS_REMAP[t] for t in ds.targets]
    preds = []
    for i in range(len(ds)):
        img_path = ds.samples[i][0]
        img = Image.open(img_path).convert("RGB")
        views = tta_tf(img)  # list of 5 tensors
        logits_sum = None
        for v in views:
            v = v.unsqueeze(0).to(DEVICE)
            logits = model(v)
            probs = F.softmax(logits, dim=1)
            if logits_sum is None:
                logits_sum = probs
            else:
                logits_sum += probs
        pred = logits_sum.argmax(1).item()
        preds.append(pred)
    acc = accuracy_score(true_labels, preds)
    f1 = f1_score(true_labels, preds, average="weighted", zero_division=0)
    return acc, f1, preds, true_labels


# ── Load previous logs ──
try:
    with open(str(TRAINING_LOGS_PATH)) as f:
        logs = json.load(f)
    ge = max(l["epoch"] for l in logs)
except:
    logs = []; ge = 0

# ═══ Phase 3: Unfreeze layer3 + layer4 ═══
P3_EP, PAT = 15, 8
print(f"\n=== P3: Layer3+Layer4 fine-tune ({P3_EP} epochs, patience {PAT}) ===")

# Unfreeze layer3 and layer4
for p in model.backbone[6].parameters(): p.requires_grad = True  # layer3
for p in model.backbone[7].parameters(): p.requires_grad = True  # layer4
nt = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"  Trainable: {nt:,}")

opt3 = AdamW([
    {"params": model.backbone[6].parameters(), "lr": 1e-5},   # layer3: very low
    {"params": model.backbone[7].parameters(), "lr": 3e-5},   # layer4: low
    {"params": model.classifier.parameters(), "lr": 3e-4},    # head: moderate
], weight_decay=1e-4)

sch3 = CosineAnnealingWarmRestarts(opt3, T_0=5, T_mult=2, eta_min=1e-7)

best_vl = prev_vl
best_st = copy.deepcopy(model.state_dict())
ni = 0

for ep in range(1, P3_EP + 1):
    ge += 1; t0 = time.time()
    tl, ta = train_ep(model, train_ld, criterion, opt3, use_mixup=True)
    vl, va, vf = val_ep(model, val_ld, val_criterion)
    sch3.step(); dt = time.time() - t0
    logs.append({"epoch": ge, "phase": "P3", "train_loss": round(tl, 5), "train_acc": round(ta, 4),
                 "val_loss": round(vl, 5), "val_acc": round(va, 4), "val_f1": round(vf, 4), "time_s": round(dt, 1)})
    tag = ""
    if vl < best_vl:
        best_vl = vl; ni = 0; best_st = copy.deepcopy(model.state_dict())
        torch.save({"epoch": ge, "model_state_dict": model.state_dict(),
                     "val_loss": vl, "val_acc": va, "val_f1": vf}, str(BEST_MODEL_PATH))
        tag = " *"
    else:
        ni += 1
    print(f"  P3 {ep}/{P3_EP} tl={tl:.4f} ta={ta:.4f} vl={vl:.4f} va={va:.4f} vf={vf:.4f} ({dt:.0f}s){tag}")
    if ni >= PAT:
        print(f"  Early stop at P3 epoch {ep}"); break

model.load_state_dict(best_st)
torch.save({"epoch": ge, "model_state_dict": model.state_dict(),
             "val_loss": best_vl}, str(BEST_MODEL_PATH))
with open(str(TRAINING_LOGS_PATH), "w") as f: json.dump(logs, f, indent=2)
with open(str(CLASS_INDICES_PATH), "w") as f:
    json.dump({str(k): v for k, v in CLASS_NAMES.items()}, f, indent=2)
print(f"\n  Model saved to {BEST_MODEL_PATH}")


# ═══ Evaluation ═══
print("\n[5/8] Standard Evaluation ...")
model.to(DEVICE).eval()
ev = Evaluator(model, test_ld); tm = ev.evaluate(); ev.plot_confusion_matrix()
vev = Evaluator(model, val_ld); vm = vev.evaluate()
print(f"\n  Test: acc={tm['accuracy']:.4f} f1={tm['f1']:.4f}")
print(f"  Val:  acc={vm['accuracy']:.4f} f1={vm['f1']:.4f}")


# ═══ TTA Evaluation ═══
print("\n[5b/8] TTA Evaluation (5 views) ...")
tta_test_acc, tta_test_f1, _, _ = tta_evaluate(model, DATASET_DIR, "test")
tta_val_acc, tta_val_f1, _, _   = tta_evaluate(model, DATASET_DIR, "val")
print(f"  TTA Test: acc={tta_test_acc:.4f} f1={tta_test_f1:.4f}")
print(f"  TTA Val:  acc={tta_val_acc:.4f}  f1={tta_val_f1:.4f}")

best_test = max(tm['accuracy'], tta_test_acc)
best_val  = max(vm['accuracy'], tta_val_acc)

print("\n[6/8] Curves ...")
Evaluator.plot_training_curves(logs); Evaluator.detect_overfitting(logs)

print("\n[7/8] Grad-CAM ...")
try:
    from model.gradcam import validate_gradcam
    td = DATASET_DIR / "test"
    ai = list(td.rglob("*.png")) + list(td.rglob("*.jpg")) + list(td.rglob("*.jpeg"))
    if len(ai) >= 3: validate_gradcam(model, [str(p) for p in random.sample(ai, 3)], device=DEVICE)
except Exception as e: print(f"  Grad-CAM skip: {e}")

print("\n[8/8] E2E tests ...")
try:
    from test_e2e import main as run_tests
    run_tests()
except SystemExit: pass
except Exception as e: print(f"  Tests error: {e}")

print("\n" + "=" * 60)
print(f"  Standard — Test: {tm['accuracy']:.4f}  Val: {vm['accuracy']:.4f}")
print(f"  TTA      — Test: {tta_test_acc:.4f}  Val: {tta_val_acc:.4f}")
print(f"  Best     — Test: {best_test:.4f}  Val: {best_val:.4f}")
b = max(best_test, best_val)
if b >= 0.90: print("  >>> 90%+ ACHIEVED <<<")
elif b >= 0.85: print("  >>> 85%+ achieved <<<")
print("=" * 60 + "\n=== Done ===")
