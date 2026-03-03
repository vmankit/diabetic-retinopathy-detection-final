"""
DR Training v6 — Resume from best v5 checkpoint and continue fine-tuning.
Unfreeze layer3+layer4, very low LR, 20 more epochs.
"""
import os, sys, signal, time, json, random, io, copy
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")
_orig = signal.getsignal(signal.SIGINT)
signal.signal(signal.SIGINT, signal.SIG_IGN)

print("[1/7] Seed ...")
from utils.seed import set_global_seed; set_global_seed(42)

print("[2/7] Imports ...")
import numpy as np, torch, torch.nn as nn
from torch.optim import SGD
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import transforms
from torchvision.datasets import ImageFolder
from sklearn.metrics import accuracy_score, f1_score
from tqdm import tqdm
import cv2; from PIL import Image

from config import (DATASET_DIR, MODEL_DIR, BEST_MODEL_PATH, CLASS_NAMES,
    NUM_CLASSES, get_device, ensure_dirs, IMAGE_SIZE, IMAGENET_MEAN,
    IMAGENET_STD, TRAINING_LOGS_PATH, CLASS_INDICES_PATH)
from preprocessing.pipeline import preprocess_image
from model.resnet_model import DRModel
from training.evaluate import Evaluator

signal.signal(signal.SIGINT, _orig); ensure_dirs()
DEVICE = get_device(); BS = 16

# ── Transform with heavier augmentation ──
class T:
    def __init__(self, train=True):
        _n = transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
        if train:
            self.tf = transforms.Compose([
                transforms.ToPILImage(),
                transforms.RandomRotation(180),
                transforms.RandomHorizontalFlip(),
                transforms.RandomVerticalFlip(),
                transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.15, hue=0.03),
                transforms.RandomAffine(0, scale=(0.85,1.15), translate=(0.08,0.08)),
                transforms.RandomPerspective(distortion_scale=0.1, p=0.2),
                transforms.ToTensor(), _n,
                transforms.RandomErasing(p=0.2, scale=(0.02,0.1)),
            ])
        else:
            self.tf = transforms.Compose([transforms.ToPILImage(), transforms.ToTensor(), _n])

    def __call__(self, img):
        a = np.array(img) if isinstance(img, Image.Image) else img
        if a.ndim==2: a = cv2.cvtColor(a, cv2.COLOR_GRAY2BGR)
        elif a.shape[2]==3: a = cv2.cvtColor(a, cv2.COLOR_RGB2BGR)
        return self.tf(cv2.cvtColor(preprocess_image(a, size=IMAGE_SIZE), cv2.COLOR_BGR2RGB))

# ── Data ──
print("[3/7] Data ...")
train_ds = ImageFolder(str(DATASET_DIR/"train"), transform=T(True))
val_ds   = ImageFolder(str(DATASET_DIR/"val"),   transform=T(False))
test_ds  = ImageFolder(str(DATASET_DIR/"test"),  transform=T(False))

tgts = train_ds.targets
cw = 1.0 / np.bincount(tgts, minlength=NUM_CLASSES).astype(float)
sw = torch.tensor([cw[t] for t in tgts], dtype=torch.float)
sampler = WeightedRandomSampler(sw, len(sw), replacement=True)

train_ld = DataLoader(train_ds, BS, sampler=sampler, num_workers=0, drop_last=True)
val_ld   = DataLoader(val_ds,   BS, shuffle=False, num_workers=0)
test_ld  = DataLoader(test_ds,  BS, shuffle=False, num_workers=0)
print(f"  Train={len(train_ds)} Val={len(val_ds)} Test={len(test_ds)}")

# ── Load best checkpoint ──
print("[4/7] Loading best v5 checkpoint ...")
model = DRModel(num_classes=NUM_CLASSES, hidden_dim=512, dropout_rate=0.3,
                freeze_backbone=True, pretrained=True).to(DEVICE)
ckpt = torch.load(str(BEST_MODEL_PATH), map_location=DEVICE, weights_only=False)
model.load_state_dict(ckpt["model_state_dict"])
print(f"  Loaded: epoch={ckpt.get('epoch','?')} val_acc={ckpt.get('val_acc','?')}")

# Unfreeze layer3 + layer4
for p in model.backbone.parameters(): p.requires_grad = False
for p in model.backbone[6].parameters(): p.requires_grad = True  # layer3
for p in model.backbone[7].parameters(): p.requires_grad = True  # layer4
for p in model.classifier.parameters(): p.requires_grad = True
nt = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"  Trainable (layer3+4+head): {nt:,}")

# ── Training setup: SGD with warm restarts ──
criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
optimizer = SGD([
    {"params": model.backbone[6].parameters(), "lr": 1e-5},   # layer3 — very gentle
    {"params": model.backbone[7].parameters(), "lr": 5e-5},   # layer4
    {"params": model.classifier.parameters(), "lr": 2e-4},    # head
], momentum=0.9, weight_decay=1e-4, nesterov=True)
scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=5, T_mult=2, eta_min=1e-7)

def train_ep(model, ld, crit, opt):
    model.train(); ls,c,n = 0.,0,0
    for x,y in tqdm(ld, leave=False, ncols=80):
        x,y = x.to(DEVICE), y.to(DEVICE)
        o = model(x); l = crit(o,y)
        opt.zero_grad(); l.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        ls += l.item()*x.size(0); c += o.argmax(1).eq(y).sum().item(); n += y.size(0)
    return ls/n, c/n

@torch.no_grad()
def val_ep(model, ld, crit):
    model.eval(); ls,p,l = 0.,[],[]
    for x,y in ld:
        x,y = x.to(DEVICE), y.to(DEVICE); o = model(x)
        ls += crit(o,y).item()*x.size(0); p.extend(o.argmax(1).cpu().tolist()); l.extend(y.cpu().tolist())
    n=len(l); return ls/n, accuracy_score(l,p), f1_score(l,p,average="weighted",zero_division=0)

# Load previous logs
prev_logs = []
if TRAINING_LOGS_PATH.exists():
    with open(TRAINING_LOGS_PATH) as f: prev_logs = json.load(f)

# ═══ Phase 3: layer3+4 fine-tune (20 epochs) ═══
EPOCHS, PAT = 20, 8
print(f"\n=== P3: Layer3+4 fine-tune ({EPOCHS} ep, SGD+warm restarts) ===")

best_vl = ckpt.get("val_loss", float("inf"))
best_st = copy.deepcopy(model.state_dict())
logs = prev_logs
ge = max((l["epoch"] for l in logs), default=0)
ni = 0

for ep in range(1, EPOCHS+1):
    ge += 1; t0 = time.time()
    tl,ta = train_ep(model, train_ld, criterion, optimizer)
    vl,va,vf = val_ep(model, val_ld, criterion)
    scheduler.step()
    dt = time.time()-t0

    logs.append({"epoch":ge,"phase":"P3","train_loss":round(tl,5),"train_acc":round(ta,4),
                 "val_loss":round(vl,5),"val_acc":round(va,4),"val_f1":round(vf,4),"time_s":round(dt,1)})
    tag = ""
    if vl < best_vl:
        best_vl = vl; ni = 0; best_st = copy.deepcopy(model.state_dict())
        torch.save({"epoch":ge,"model_state_dict":model.state_dict(),"val_loss":vl,"val_acc":va,"val_f1":vf},str(BEST_MODEL_PATH))
        tag = " *"
    else: ni += 1
    print(f"  P3 {ep}/{EPOCHS} tl={tl:.4f} ta={ta:.4f} vl={vl:.4f} va={va:.4f} vf={vf:.4f} ({dt:.0f}s){tag}")
    if ni >= PAT:
        print(f"  Early stop P3 ep {ep}"); break

model.load_state_dict(best_st)
with open(str(TRAINING_LOGS_PATH),"w") as f: json.dump(logs,f,indent=2)

# ═══ Eval ═══
print("\n[5/7] Eval ...")
model.to(DEVICE).eval()
ev = Evaluator(model, test_ld); tm = ev.evaluate(); ev.plot_confusion_matrix()
vev = Evaluator(model, val_ld); vm = vev.evaluate()
print(f"\n  Test: acc={tm['accuracy']:.4f} f1={tm['f1']:.4f}")
print(f"  Val:  acc={vm['accuracy']:.4f} f1={vm['f1']:.4f}")

print("\n[6/7] Curves ...")
Evaluator.plot_training_curves(logs); Evaluator.detect_overfitting(logs)

print("\n[7/7] Grad-CAM ...")
try:
    from model.gradcam import validate_gradcam
    td = DATASET_DIR/"test"
    ai = list(td.rglob("*.png"))+list(td.rglob("*.jpg"))+list(td.rglob("*.jpeg"))
    if len(ai)>=3: validate_gradcam(model,[str(p) for p in random.sample(ai,3)],device=DEVICE)
except Exception as e: print(f"  Skip: {e}")

print("\n"+"="*55)
print(f"  Val:  acc={vm['accuracy']:.4f}  f1={vm['f1']:.4f}")
print(f"  Test: acc={tm['accuracy']:.4f}  f1={tm['f1']:.4f}")
b = max(vm['accuracy'],tm['accuracy'])
if b>=0.90: print("  >>> 90%+ ACHIEVED <<<")
elif b>=0.80: print("  >>> 80%+ achieved <<<")
print("="*55+"\n=== Done ===")
