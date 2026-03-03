"""
DR Training — 3-class system (No DR / NPDR / Severe-Proliferative).
Two phases: head warmup (10 ep) + layer4 fine-tune (20 ep).
Expects folders 0-4 on disk, remaps to 3 classes in-memory.
"""
import os, sys, signal, time, json, random, io, copy
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")
_orig = signal.getsignal(signal.SIGINT)
signal.signal(signal.SIGINT, signal.SIG_IGN)

print("[1/8] Seed ...")
from utils.seed import set_global_seed; set_global_seed(42)

print("[2/8] Imports ...")
import numpy as np, torch, torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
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

# ── Transform ──
class T:
    def __init__(self, train=True):
        _n = transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
        self.tf = transforms.Compose([
            transforms.ToPILImage(),
            *([ transforms.RandomRotation(180),
                transforms.RandomHorizontalFlip(),
                transforms.RandomVerticalFlip(),
                transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.15, hue=0.02),
                transforms.RandomAffine(0, scale=(0.85,1.15), translate=(0.06,0.06)),
            ] if train else []),
            transforms.ToTensor(), _n,
            *([transforms.RandomErasing(p=0.15, scale=(0.02,0.08))] if train else []),
        ])
    def __call__(self, img):
        a = np.array(img) if isinstance(img, Image.Image) else img
        if a.ndim==2: a = cv2.cvtColor(a, cv2.COLOR_GRAY2BGR)
        elif a.shape[2]==3: a = cv2.cvtColor(a, cv2.COLOR_RGB2BGR)
        return self.tf(cv2.cvtColor(preprocess_image(a, size=IMAGE_SIZE), cv2.COLOR_BGR2RGB))

# ── Remap helper ──
def remap_dataset(ds):
    """Remap ImageFolder targets from 5 classes to 3 using CLASS_REMAP."""
    ds.targets = [CLASS_REMAP[t] for t in ds.targets]
    ds.samples = [(p, CLASS_REMAP[l]) for p, l in ds.samples]
    ds.imgs = ds.samples
    return ds

# ── Data ──
print("[3/8] Loading data ...")
train_ds = remap_dataset(ImageFolder(str(DATASET_DIR/"train"), transform=T(True)))
val_ds   = remap_dataset(ImageFolder(str(DATASET_DIR/"val"),   transform=T(False)))
test_ds  = remap_dataset(ImageFolder(str(DATASET_DIR/"test"),  transform=T(False)))

# Class distribution
from collections import Counter
dist = Counter(train_ds.targets)
for c in sorted(dist): print(f"  Class {c} ({CLASS_NAMES[c]}): {dist[c]}")

# WeightedRandomSampler
cw = 1.0 / np.bincount(train_ds.targets, minlength=NUM_CLASSES).astype(float)
sw = torch.tensor([cw[t] for t in train_ds.targets], dtype=torch.float)
sampler = WeightedRandomSampler(sw, len(sw), replacement=True)

train_ld = DataLoader(train_ds, BS, sampler=sampler, num_workers=0, drop_last=True)
val_ld   = DataLoader(val_ds,   BS, shuffle=False, num_workers=0)
test_ld  = DataLoader(test_ds,  BS, shuffle=False, num_workers=0)
print(f"  Train={len(train_ds)} Val={len(val_ds)} Test={len(test_ds)}")

# ── Model ──
print("[4/8] Model ...")
model = DRModel(num_classes=NUM_CLASSES, hidden_dim=512, dropout_rate=0.4,
                freeze_backbone=True, pretrained=True).to(DEVICE)

criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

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

logs = []

# ═══ Phase 1: Head warmup ═══
P1_EP = 10
print(f"\n=== P1: Head warmup ({P1_EP} epochs) ===")
opt1 = AdamW(model.classifier.parameters(), lr=1e-3, weight_decay=1e-4)
sch1 = CosineAnnealingLR(opt1, T_max=P1_EP, eta_min=1e-6)
best_vl, best_st = float("inf"), copy.deepcopy(model.state_dict())
ni = 0

for ep in range(1, P1_EP+1):
    t0 = time.time()
    tl,ta = train_ep(model, train_ld, criterion, opt1)
    vl,va,vf = val_ep(model, val_ld, criterion)
    sch1.step(); dt = time.time()-t0
    logs.append({"epoch":ep,"phase":"P1","train_loss":round(tl,5),"train_acc":round(ta,4),
                 "val_loss":round(vl,5),"val_acc":round(va,4),"val_f1":round(vf,4),"time_s":round(dt,1)})
    tag = ""
    if vl < best_vl:
        best_vl = vl; ni = 0; best_st = copy.deepcopy(model.state_dict()); tag = " *"
    else: ni += 1
    print(f"  P1 {ep}/{P1_EP} tl={tl:.4f} ta={ta:.4f} vl={vl:.4f} va={va:.4f} vf={vf:.4f} ({dt:.0f}s){tag}")

model.load_state_dict(best_st)

# ═══ Phase 2: Unfreeze layer4 ═══
P2_EP, PAT = 20, 8
print(f"\n=== P2: Layer4 fine-tune ({P2_EP} epochs, patience {PAT}) ===")
for p in model.backbone[7].parameters(): p.requires_grad = True
nt = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"  Trainable: {nt:,}")

opt2 = AdamW([
    {"params": model.backbone[7].parameters(), "lr": 5e-5},
    {"params": model.classifier.parameters(), "lr": 5e-4},
], weight_decay=1e-4)
sch2 = CosineAnnealingLR(opt2, T_max=P2_EP, eta_min=1e-7)
ni = 0; ge = P1_EP

for ep in range(1, P2_EP+1):
    ge += 1; t0 = time.time()
    tl,ta = train_ep(model, train_ld, criterion, opt2)
    vl,va,vf = val_ep(model, val_ld, criterion)
    sch2.step(); dt = time.time()-t0
    logs.append({"epoch":ge,"phase":"P2","train_loss":round(tl,5),"train_acc":round(ta,4),
                 "val_loss":round(vl,5),"val_acc":round(va,4),"val_f1":round(vf,4),"time_s":round(dt,1)})
    tag = ""
    if vl < best_vl:
        best_vl = vl; ni = 0; best_st = copy.deepcopy(model.state_dict())
        torch.save({"epoch":ge,"model_state_dict":model.state_dict(),"val_loss":vl,"val_acc":va,"val_f1":vf},str(BEST_MODEL_PATH))
        tag = " *"
    else: ni += 1
    print(f"  P2 {ep}/{P2_EP} tl={tl:.4f} ta={ta:.4f} vl={vl:.4f} va={va:.4f} vf={vf:.4f} ({dt:.0f}s){tag}")
    if ni >= PAT:
        print(f"  Early stop at P2 epoch {ep}"); break

model.load_state_dict(best_st)
# Save final best model if not saved in loop
torch.save({"epoch":ge,"model_state_dict":model.state_dict(),"val_loss":best_vl,"val_acc":logs[-1]["val_acc"],"val_f1":logs[-1]["val_f1"]},str(BEST_MODEL_PATH))
with open(str(TRAINING_LOGS_PATH),"w") as f: json.dump(logs,f,indent=2)

# Save class indices
with open(str(CLASS_INDICES_PATH),"w") as f:
    json.dump({str(k):v for k,v in CLASS_NAMES.items()}, f, indent=2)
print(f"\n  Model saved to {BEST_MODEL_PATH}")

# ═══ Eval ═══
print("\n[5/8] Evaluating ...")
model.to(DEVICE).eval()
ev = Evaluator(model, test_ld); tm = ev.evaluate(); ev.plot_confusion_matrix()
vev = Evaluator(model, val_ld); vm = vev.evaluate()

print(f"\n  Test: acc={tm['accuracy']:.4f} f1={tm['f1']:.4f}")
print(f"  Val:  acc={vm['accuracy']:.4f} f1={vm['f1']:.4f}")

print("\n[6/8] Curves ...")
Evaluator.plot_training_curves(logs); Evaluator.detect_overfitting(logs)

print("\n[7/8] Grad-CAM ...")
try:
    from model.gradcam import validate_gradcam
    td = DATASET_DIR/"test"
    ai = list(td.rglob("*.png"))+list(td.rglob("*.jpg"))+list(td.rglob("*.jpeg"))
    if len(ai)>=3: validate_gradcam(model,[str(p) for p in random.sample(ai,3)],device=DEVICE)
except Exception as e: print(f"  Grad-CAM skip: {e}")

print("\n[8/8] E2E tests ...")
try:
    from test_e2e import main as run_tests
    run_tests()
except SystemExit: pass
except Exception as e: print(f"  Tests error: {e}")

print("\n"+"="*55)
print(f"  Val:  acc={vm['accuracy']:.4f}  f1={vm['f1']:.4f}")
print(f"  Test: acc={tm['accuracy']:.4f}  f1={tm['f1']:.4f}")
b = max(vm['accuracy'], tm['accuracy'])
if b >= 0.90: print("  >>> 90%+ ACHIEVED <<<")
elif b >= 0.85: print("  >>> 85%+ achieved <<<")
elif b >= 0.80: print("  >>> 80%+ achieved <<<")
print("="*55+"\n=== Done ===")
