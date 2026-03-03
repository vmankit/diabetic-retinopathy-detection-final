"""TTA Eval v2 — explicit file logging to avoid buffering issues."""
import os, sys, time, json, traceback
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

LOG = open("C:/maj_proj/tta_results.txt", "w", encoding="utf-8")
def log(msg):
    print(msg, flush=True)
    LOG.write(msg + "\n"); LOG.flush()

try:
    log("[1] Seed + imports")
    from utils.seed import set_global_seed; set_global_seed(42)
    import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
    from torch.utils.data import DataLoader
    from torchvision import transforms
    from torchvision.datasets import ImageFolder
    from sklearn.metrics import accuracy_score, f1_score, classification_report
    import cv2; from PIL import Image
    from config import (DATASET_DIR, BEST_MODEL_PATH, CLASS_NAMES,
        NUM_CLASSES, get_device, IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD)
    from preprocessing.pipeline import preprocess_image
    from model.resnet_model import DRModel

    DEVICE = get_device(); BS = 16

    class Tf:
        def __init__(self, extra=None):
            ops = [transforms.ToPILImage()]
            if extra: ops.extend(extra)
            ops += [transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
            self.tf = transforms.Compose(ops)
        def __call__(self, img):
            a = np.array(img) if isinstance(img, Image.Image) else img
            if a.ndim==2: a = cv2.cvtColor(a, cv2.COLOR_GRAY2BGR)
            elif a.shape[2]==3: a = cv2.cvtColor(a, cv2.COLOR_RGB2BGR)
            return self.tf(cv2.cvtColor(preprocess_image(a, size=IMAGE_SIZE), cv2.COLOR_BGR2RGB))

    TTA_LIST = [
        ("orig",     None),
        ("hflip",    [transforms.RandomHorizontalFlip(p=1.0)]),
        ("vflip",    [transforms.RandomVerticalFlip(p=1.0)]),
        ("rot90",    [transforms.RandomRotation((90,90))]),
        ("rot180",   [transforms.RandomRotation((180,180))]),
        ("rot270",   [transforms.RandomRotation((270,270))]),
        ("hf+r90",   [transforms.RandomHorizontalFlip(p=1.0), transforms.RandomRotation((90,90))]),
        ("bright+",  [transforms.ColorJitter(brightness=(1.15,1.15))]),
        ("bright-",  [transforms.ColorJitter(brightness=(0.85,0.85))]),
        ("crop",     [transforms.CenterCrop(200), transforms.Resize(224)]),
    ]

    log("[2] Load model")
    model = DRModel(num_classes=NUM_CLASSES, hidden_dim=512, dropout_rate=0.3,
                    freeze_backbone=True, pretrained=True).to(DEVICE)
    ckpt = torch.load(str(BEST_MODEL_PATH), map_location=DEVICE, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    log(f"  Loaded epoch={ckpt.get('epoch','?')} val_acc={ckpt.get('val_acc',0):.4f}")

    def run_tta(split_name, split_dir):
        log(f"\n=== {split_name} TTA ({len(TTA_LIST)} views) ===")
        base = ImageFolder(str(split_dir))
        labels = [s[1] for s in base.samples]
        n = len(labels)
        log(f"  {n} samples")
        all_probs = np.zeros((n, NUM_CLASSES), dtype=np.float64)

        for i, (name, extra) in enumerate(TTA_LIST):
            tf = Tf(extra)
            ds = ImageFolder(str(split_dir), transform=tf)
            ld = DataLoader(ds, BS, shuffle=False, num_workers=0)
            probs = []
            with torch.no_grad():
                for x, _ in ld:
                    x = x.to(DEVICE)
                    probs.append(F.softmax(model(x), dim=1).cpu().numpy())
            probs = np.concatenate(probs, axis=0)
            all_probs += probs
            preds = np.argmax(all_probs, axis=1)
            acc = accuracy_score(labels, preds)
            f1 = f1_score(labels, preds, average="weighted", zero_division=0)
            log(f"  TTA {i+1:2d}/{len(TTA_LIST)} {name:10s} acc={acc:.4f} f1={f1:.4f}")

        final_preds = np.argmax(all_probs, axis=1)
        acc = accuracy_score(labels, final_preds)
        f1 = f1_score(labels, final_preds, average="weighted", zero_division=0)
        log(f"\n  {split_name} FINAL: acc={acc:.4f} f1={f1:.4f}")
        report = classification_report(labels, final_preds, target_names=list(CLASS_NAMES.values()), zero_division=0)
        log(report)
        return acc, f1

    t0 = time.time()
    test_acc, test_f1 = run_tta("Test", DATASET_DIR/"test")
    val_acc, val_f1 = run_tta("Val", DATASET_DIR/"val")
    dt = time.time() - t0

    log("\n" + "="*55)
    log(f"  Val  TTA-{len(TTA_LIST)}: acc={val_acc:.4f} f1={val_f1:.4f}")
    log(f"  Test TTA-{len(TTA_LIST)}: acc={test_acc:.4f} f1={test_f1:.4f}")
    log(f"  Time: {dt:.0f}s")
    b = max(val_acc, test_acc)
    if b >= 0.90: log("  >>> 90%+ ACHIEVED <<<")
    elif b >= 0.85: log("  >>> 85%+ achieved <<<")
    elif b >= 0.80: log("  >>> 80%+ achieved <<<")
    log("="*55)

except Exception as e:
    log(f"ERROR: {e}")
    log(traceback.format_exc())
finally:
    LOG.close()
