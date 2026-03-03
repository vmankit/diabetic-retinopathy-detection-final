"""
Lightweight training runner that avoids heavy imports upfront.
Usage: python train_real.py
"""
import os, sys, signal, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Ignore SIGINT during imports (avoids KeyboardInterrupt during scipy load)
original_handler = signal.getsignal(signal.SIGINT)
signal.signal(signal.SIGINT, signal.SIG_IGN)

print("[1/8] Setting seed...")
from utils.seed import set_global_seed
set_global_seed(42)

print("[2/8] Importing modules...")
from config import DATASET_DIR, ensure_dirs, get_device, BEST_MODEL_PATH
ensure_dirs()

from preprocessing.pipeline import get_train_transform, get_val_transform
from data.dataset_loader import DatasetLoader
from model.resnet_model import DRModel

# Heavy imports
from training.trainer import Trainer
from training.evaluate import Evaluator

# Restore signal handler
signal.signal(signal.SIGINT, original_handler)

print("[3/8] Loading dataset...")
train_tf = get_train_transform()
val_tf = get_val_transform()

loader = DatasetLoader(
    dataset_dir=DATASET_DIR,
    batch_size=16,
    num_workers=0,
    train_transform=train_tf,
    val_transform=val_tf,
).load()

train_loader, val_loader, test_loader = loader.get_dataloaders()
loader.save_class_indices()
class_weights = loader.compute_class_weights()

print("[4/8] Creating model...")
model = DRModel.from_config()

print("[5/8] Training (15 epochs)...")
trainer = Trainer.from_config(
    model=model,
    train_loader=train_loader,
    val_loader=val_loader,
    class_weights=class_weights,
)
trainer.num_epochs = 15
training_logs = trainer.train()

print("[6/8] Evaluating on test set...")
if test_loader is not None:
    best_model = DRModel.load_trained()
    evaluator = Evaluator(best_model, test_loader)
    metrics = evaluator.evaluate()
    evaluator.plot_confusion_matrix()

print("[7/8] Plotting training curves...")
Evaluator.plot_training_curves(training_logs)
Evaluator.detect_overfitting(training_logs)

print("[8/8] Grad-CAM validation...")
try:
    import random
    from model.gradcam import validate_gradcam
    best_model = DRModel.load_trained()
    test_dir = DATASET_DIR / "test"
    if test_dir.is_dir():
        all_imgs = list(test_dir.rglob("*.png")) + list(test_dir.rglob("*.jpg")) + list(test_dir.rglob("*.jpeg"))
        if len(all_imgs) >= 3:
            sample = random.sample(all_imgs, 3)
            validate_gradcam(best_model, [str(p) for p in sample], device=get_device())
except Exception as e:
    print(f"Grad-CAM skipped: {e}")

print("\n=== Pipeline complete. Artifacts in model_artifacts/ ===")
