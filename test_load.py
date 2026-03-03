import sys, io, os, traceback
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")
try:
    import torch
    from config import BEST_MODEL_PATH, NUM_CLASSES, get_device
    from model.resnet_model import DRModel
    DEVICE = get_device()
    print("Creating model...")
    model = DRModel(num_classes=NUM_CLASSES, hidden_dim=512, dropout_rate=0.3,
                    freeze_backbone=True, pretrained=True).to(DEVICE)
    print("Loading checkpoint...")
    ckpt = torch.load(str(BEST_MODEL_PATH), map_location=DEVICE, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    print(f"OK epoch={ckpt.get('epoch','?')} val_acc={ckpt.get('val_acc','?')}")

    from torchvision.datasets import ImageFolder
    from config import DATASET_DIR
    ds = ImageFolder(str(DATASET_DIR/"test"))
    print(f"Test samples: {len(ds)}")
    print("ALL OK")
except Exception as e:
    traceback.print_exc()
    print(f"ERROR: {e}")
