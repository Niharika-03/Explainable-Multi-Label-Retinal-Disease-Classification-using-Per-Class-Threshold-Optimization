
import os
import sys
import yaml
import torch
import numpy as np
import pandas as pd

from torch.utils.data import DataLoader

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE_DIR, "src"))

from models import get_model
from dataset import RFMiDDataset, get_transforms
from metrics import optimize_thresholds


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

DEVICE = torch.device("cpu")

with open(
    os.path.join(BASE_DIR, "configs", "config.yaml"),
    "r",
    encoding="utf-8"
) as file:
    config = yaml.safe_load(file)

NUM_CLASSES = int(config["num_classes"])
IMG_SIZE = int(config["img_size"])

CHECKPOINT_DIR = os.path.join(
    BASE_DIR, "outputs", "checkpoints"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR, "outputs", "thresholds"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

MODEL_CONFIGS = {
    "mobilenet_v3_bce": ("mobilenet_v3", "bce"),
    "mobilenet_v3_focal": ("mobilenet_v3", "focal"),
    "swin_tiny_bce": ("swin_tiny", "bce"),
    "swin_tiny_focal": ("swin_tiny", "focal")
}


# --------------------------------------------------
# VALIDATION DATASET
# --------------------------------------------------

val_csv = os.path.join(BASE_DIR, config["val_csv"])

val_image_dir = os.path.join(
    BASE_DIR,
    "data",
    "Evaluation_Set",
    "Validation"
)

if not os.path.isfile(val_csv):
    raise FileNotFoundError(val_csv)

if not os.path.isdir(val_image_dir):
    raise FileNotFoundError(val_image_dir)

_, val_transform = get_transforms(IMG_SIZE)

dataset = RFMiDDataset(
    csv_file=val_csv,
    img_dir=val_image_dir,
    transform=val_transform
)

DISEASES = dataset.label_cols

if len(DISEASES) != NUM_CLASSES:
    raise ValueError(
        f"Expected {NUM_CLASSES} labels, found {len(DISEASES)}"
    )

if len(dataset) == 0:
    raise ValueError("Validation dataset is empty.")

loader = DataLoader(
    dataset,
    batch_size=int(config["batch_size"]),
    shuffle=False,
    num_workers=0
)

print("=" * 65)
print("RFMiD — VALIDATION THRESHOLD PREPARATION")
print("=" * 65)
print(f"Validation images: {len(dataset)}")
print(f"Disease labels: {NUM_CLASSES}")
print(f"Device: {DEVICE}")
print(f"Batch size: {config['batch_size']}")
print("=" * 65)


# --------------------------------------------------
# PROCESS EACH MODEL CONFIGURATION
# --------------------------------------------------

for model_key, (model_name, loss_type) in MODEL_CONFIGS.items():

    print(f"\n[{model_key}]")

    checkpoint_path = os.path.join(
        CHECKPOINT_DIR,
        f"{model_name}_{loss_type}_best.pth"
    )

    cache_path = os.path.join(
        OUTPUT_DIR,
        f"{model_key}_thresholds.npz"
    )

    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(
            f"Checkpoint missing: {checkpoint_path}"
        )

    model = get_model(
        model_name,
        num_classes=NUM_CLASSES,
        pretrained=False
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE,
        weights_only=True
    )

    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        checkpoint = checkpoint["state_dict"]

    model.load_state_dict(checkpoint)
    model.to(DEVICE)
    model.eval()

    all_probs = []
    all_targets = []

    try:
        with torch.no_grad():

            for batch_index, (images, labels) in enumerate(loader, start=1):

                images = images.to(DEVICE)

                logits = model(images)

                probabilities = torch.sigmoid(logits)

                all_probs.append(
                    probabilities.cpu().numpy()
                )

                all_targets.append(
                    labels.numpy()
                )

                if batch_index % 20 == 0 or batch_index == len(loader):
                    print(
                        f"  Processed {batch_index}/{len(loader)} batches"
                    )

        val_probs = np.concatenate(all_probs, axis=0)
        val_targets = np.concatenate(all_targets, axis=0)

        if val_probs.shape != (len(dataset), NUM_CLASSES):
            raise ValueError(
                f"Unexpected prediction shape: {val_probs.shape}"
            )

        thresholds = np.asarray(
            optimize_thresholds(val_targets, val_probs),
            dtype=np.float32
        )

        if thresholds.shape != (NUM_CLASSES,):
            raise ValueError(
                f"Unexpected threshold shape: {thresholds.shape}"
            )

        if not np.all(np.isfinite(thresholds)):
            raise ValueError("Invalid threshold values detected.")

        np.savez_compressed(
            cache_path,
            thresholds=thresholds,
            diseases=np.asarray(DISEASES, dtype=str)
        )

        print(f"  Saved: {cache_path}")
        print(
            f"  Threshold range: "
            f"{thresholds.min():.3f} to {thresholds.max():.3f}"
        )

    finally:
        del model

        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# --------------------------------------------------
# FINAL VERIFICATION
# --------------------------------------------------

print("\n" + "=" * 65)
print("THRESHOLD CACHE VERIFICATION")
print("=" * 65)

for model_key in MODEL_CONFIGS:

    cache_path = os.path.join(
        OUTPUT_DIR,
        f"{model_key}_thresholds.npz"
    )

    if not os.path.isfile(cache_path):
        raise FileNotFoundError(
            f"Threshold cache was not created: {model_key}"
        )

    saved = np.load(cache_path, allow_pickle=False)

    thresholds = saved["thresholds"]
    diseases = saved["diseases"].tolist()

    saved.close()

    if thresholds.shape != (NUM_CLASSES,):
        raise ValueError(f"Invalid threshold count: {model_key}")

    if diseases != DISEASES:
        raise ValueError(f"Disease order mismatch: {model_key}")

    print(
        f"OK | {model_key} | "
        f"{len(thresholds)} thresholds"
    )

print("\nAll four validation threshold files are ready.")
print("No test-set data was used.")
