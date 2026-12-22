"""Stage 03-05B-1: train ONE full epoch, then validate the SAME ResNet18.

Run from the bone_marrow_tl project root:
    python -u -m scripts.check_train_validate

Engineering check only: no test set, checkpoint, or formal E0/E1 experiment.
"""

import math
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from src.datasets import BoneMarrowDataset
from src.engine import train_one_epoch, validate_one_epoch
from src.evaluator import CLASS_NAMES
from src.image_transforms import build_transform
from src.models import build_resnet18


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SPLIT_CSV = PROJECT_ROOT / "data/splits/focus4_split_seed42.csv"
IMAGE_ROOT = PROJECT_ROOT / "data/bone_marrow_cell_dataset"

BATCH_SIZE = 16
NUM_CLASSES = 4
LEARNING_RATE = 1e-4  # Engineering check only; not a fixed formal setting.
EXPECTED_TRAIN_SAMPLES = 21489
EXPECTED_VAL_SAMPLES = 5373
EXPECTED_VAL_SUPPORT = {"BLA": 1916, "PMO": 1919, "MYB": 1049, "MMZ": 489}


def main() -> None:
    torch.manual_seed(42)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    train_dataset = BoneMarrowDataset(
        split_csv=SPLIT_CSV,
        image_root=IMAGE_ROOT,
        split="train",
        transform=build_transform("train"),
    )
    val_dataset = BoneMarrowDataset(
        split_csv=SPLIT_CSV,
        image_root=IMAGE_ROOT,
        split="val",
        transform=build_transform("val"),
    )
    assert len(train_dataset) == EXPECTED_TRAIN_SAMPLES
    assert len(val_dataset) == EXPECTED_VAL_SAMPLES

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        drop_last=False,
        pin_memory=False,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        drop_last=False,
        pin_memory=False,
    )

    # Construct the model only ONCE. Both stages share this exact object.
    model = build_resnet18(pretrained=False, num_classes=NUM_CLASSES).to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=0.0
    )

    fc_before_train = model.fc.weight.detach().clone()

    print("Device:", device, flush=True)
    print("Model initialization: random (no pretrained weights)", flush=True)
    print("Train samples/batches:", len(train_dataset), len(train_loader), flush=True)
    print("Val samples/batches:", len(val_dataset), len(val_loader), flush=True)
    print("Epochs: 1 | Same model for train and val", flush=True)

    print("\n========== TRAIN: EPOCH 1 ==========", flush=True)
    train_result = train_one_epoch(
        model=model,
        loader=train_loader,
        loss_fn=loss_fn,
        optimizer=optimizer,
        device=device,
        log_interval=100,
    )
    assert train_result["samples"] == len(train_dataset)
    assert train_result["batches"] == len(train_loader)
    assert math.isfinite(train_result["mean_loss"])
    assert not torch.equal(model.fc.weight.detach(), fc_before_train), (
        "FC weights did not change during training"
    )
    print(f"Train mean loss: {train_result['mean_loss']:.6f}", flush=True)

    # Snapshot immediately AFTER training. Validation must leave these unchanged.
    fc_before_val = model.fc.weight.detach().clone()
    bn_mean_before_val = model.bn1.running_mean.detach().clone()

    print("\n========== VALIDATE: SAME MODEL ==========", flush=True)
    val_result = validate_one_epoch(
        model=model,
        loader=val_loader,
        loss_fn=loss_fn,
        device=device,
        log_interval=100,
    )
    assert val_result["samples"] == len(val_dataset)
    assert val_result["batches"] == len(val_loader)
    assert math.isfinite(val_result["mean_loss"])
    assert torch.equal(model.fc.weight.detach(), fc_before_val), (
        "FC weights changed during validation"
    )
    assert torch.equal(model.bn1.running_mean.detach(), bn_mean_before_val), (
        "BatchNorm running mean changed during validation"
    )

    metrics = val_result["metrics"]
    assert 0.0 <= metrics["accuracy"] <= 1.0
    assert 0.0 <= metrics["macro_f1"] <= 1.0
    for class_name, expected_support in EXPECTED_VAL_SUPPORT.items():
        assert metrics["per_class"][class_name]["support"] == expected_support

    print("\n========== ONE-EPOCH TRAIN + VALIDATION RESULT ==========", flush=True)
    print("Training samples:", train_result["samples"])
    print("Training batches:", train_result["batches"])
    print("Validation samples:", val_result["samples"])
    print("Validation batches:", val_result["batches"])
    print(f"Train mean loss: {train_result['mean_loss']:.6f}")
    print(f"Validation mean loss: {val_result['mean_loss']:.6f}")
    print(f"Validation accuracy: {metrics['accuracy']:.6f}")
    print(f"Validation macro F1: {metrics['macro_f1']:.6f}")
    print("\nClass  Precision  Recall     F1     Support")
    for class_name in CLASS_NAMES:
        values = metrics["per_class"][class_name]
        print(
            f"{class_name:4}   {values['precision']:.4f}    "
            f"{values['recall']:.4f}    {values['f1']:.4f}    "
            f"{values['support']}"
        )
    print("\nFC weights updated during train: PASS")
    print("FC weights unchanged during val: PASS")
    print("BatchNorm running mean unchanged during val: PASS")
    print("One-epoch train + validation check: PASS")
    print("Note: engineering run only; no test set or checkpoint used.")


if __name__ == "__main__":
    main()