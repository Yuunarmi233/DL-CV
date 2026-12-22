"""Stage 03-05B-2: run consecutive training + validation epochs.

Run from the bone_marrow_tl project root:
    python -u -m scripts.check_multi_epoch

Engineering check only: no test data, checkpoints, or structured JSONL log.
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

NUM_EPOCHS = 3  # Engineering check, not a formal training budget.
BATCH_SIZE = 16
NUM_CLASSES = 4
LEARNING_RATE = 1e-4
RANDOM_SEED = 42
LOG_INTERVAL = 200

EXPECTED_TRAIN_SAMPLES = 21489
EXPECTED_VAL_SAMPLES = 5373
EXPECTED_VAL_SUPPORT = {"BLA": 1916, "PMO": 1919, "MYB": 1049, "MMZ": 489}


def main() -> None:
    torch.manual_seed(RANDOM_SEED)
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

    # Construct model AND optimizer outside the epoch loop; both persist.
    model = build_resnet18(pretrained=False, num_classes=NUM_CLASSES).to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=0.0
    )

    history: list[dict] = []
    global_step = 0

    print("Device:", device, flush=True)
    print("Initialization: random (no ImageNet weights)", flush=True)
    print(f"Epochs: {NUM_EPOCHS} | batch size: {BATCH_SIZE}", flush=True)
    print(f"Train samples/batches: {len(train_dataset)}/{len(train_loader)}", flush=True)
    print(f"Val samples/batches: {len(val_dataset)}/{len(val_loader)}", flush=True)

    for epoch in range(1, NUM_EPOCHS + 1):
        print(f"\n========== EPOCH {epoch}/{NUM_EPOCHS}: TRAIN ==========", flush=True)
        fc_before_train = model.fc.weight.detach().clone()

        train_result = train_one_epoch(
            model=model,            loader=train_loader,
            loss_fn=loss_fn,
            optimizer=optimizer,
            device=device,
            log_interval=LOG_INTERVAL,
        )
        assert train_result["samples"] == len(train_dataset)
        assert train_result["batches"] == len(train_loader)
        assert math.isfinite(train_result["mean_loss"])
        assert not torch.equal(model.fc.weight.detach(), fc_before_train), (
            f"FC weights were not updated in epoch {epoch}"
        )

        global_step += train_result["batches"]
        # AdamW retains its step counter when the same optimizer is reused.
        fc_optimizer_step = int(optimizer.state[model.fc.weight]["step"].item())
        assert fc_optimizer_step == global_step, (
            f"AdamW step counter {fc_optimizer_step} != expected {global_step}"
        )
        fc_before_val = model.fc.weight.detach().clone()
        bn_before_val = model.bn1.running_mean.detach().clone()

        print(f"\n========== EPOCH {epoch}/{NUM_EPOCHS}: VALIDATE ==========", flush=True)
        val_result = validate_one_epoch(
            model=model,
            loader=val_loader,
            loss_fn=loss_fn,
            device=device,
            log_interval=LOG_INTERVAL,
        )
        assert val_result["samples"] == len(val_dataset)
        assert val_result["batches"] == len(val_loader)
        assert math.isfinite(val_result["mean_loss"])
        assert torch.equal(model.fc.weight.detach(), fc_before_val), (
            f"FC weights changed during validation in epoch {epoch}"
        )
        assert torch.equal(model.bn1.running_mean.detach(), bn_before_val), (
            f"BatchNorm statistics changed during validation in epoch {epoch}"
        )

        metrics = val_result["metrics"]
        assert 0.0 <= metrics["accuracy"] <= 1.0
        assert 0.0 <= metrics["macro_f1"] <= 1.0
        for name, expected_support in EXPECTED_VAL_SUPPORT.items():
            values = metrics["per_class"][name]
            assert values["support"] == expected_support
            assert all(0.0 <= values[k] <= 1.0 for k in ("precision", "recall", "f1"))

        pmo = metrics["per_class"]["PMO"]
        row = {
            "epoch": epoch,
            "global_step": global_step,
            "train_loss": train_result["mean_loss"],
            "val_loss": val_result["mean_loss"],
            "val_accuracy": metrics["accuracy"],
            "val_macro_f1": metrics["macro_f1"],
            "pmo_precision": pmo["precision"],
            "pmo_recall": pmo["recall"],
            "pmo_f1": pmo["f1"],
        }
        history.append(row)

        print(f"\nEpoch {epoch} complete | global_step={global_step}", flush=True)
        print(
            f"Train Loss={row['train_loss']:.6f} | Val Loss={row['val_loss']:.6f} | "
            f"Val Acc={row['val_accuracy']:.6f} | Macro F1={row['val_macro_f1']:.6f}",
            flush=True,
        )
        print(
            f"PMO: Precision={row['pmo_precision']:.6f} | "
            f"Recall={row['pmo_recall']:.6f} | F1={row['pmo_f1']:.6f}",
            flush=True,
        )
        print("Train updates + unchanged validation state: PASS", flush=True)

    assert len(history) == NUM_EPOCHS
    assert global_step == NUM_EPOCHS * len(train_loader)

    print("\n========== THREE-EPOCH SUMMARY ==========", flush=True)
    print("Epoch  Steps  Train Loss  Val Loss   Val Acc   Macro F1   PMO F1")
    for row in history:
        print(
            f"{row['epoch']:>5}  {row['global_step']:>5}  "
            f"{row['train_loss']:>10.6f}  {row['val_loss']:>8.6f}  "
            f"{row['val_accuracy']:>8.6f}  {row['val_macro_f1']:>9.6f}  "
            f"{row['pmo_f1']:>7.6f}"
        )

    best_row = max(history, key=lambda item: item["val_macro_f1"])
    print(
        f"Highest observed validation Macro F1: epoch {best_row['epoch']} "
        f"({best_row['val_macro_f1']:.6f}; NOT saved to disk)",
        flush=True,
    )
    print("\nLast-epoch per-class validation metrics:")
    print("Class  Precision  Recall     F1     Support")
    # The final validation result corresponds to the final (third) epoch.
    for name in CLASS_NAMES:
        values = val_result["metrics"]["per_class"][name]
        print(
            f"{name:4}   {values['precision']:.4f}    "
            f"{values['recall']:.4f}    {values['f1']:.4f}    {values['support']}"
        )

    print("\nMulti-epoch training and validation check: PASS", flush=True)
    print("Note: engineering run only; no test set, checkpoint, or JSONL log used.")


if __name__ == "__main__":
    main()
