"""Stage 03-05B-3: integrate epoch training, validation, checkpoints, and JSONL.

From the bone_marrow_tl project root:
    python -u -m scripts.check_training_persistence

Engineering check only. No test set, no ImageNet weights, no automatic resume.
To protect earlier results, the script refuses to overwrite its output files.
"""

import json
import math
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from src.checkpointing import save_training_checkpoint
from src.datasets import BoneMarrowDataset
from src.engine import train_one_epoch, validate_one_epoch
from src.image_transforms import build_transform
from src.models import build_resnet18
from src.training_log import append_jsonl

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SPLIT_CSV = PROJECT_ROOT / "data/splits/focus4_split_seed42.csv"
IMAGE_ROOT = PROJECT_ROOT / "data/bone_marrow_cell_dataset"

LAST_PATH = PROJECT_ROOT / "outputs/checkpoints/stage03_loop_last.pt"
BEST_PATH = PROJECT_ROOT / "outputs/checkpoints/stage03_loop_best.pt"
LOG_PATH = PROJECT_ROOT / "outputs/metrics/stage03_loop_history.jsonl"

NUM_EPOCHS = 3
BATCH_SIZE = 16
NUM_CLASSES = 4
LEARNING_RATE = 1e-4
RANDOM_SEED = 42
LOG_INTERVAL = 200
EXPECTED_TRAIN_SAMPLES = 21489
EXPECTED_VAL_SAMPLES = 5373


def main() -> None:
    # Refuse to silently overwrite checkpoints or mix logs from two runs.
    existing = [p for p in (LAST_PATH, BEST_PATH, LOG_PATH) if p.exists()]
    if existing:
        raise FileExistsError(
            "Previous stage03 loop outputs already exist: "
            + ", ".join(str(p.relative_to(PROJECT_ROOT)) for p in existing)
            + ". Rename/archive them before starting a new engineering run."
        )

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
        train_dataset, batch_size=BATCH_SIZE, shuffle=True,
        num_workers=0, drop_last=False, pin_memory=False,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=0, drop_last=False, pin_memory=False,
    )

    # One model and one AdamW instance are retained across all epochs.
    model = build_resnet18(pretrained=False, num_classes=NUM_CLASSES).to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=0.0
    )

    run_config = {
        "purpose": "stage03_engineering_check_only",
        "model": "resnet18",
        "pretrained": False,
        "num_classes": NUM_CLASSES,
        "optimizer": "AdamW",
        "learning_rate": LEARNING_RATE,
        "weight_decay": 0.0,
        "batch_size": BATCH_SIZE,
        "epochs_planned": NUM_EPOCHS,
        "random_seed": RANDOM_SEED,
        "split_csv": "data/splits/focus4_split_seed42.csv",
        "best_checkpoint_rule": "strictly_higher_validation_macro_f1",
    }
    global_step = 0
    best_val_macro_f1: float | None = None
    best_epoch: int | None = None
    history: list[dict] = []

    print(f"Device: {device} | Epochs: {NUM_EPOCHS} | Batch size: {BATCH_SIZE}", flush=True)
    print(f"Train: {len(train_dataset)} images / {len(train_loader)} batches", flush=True)
    print(f"Val: {len(val_dataset)} images / {len(val_loader)} batches", flush=True)
    print("Initialization: random | Test set: NOT USED", flush=True)

    for epoch in range(1, NUM_EPOCHS + 1):
        print(f"\n========== EPOCH {epoch}: TRAIN ==========" , flush=True)
        fc_before_train = model.fc.weight.detach().clone()
        train_result = train_one_epoch(
            model, train_loader, loss_fn, optimizer, device, log_interval=LOG_INTERVAL
        )
        assert train_result["samples"] == len(train_dataset)
        assert train_result["batches"] == len(train_loader)
        assert math.isfinite(train_result["mean_loss"])
        assert not torch.equal(model.fc.weight.detach(), fc_before_train)

        global_step += train_result["batches"]
        adamw_step = int(optimizer.state[model.fc.weight]["step"].item())
        assert adamw_step == global_step, "AdamW step count and global_step differ"

        fc_before_val = model.fc.weight.detach().clone()
        bn_before_val = model.bn1.running_mean.detach().clone()
        print(f"\n========== EPOCH {epoch}: VALIDATE ==========" , flush=True)
        val_result = validate_one_epoch(
            model, val_loader, loss_fn, device, log_interval=LOG_INTERVAL
        )
        assert val_result["samples"] == len(val_dataset)
        assert val_result["batches"] == len(val_loader)
        assert math.isfinite(val_result["mean_loss"])
        assert torch.equal(model.fc.weight.detach(), fc_before_val)
        assert torch.equal(model.bn1.running_mean.detach(), bn_before_val)

        metrics = val_result["metrics"]
        macro_f1 = float(metrics["macro_f1"])
        assert math.isfinite(macro_f1) and 0.0 <= macro_f1 <= 1.0
        pmo = metrics["per_class"]["PMO"]
        is_best = best_val_macro_f1 is None or macro_f1 > best_val_macro_f1
        if is_best:
            best_val_macro_f1 = macro_f1
            best_epoch = epoch

        row = {
            "event": "epoch_end",
            "epoch": epoch,
            "global_step": global_step,
            "train_loss": float(train_result["mean_loss"]),
            "val_loss": float(val_result["mean_loss"]),
            "val_accuracy": float(metrics["accuracy"]),
            "val_macro_f1": macro_f1,
            "pmo_precision": float(pmo["precision"]),
            "pmo_recall": float(pmo["recall"]),
            "pmo_f1": float(pmo["f1"]),
            "is_best": is_best,
        }

        # Save the best epoch, always save the most recent epoch, then log.
        if is_best:
            save_training_checkpoint(
                BEST_PATH, model, optimizer,
                epoch_completed=epoch, global_step=global_step,
                best_val_macro_f1=best_val_macro_f1, run_config=run_config,
            )
        save_training_checkpoint(
            LAST_PATH, model, optimizer,
            epoch_completed=epoch, global_step=global_step,
            best_val_macro_f1=best_val_macro_f1, run_config=run_config,
        )
        append_jsonl(LOG_PATH, row)
        history.append(row)

        print(
            f"Epoch {epoch} | step={global_step} | train={row['train_loss']:.6f} "
            f"| val={row['val_loss']:.6f} | macro_f1={macro_f1:.6f} "
            f"| pmo_f1={row['pmo_f1']:.6f} | best_updated={is_best}",
            flush=True,
        )

    # Verify all three artifacts and inspect their basic stored metadata.
    assert len(history) == NUM_EPOCHS
    with LOG_PATH.open("r", encoding="utf-8") as file:
        logged_rows = [json.loads(line) for line in file if line.strip()]
    assert logged_rows == history, "JSONL readback differs from in-memory history"

    last_checkpoint = torch.load(LAST_PATH, map_location="cpu", weights_only=True)
    best_checkpoint = torch.load(BEST_PATH, map_location="cpu", weights_only=True)
    assert last_checkpoint["epoch_completed"] == NUM_EPOCHS
    assert last_checkpoint["global_step"] == NUM_EPOCHS * len(train_loader)
    assert best_checkpoint["epoch_completed"] == best_epoch
    assert best_checkpoint["best_val_macro_f1"] == best_val_macro_f1
    assert last_checkpoint["best_val_macro_f1"] == best_val_macro_f1

    print("\n========== PERSISTENCE SUMMARY ==========", flush=True)
    for row in history:
        print(
            f"Epoch {row['epoch']}: step={row['global_step']} "
            f"train={row['train_loss']:.6f} val={row['val_loss']:.6f} "
            f"macro_f1={row['val_macro_f1']:.6f} "
            f"pmo_f1={row['pmo_f1']:.6f} is_best={row['is_best']}",
            flush=True,
        )
    print(f"Best epoch: {best_epoch} (val Macro F1={best_val_macro_f1:.6f})", flush=True)
    print(f"Last checkpoint: {LAST_PATH.relative_to(PROJECT_ROOT)}", flush=True)
    print(f"Best checkpoint: {BEST_PATH.relative_to(PROJECT_ROOT)}", flush=True)
    print(f"JSONL: {LOG_PATH.relative_to(PROJECT_ROOT)}", flush=True)
    print("JSONL readback: PASS", flush=True)
    print("Checkpoint metadata: PASS", flush=True)
    print("Stage 03-05B-3: PASS", flush=True)
    print("Engineering run only; no test set or formal E0/E1 comparison.", flush=True)


if __name__ == "__main__":
    main()
