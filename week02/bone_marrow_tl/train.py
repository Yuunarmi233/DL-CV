""" Formal paired E0 (scratch) / E1 (ImageNet) ResNet18 training.
Run from the bone_marrow_tl project root:
    python -u train.py --run-name E0/E1_Training_Experiment --max-epochs 30 --patience 5
"""

import argparse
import hashlib
import json
import math
import platform
import random
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torchvision
from torch import nn
from torch.utils.data import DataLoader

from src.checkpointing import save_training_checkpoint
from src.datasets import BoneMarrowDataset
from src.engine import train_one_epoch, validate_one_epoch
from src.evaluator import CLASS_NAMES
from src.image_transforms import (
    IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD, build_transform,
)
from src.models import build_resnet18
from src.training_log import append_jsonl

PROJECT_ROOT = Path(__file__).resolve().parent
SPLIT_CSV = PROJECT_ROOT / "data/splits/focus4_split_seed42.csv"
IMAGE_ROOT = PROJECT_ROOT / "data/bone_marrow_cell_dataset"
EXPECTED_TRAIN_SAMPLES = 21_489
EXPECTED_VAL_SAMPLES = 5_373


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a four-class ResNet18; select best epoch using validation Macro F1."
    )
    parser.add_argument("--run-name", type = str, default="Untitled")
    parser.add_argument("--experiment-id",
                        choices=("E0","E1"),
                        required= True,
                        help= "E0 = scratch backbone; E1 = ImageNet-1K V1 backbone"
                        )
    parser.add_argument("--max-epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=5,
                        help="Stop after this many consecutive epochs without a new best val Macro F1.")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    # 添加参数“--head--seed”使四分类头具有相同初始参数
    parser.add_argument("--head-seed", type=int, default=42,
                        help="Initialize the new four-class FC head identically in E0/E1.")
    parser.add_argument("--log-interval", type=int, default=200)
    parser.add_argument("--pretrained", action="store_true",
                        help="Use ImageNet weights. Do not use for Stage 03 scratch run.")
    args = parser.parse_args()

    # Only a single directory name is permitted, not an absolute or relative path.
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", args.run_name):
        parser.error("--run-name must contain only letters, digits, '_', '.', or '-'.")
    if args.run_name in {".", ".."}:
        parser.error("--run-name must not be '.' or '..'.")
    if args.max_epochs < 1 or args.patience < 1 or args.batch_size < 1:
        parser.error("--max-epochs, --patience and --batch-size must be positive.")
    if not (math.isfinite(args.lr) and args.lr > 0):
        parser.error("--lr must be a positive finite number.")
    if not (math.isfinite(args.weight_decay) and args.weight_decay >= 0):
        parser.error("--weight-decay must be a nonnegative finite number.")
    if args.seed < 0 or args.log_interval < 0:
        parser.error("--seed and --log-interval must be nonnegative.")
    return args


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)


def sha256_file(path: Path) -> str:
    sha256 = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            sha256.update(chunk)
    return sha256.hexdigest()


def main() -> None:
    args = parse_args()
    if not SPLIT_CSV.is_file() or not IMAGE_ROOT.is_dir():
        raise FileNotFoundError("Missing split CSV or image root; run from the existing project.")

    run_dir = PROJECT_ROOT / "outputs" / "runs" / args.run_name
    # Directory creation is delayed until inputs and model have been checked.
    best_path = run_dir / "best.pt"
    last_path = run_dir / "last.pt"
    history_path = run_dir / "history.jsonl"
    config_path = run_dir / "config.json"

    seed_everything(args.seed)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    train_dataset = BoneMarrowDataset(
        split_csv=SPLIT_CSV, image_root=IMAGE_ROOT,
        split="train", transform=build_transform("train"),
    )
    val_dataset = BoneMarrowDataset(
        split_csv=SPLIT_CSV, image_root=IMAGE_ROOT,
        split="val", transform=build_transform("val"),
    )
    if len(train_dataset) != EXPECTED_TRAIN_SAMPLES:
        raise RuntimeError(f"Unexpected train size: {len(train_dataset)}")
    if len(val_dataset) != EXPECTED_VAL_SAMPLES:
        raise RuntimeError(f"Unexpected validation size: {len(val_dataset)}")

    # A dedicated generator controls training-order randomness separately from
    # model initialization. num_workers=0 keeps the macOS data pipeline simple.
    train_generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True,
        num_workers=0, drop_last=False, pin_memory=False,
        generator=train_generator,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=0, drop_last=False, pin_memory=False,
    )

    model = build_resnet18(
        pretrained=args.pretrained, num_classes=len(CLASS_NAMES)
    )
    # ResNet18 construction consumes a different number of random draws for
    # E0 and E1. Recreate the task-specific classifier using an isolated CPU
    # RNG so E0/E1 start with EXACTLY the same FC weights and bias.
    # Backbone weights are left untouched; all parameters remain trainable.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(args.head_seed)
        model.fc = nn.Linear(model.fc.in_features, len(CLASS_NAMES))
    if not all(parameter.requires_grad for parameter in model.parameters()):
        raise RuntimeError("The formal comparison requires full-network training.")
    head_hash = hashlib.sha256()
    for name, parameter in model.fc.named_parameters():
        head_hash.update(name.encode("utf-8"))
        head_hash.update(parameter.detach().cpu().contiguous().numpy().tobytes())
    head_sha256 = head_hash.hexdigest()
    model = model.to(device)

    # Reset the ordinary RNG streams after constructing the two differently
    # initialized backbones. DataLoader shuffling has its own generator above.
    seed_everything(args.seed)

    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay,
    )

    run_config = {
        "purpose" :"formal_initialization_comparison" ,
        "run_name": args.run_name,
        "experiment_id": args.experiment_id,
        "model": "resnet18",
        "pretrained": args.pretrained,
        "pretrained_weights": "IMAGENET1K_V1" if args.pretrained else None,
        "num_classes": len(CLASS_NAMES),
        "class_names": list(CLASS_NAMES),
        "optimizer": "AdamW",
        "learning_rate": args.lr,
        "weight_decay": args.weight_decay,
        "batch_size": args.batch_size,
        "train_batches": len(train_loader),
        "val_batches": len(val_loader),
        "num_workers": 0,
        "drop_last": False,
        "pin_memory": False,
        "image_size": list(IMAGE_SIZE),
        "normalization_mean": list(IMAGENET_MEAN),
        "normalization_std": list(IMAGENET_STD),
        "train_augmentation": "random_horizontal_flip_p0.5+random_vertical_flip_p0.5",
        "max_epochs": args.max_epochs,
        "early_stopping_patience": args.patience,
        "best_checkpoint_rule": "strictly_higher_validation_macro_f1",
        "random_seed": args.seed,
        "train_samples": len(train_dataset),
        "val_samples": len(val_dataset),
        "split_csv": str(SPLIT_CSV.relative_to(PROJECT_ROOT)),
        "split_csv_sha256": sha256_file(SPLIT_CSV),
        "device": str(device),
        "torch_version": str(torch.__version__),
        "torchvision_version": str(torchvision.__version__),
        "python_version": platform.python_version(),
        "started_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "classifier_head_init_sha256": head_sha256,
        "test_set_used": False,
    }
    # Reject reused names: protect earlier model files and metrics.
    run_dir.mkdir(parents=True, exist_ok=False)
    config_path.write_text(
        json.dumps(run_config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    print(f"Device: {device}", flush=True)
    print(f"Run: {run_dir.relative_to(PROJECT_ROOT)}", flush=True)
    print(f"Initialization: {'ImageNet' if args.pretrained else 'scratch'}", flush=True)
    print(f"Train: {len(train_dataset)} samples / {len(train_loader)} batches", flush=True)
    print(f"Val: {len(val_dataset)} samples / {len(val_loader)} batches", flush=True)
    print(f"Max epochs: {args.max_epochs} | Early stopping patience: {args.patience}", flush=True)
    print("Best checkpoint criterion: validation Macro F1 | Test: NOT USED", flush=True)

    global_step = 0
    best_val_macro_f1: float | None = None
    best_epoch: int | None = None
    epochs_without_improvement = 0
    end_reason = "max_epochs_reached"
    final_epoch = 0

    for epoch in range(1, args.max_epochs + 1):
        start_time = time.perf_counter()
        print(f"\n========== EPOCH {epoch}/{args.max_epochs}: TRAIN ==========" , flush=True)
        train_result = train_one_epoch(
            model, train_loader, loss_fn, optimizer, device,
            log_interval=args.log_interval,
        )
        if train_result["samples"] != len(train_dataset):
            raise RuntimeError("Training sample count does not match the dataset.")
        if train_result["batches"] != len(train_loader):
            raise RuntimeError("Training batch count does not match the loader.")
        global_step += train_result["batches"]

        print(f"\n========== EPOCH {epoch}/{args.max_epochs}: VALIDATE ==========" , flush=True)
        val_result = validate_one_epoch(
            model, val_loader, loss_fn, device,
            log_interval=args.log_interval,
        )
        if val_result["samples"] != len(val_dataset):
            raise RuntimeError("Validation sample count does not match the dataset.")
        if val_result["batches"] != len(val_loader):
            raise RuntimeError("Validation batch count does not match the loader.")

        metrics = val_result["metrics"]
        macro_f1 = float(metrics["macro_f1"])
        if not (math.isfinite(macro_f1) and 0 <= macro_f1 <= 1):
            raise RuntimeError(f"Invalid validation Macro F1: {macro_f1}")
        pmo = metrics["per_class"]["PMO"]

        is_best = best_val_macro_f1 is None or macro_f1 > best_val_macro_f1
        if is_best:
            best_val_macro_f1 = macro_f1
            best_epoch = epoch
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        epoch_seconds = time.perf_counter() - start_time
        row = {
            "experiment_id":args.experiment_id,
            "event": "epoch_end",
            "epoch": epoch,
            "global_step": global_step,
            "train_loss": float(train_result["mean_loss"]),
            "val_loss": float(val_result["mean_loss"]),
            "val_accuracy": float(metrics["accuracy"]),
            "val_macro_f1": macro_f1,
            "val_per_class": metrics["per_class"],
            "pmo_precision": float(pmo["precision"]),
            "pmo_recall": float(pmo["recall"]),
            "pmo_f1": float(pmo["f1"]),
            "is_best": is_best,
            "best_epoch_so_far": best_epoch,
            "epochs_without_improvement": epochs_without_improvement,
            "epoch_seconds": round(epoch_seconds, 2),
            "learning_rate": float(optimizer.param_groups[0]["lr"]),
        }

        # Write both states before appending the durable per-epoch log.
        if is_best:
            save_training_checkpoint(
                best_path, model, optimizer,
                epoch_completed=epoch, global_step=global_step,
                best_val_macro_f1=best_val_macro_f1, run_config=run_config,
            )
        save_training_checkpoint(
            last_path, model, optimizer,
            epoch_completed=epoch, global_step=global_step,
            best_val_macro_f1=best_val_macro_f1, run_config=run_config,
        )
        append_jsonl(history_path, row)
        final_epoch = epoch

        print(
            f"Epoch {epoch} complete | train_loss={row['train_loss']:.6f} "
            f"val_loss={row['val_loss']:.6f} "
            f"val_acc={row['val_accuracy']:.6f} "
            f"val_macro_f1={macro_f1:.6f} pmo_f1={row['pmo_f1']:.6f} "
            f"new_best={is_best} best_epoch={best_epoch} "
            f"no_improve={epochs_without_improvement}/{args.patience}",
            flush=True,
        )

        if epochs_without_improvement >= args.patience:
            end_reason = "early_stopping"
            print(
                f"Early stopping: no new best val Macro F1 for "
                f"{args.patience} consecutive epochs.",
                flush=True,
            )
            break

    if best_epoch is None or best_val_macro_f1 is None:
        raise RuntimeError("No valid best checkpoint was selected.")

    # Final checks: the last file must match the final epoch, while best.pt
    # may belong to an earlier epoch. This DOES NOT read the test set.
    best_saved = torch.load(best_path, map_location="cpu", weights_only=True)
    last_saved = torch.load(last_path, map_location="cpu", weights_only=True)
    assert best_saved["epoch_completed"] == best_epoch
    assert last_saved["epoch_completed"] == final_epoch
    assert math.isclose(
        float(best_saved["best_val_macro_f1"]), best_val_macro_f1,
        rel_tol=0, abs_tol=1e-12,
    )
    with history_path.open("r", encoding="utf-8") as file:
        history = [json.loads(line) for line in file if line.strip()]
    assert len(history) == final_epoch
    assert history[-1]["global_step"] == last_saved["global_step"]

    print("\n========== FULL TRAINING SUMMARY ==========", flush=True)
    print(f"Completed epochs: {final_epoch}", flush=True)
    print(f"Stop reason: {end_reason}", flush=True)
    print(f"Best epoch: {best_epoch}", flush=True)
    print(f"Best validation Macro F1: {best_val_macro_f1:.6f}", flush=True)
    print(f"Last global step: {global_step}", flush=True)
    print(f"Best checkpoint: {best_path.relative_to(PROJECT_ROOT)}", flush=True)
    print(f"Last checkpoint: {last_path.relative_to(PROJECT_ROOT)}", flush=True)
    print(f"JSONL: {history_path.relative_to(PROJECT_ROOT)} ({len(history)} rows)", flush=True)
    print("Training/validation/checkpoint/log checks: PASS", flush=True)
   


if __name__ == "__main__":
    main()
