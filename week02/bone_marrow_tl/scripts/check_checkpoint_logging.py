"""03-05A: check saving/restoring training state and appending a REAL batch log.

Run from the project root:
    python -m scripts.check_checkpoint_logging

Only ONE training batch is run. This is NOT a full epoch, and the log does
not contain validation metrics or any official experiment results.
"""

import json
import math
from datetime import datetime, timezone
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from src.checkpointing import load_training_checkpoint, save_training_checkpoint
from src.datasets import BoneMarrowDataset
from src.image_transforms import build_transform
from src.models import build_resnet18
from src.training_log import append_jsonl

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SPLIT_CSV = PROJECT_ROOT / "data/splits/focus4_split_seed42.csv"
IMAGE_ROOT = PROJECT_ROOT / "data/bone_marrow_cell_dataset"
CHECKPOINT_PATH = PROJECT_ROOT / "outputs/checkpoints/stage03_smoke_last.pt"
LOG_PATH = PROJECT_ROOT / "outputs/reports/stage03_checkpoint_smoke.jsonl"
BATCH_SIZE = 16
LEARNING_RATE = 1e-4
NUM_CLASSES = 4


def assert_optimizer_states_equal(first, second) -> None:
    """Check restored AdamW moments, step counters, and parameter groups."""
    first_state = first.state_dict()
    second_state = second.state_dict()
    assert first_state["param_groups"] == second_state["param_groups"]
    assert first_state["state"].keys() == second_state["state"].keys()
    assert first_state["state"], "No optimizer state was saved"

    for param_id, saved_values in first_state["state"].items():
        loaded_values = second_state["state"][param_id]
        assert saved_values.keys() == loaded_values.keys()
        for name, expected in saved_values.items():
            actual = loaded_values[name]
            if isinstance(expected, torch.Tensor):
                assert isinstance(actual, torch.Tensor)
                assert torch.equal(expected.detach().cpu(), actual.detach().cpu()), (
                    f"Optimizer state differs for parameter {param_id}: {name}"
                )
            else:
                assert expected == actual


def main() -> None:
    torch.manual_seed(42)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    dataset = BoneMarrowDataset(
        split_csv=SPLIT_CSV,
        image_root=IMAGE_ROOT,
        split="train",
        transform=build_transform("train"),
    )
    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        drop_last=False,
        pin_memory=False,
    )

    model = build_resnet18(pretrained=False, num_classes=NUM_CLASSES).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.0)
    loss_fn = nn.CrossEntropyLoss()

    # Exactly one REAL train batch. No validation or test samples are read.
    images, labels = next(iter(loader))
    images, labels = images.to(device), labels.to(device)
    model.train()
    optimizer.zero_grad(set_to_none=True)
    logits = model(images)
    loss = loss_fn(logits, labels)
    assert torch.isfinite(loss).item(), "Non-finite batch loss"
    loss.backward()
    optimizer.step()
    batch_loss = float(loss.item())

    # Only one batch has finished: zero FULL epochs and one optimizer step.
    save_training_checkpoint(
        CHECKPOINT_PATH,
        model,
        optimizer,
        epoch_completed=0,
        global_step=1,
        best_val_macro_f1=None,
        run_config={
            "purpose": "stage03_smoke_test_only",
            "model": "resnet18",
            "pretrained": False,
            "num_classes": NUM_CLASSES,
            "optimizer": "AdamW",
            "learning_rate": LEARNING_RATE,
            "batch_size": BATCH_SIZE,
            "split_csv": "data/splits/focus4_split_seed42.csv",
            "random_seed": 42,
        },
    )

    # Construct new objects to prove disk -> model + optimizer recovery works.
    restored_model = build_resnet18(pretrained=False, num_classes=NUM_CLASSES).to(device)
    restored_optimizer = torch.optim.AdamW(
        restored_model.parameters(), lr=LEARNING_RATE, weight_decay=0.0
    )
    metadata = load_training_checkpoint(CHECKPOINT_PATH, restored_model, restored_optimizer)

    assert metadata["epoch_completed"] == 0
    assert metadata["global_step"] == 1
    assert metadata["best_val_macro_f1"] is None
    assert metadata["run_config"]["purpose"] == "stage03_smoke_test_only"

    # Includes trainable weights AND BatchNorm buffers (running means/vars).
    saved_model_state = model.state_dict()
    loaded_model_state = restored_model.state_dict()
    assert saved_model_state.keys() == loaded_model_state.keys()
    for name, value in saved_model_state.items():
        assert torch.equal(value.detach().cpu(), loaded_model_state[name].detach().cpu()), (
            f"Model state differs at {name}"
        )

    assert_optimizer_states_equal(optimizer, restored_optimizer)

    # This is a genuine 1-BATCH result, NOT a made-up epoch or validation metric.
    record = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "event": "checkpoint_smoke_test",
        "epoch_completed": 0,
        "global_step": 1,
        "batch_loss": batch_loss,
        "learning_rate": LEARNING_RATE,
        "checkpoint": "outputs/checkpoints/stage03_smoke_last.pt",
        "model_restored_equal": True,
        "optimizer_restored_equal": True,
    }
    append_jsonl(LOG_PATH, record)

    with LOG_PATH.open("r", encoding="utf-8") as file:
        last_record = json.loads(list(file)[-1])
    assert last_record == record
    assert math.isfinite(last_record["batch_loss"])

    print("Device:", device)
    print("Training batches executed: 1 (smoke test only)")
    print(f"Single-batch loss: {batch_loss:.6f}")
    print("Checkpoint:", CHECKPOINT_PATH.relative_to(PROJECT_ROOT))
    print("Log:", LOG_PATH.relative_to(PROJECT_ROOT))
    print("Epochs completed: 0")

if __name__ == "__main__":
    main()