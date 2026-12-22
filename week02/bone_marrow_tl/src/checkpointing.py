"""Save and restore model + optimizer checkpoints for bone marrow training.

The epoch_completed field is the number of FULL epochs finished, not
an iteration/batch number. The smoke test therefore saves epoch_completed=0.
"""

import os
from pathlib import Path

import torch
from torch import nn
from torch.optim import Optimizer


def save_training_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: Optimizer,
    *,
    epoch_completed: int,
    global_step: int,
    best_val_macro_f1: float | None,
    run_config: dict,
) -> None:
    """Persist training state; replace the destination only after a successful save."""
    if epoch_completed < 0 or global_step < 0:
        raise ValueError("epoch_completed and global_step must be nonnegative")

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(path.name + ".tmp")

    checkpoint = {
        "format_version": 1,
        "epoch_completed": epoch_completed,
        "global_step": global_step,
        "best_val_macro_f1": best_val_macro_f1,
        "run_config": run_config,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
    }

    try:
        torch.save(checkpoint, temporary_path)
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)


def load_training_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: Optimizer,
) -> dict:
    """Restore the same model/optimizer architecture; return run metadata.

    Construct the model on its target device and construct its optimizer BEFORE
    calling this function. Model/optimizer states are loaded onto that device.
    """
    checkpoint = torch.load(Path(path), map_location="cpu", weights_only=True)

    if checkpoint["format_version"] != 1:
        raise ValueError("Unsupported checkpoint format_version")

    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    return {
        "epoch_completed": int(checkpoint["epoch_completed"]),
        "global_step": int(checkpoint["global_step"]),
        "best_val_macro_f1": checkpoint["best_val_macro_f1"],
        "run_config": checkpoint["run_config"],
    }
