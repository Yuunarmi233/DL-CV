"""03-03: train random-initialized ResNet18 on the complete train split for 1 epoch.

Run from bone_marrow_tl project root:
    python -m scripts.check_train_epoch

Engineering check only. No validation, checkpoints, or formal E0/E1 comparison.
"""

from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from src.datasets import BoneMarrowDataset
from src.engine import train_one_epoch
from src.image_transforms import build_transform
from src.models import build_resnet18


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SPLIT_CSV = PROJECT_ROOT / "data/splits/focus4_split_seed42.csv"
IMAGE_ROOT = PROJECT_ROOT / "data/bone_marrow_cell_dataset"

BATCH_SIZE = 16
NUM_CLASSES = 4
LEARNING_RATE = 1e-4  # Engineering check only; not fixed formal experiment hyperparameters.
EXPECTED_TRAIN_SAMPLES = 21489


def main() -> None:
    torch.manual_seed(42)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    dataset = BoneMarrowDataset(
        split_csv=SPLIT_CSV,
        image_root=IMAGE_ROOT,
        split="train",
        transform=build_transform("train"),
    )
    assert len(dataset) == EXPECTED_TRAIN_SAMPLES

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        drop_last=False,
        pin_memory=False,
    )

    model = build_resnet18(pretrained=False, num_classes=NUM_CLASSES).to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=0.0
    )

    print("Device:", device)
    print("Train samples:", len(dataset))
    print("Train batches:", len(loader))
    print("Epochs: 1")
    print("Model initialization: random (no pretrained weights)")

    result = train_one_epoch(
        model=model,
        loader=loader,
        loss_fn=loss_fn,
        optimizer=optimizer,
        device=device,
        log_interval=100,
    )

    assert result["samples"] == len(dataset), "Not all train samples were processed"
    assert result["batches"] == len(loader), "Unexpected batch count"

    print("\n========== ONE-EPOCH TRAINING RESULT ==========")
    print("Samples processed:", result["samples"])
    print("Batches processed:", result["batches"])
    print(f"Mean training loss: {result['mean_loss']:.6f}")
    print("One-epoch training check: PASS")


if __name__ == "__main__":
    main()
