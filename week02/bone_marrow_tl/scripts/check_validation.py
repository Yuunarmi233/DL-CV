"""03-04: evaluate a random-initialized ResNet18 on the validation split.

Run from the bone_marrow_tl project root:
    python -m scripts.check_validation

Engineering check ONLY. No training, checkpointing, or test-set access.
Metrics of an untrained model do not indicate classification performance.
"""

import math
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from src.datasets import BoneMarrowDataset
from src.engine import validate_one_epoch
from src.evaluator import CLASS_NAMES
from src.image_transforms import build_transform
from src.models import build_resnet18

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SPLIT_CSV = PROJECT_ROOT / "data/splits/focus4_split_seed42.csv"
IMAGE_ROOT = PROJECT_ROOT / "data/bone_marrow_cell_dataset"
BATCH_SIZE = 16
EXPECTED_VAL_SAMPLES = 5373
EXPECTED_CLASS_COUNTS = {"BLA": 1916, "PMO": 1919, "MYB": 1049, "MMZ": 489}


def main() -> None:
    torch.manual_seed(42)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    dataset = BoneMarrowDataset(
        split_csv=SPLIT_CSV,
        image_root=IMAGE_ROOT,
        split="val",
        transform=build_transform("val"),
    )
    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        drop_last=False,
        pin_memory=False,
    )
    model = build_resnet18(pretrained=False, num_classes=4).to(device)
    loss_fn = nn.CrossEntropyLoss()

    # Verify that validation cannot change model weights or BatchNorm statistics.
    fc_before = model.fc.weight.detach().clone()
    bn_mean_before = model.bn1.running_mean.detach().clone()

    print("Device:", device)
    print("Split: val (train and test are NOT read)")
    print("Model initialization: random (UNTRAINED)")
    print("Validation samples:", len(dataset))
    print("Validation batches:", len(loader))

    result = validate_one_epoch(model, loader, loss_fn, device, log_interval=100)

    assert result["samples"] == len(dataset) == EXPECTED_VAL_SAMPLES
    assert result["batches"] == len(loader)
    assert math.isfinite(result["mean_loss"])
    assert 0 <= result["metrics"]["accuracy"] <= 1
    assert 0 <= result["metrics"]["macro_f1"] <= 1
    assert torch.equal(model.fc.weight.detach(), fc_before), "Model weights changed!"
    assert torch.equal(model.bn1.running_mean.detach(), bn_mean_before), "BN statistics changed!"

    for name, expected_count in EXPECTED_CLASS_COUNTS.items():
        assert result["metrics"]["per_class"][name]["support"] == expected_count, (
            f"Wrong validation count for {name}"
        )

    metrics = result["metrics"]
    print("\n========== VALIDATION CHECK RESULT ==========")
    print("Samples processed:", result["samples"])
    print("Batches processed:", result["batches"])
    print(f"Mean validation loss: {result['mean_loss']:.6f}")
    print(f"Accuracy: {metrics['accuracy']:.6f}")
    print(f"Macro F1: {metrics['macro_f1']:.6f}")
    print("\nClass  Precision  Recall     F1     Support")
    for name in CLASS_NAMES:
        s = metrics["per_class"][name]
        print(f"{name:4}   {s['precision']:.4f}    {s['recall']:.4f}    {s['f1']:.4f}    {s['support']}")
    print("\nModel weights unchanged: PASS")
    print("BatchNorm running mean unchanged: PASS")
    print("Validation checks: PASS")
    print("Note: these metrics come from an UNTRAINED model; not a research result.")


if __name__ == "__main__":
    main()
