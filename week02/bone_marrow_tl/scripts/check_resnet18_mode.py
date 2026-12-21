"""Verify that a real DataLoader batch runs through scratch ResNet18."""

from pathlib import Path

import torch
from torch.utils.data import DataLoader

from src.datasets import BoneMarrowDataset
from src.image_transforms import build_transform
from src.models import build_resnet18


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SPLIT_CSV = PROJECT_ROOT / "data/splits/focus4_split_seed42.csv"
IMAGE_ROOT = PROJECT_ROOT / "data/bone_marrow_cell_dataset"
BATCH_SIZE = 16
NUM_CLASSES = 4


def main() -> None:
    torch.manual_seed(42)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    dataset = BoneMarrowDataset(
        split_csv=SPLIT_CSV,
        image_root=IMAGE_ROOT,
        split="val",
        transform=build_transform("val"),
    )
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    images, labels = next(iter(loader))

    model = build_resnet18(pretrained=False, num_classes=NUM_CLASSES).to(device)
    model.eval()
    with torch.inference_mode():
        logits = model(images.to(device))

    print("Device:", device)
    print("Images:", tuple(images.shape))
    print("Labels:", tuple(labels.shape))
    print("Model output (logits):", tuple(logits.shape))
    print("Logits dtype:", logits.dtype)
    assert logits.shape == (images.shape[0], NUM_CLASSES)
    assert torch.isfinite(logits).all().item()
    print("ResNet18 model check: PASS")


if __name__ == "__main__":
    main()
