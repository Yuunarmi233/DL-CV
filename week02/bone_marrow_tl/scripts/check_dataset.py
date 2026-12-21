from pathlib import Path
import torch

from src.datasets import BoneMarrowDataset
from src.image_transforms import build_transform


project_root = Path(__file__).resolve().parent.parent

split_csv = (
    project_root / "data/splits/focus4_split_seed42.csv"
)

image_root = (
    project_root / "data/bone_marrow_cell_dataset"
)

expected_counts = {
    "train": 21489,
    "val": 5373,
    "test": 6716,
}

for split in ("train", "val", "test"):

    dataset = BoneMarrowDataset(
        split_csv=split_csv,
        image_root=image_root,
        split=split,
        transform=build_transform(split),
    )

    print(f"\nSplit: {split}")
    print("Dataset length:", len(dataset))

    assert len(dataset) == expected_counts[split]

    # Only read the first image
    image, label = dataset[0]

    print("Image shape:", tuple(image.shape))
    print("Image dtype:", image.dtype)
    print("Label:", label)

    assert tuple(image.shape) == (3, 224, 224)
    assert image.dtype == torch.float32
    assert 0 <= label < 4
    assert torch.isfinite(image).all().item()

print("\nDataset checks: PASS")