"""Check that the fixed bone marrow splits can be collated into PyTorch batches.

Run from the bone_marrow_tl project root:
    python -m scripts.check_dataloader

This script inspects only one batch per split, and does not train a model.
"""

from pathlib import Path

import torch
from torch.utils.data import DataLoader

from src.datasets import BoneMarrowDataset
from src.image_transforms import build_transform


BATCH_SIZE = 16


def main():
    project_root = Path(__file__).resolve().parent.parent
    split_csv = project_root / "data/splits/focus4_split_seed42.csv"
    image_root = project_root / "data/bone_marrow_cell_dataset"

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

        loader = DataLoader(
            dataset,
            batch_size=BATCH_SIZE,
            shuffle=(split == "train"),
            num_workers=0,
            drop_last=False,
            pin_memory=False,
        )

        images, labels = next(iter(loader))

        print(f"\nSplit: {split}")
        print("Samples:", len(dataset))
        print("Batches:", len(loader))
        print("Images shape:", tuple(images.shape))
        print("Labels shape:", tuple(labels.shape))
        print("Images dtype:", images.dtype)
        print("Labels dtype:", labels.dtype)
        print("First batch labels:", labels.tolist())

        expected_batches = (len(dataset) + BATCH_SIZE - 1) // BATCH_SIZE

        assert len(dataset) == expected_counts[split]
        assert len(loader) == expected_batches
        assert images.shape == (BATCH_SIZE, 3, 224, 224)
        assert labels.shape == (BATCH_SIZE,)
        assert images.dtype == torch.float32
        assert labels.dtype == torch.int64
        assert bool(torch.isfinite(images).all())
        assert bool(((labels >= 0) & (labels < 4)).all())

    print("\nDataLoader checks: PASS")


if __name__ == "__main__":
    main()
