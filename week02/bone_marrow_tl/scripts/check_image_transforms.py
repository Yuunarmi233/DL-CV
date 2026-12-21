"""02-B2: inspect one real image after train/validation preprocessing.

Reads one PMO sample from the existing split CSV; saves a visual comparison.
Does not modify the source images, split assignment, or sample manifest.
"""

from pathlib import Path
import csv
import sys

import matplotlib
matplotlib.use("Agg")  # Save a figure without opening a GUI window.
import matplotlib.pyplot as plt
import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.image_transforms import (  # noqa: E402
    IMAGE_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    build_transform,
)


# Demonstrate on a PMO image from the already-frozen training split.
def select_example(split_csv: Path):
    with split_csv.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if row["split"] == "train" and row["class_name"] == "PMO":
                return row
    raise RuntimeError("No PMO training image found in the split CSV.")


# Visualization only: undo normalization before plotting RGB values.
def to_display_array(tensor: torch.Tensor):
    mean = torch.tensor(IMAGENET_MEAN, dtype=tensor.dtype).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD, dtype=tensor.dtype).view(3, 1, 1)
    rgb = (tensor.cpu() * std + mean).clamp(0.0, 1.0)
    return rgb.permute(1, 2, 0).numpy()


def main():
    split_csv = PROJECT_ROOT / "data/splits/focus4_split_seed42.csv"
    image_root = PROJECT_ROOT / "data/bone_marrow_cell_dataset"
    figure_path = PROJECT_ROOT / "outputs/figures/preprocessing_preview.png"

    row = select_example(split_csv)
    image_path = image_root / row["relative_path"]

    with Image.open(image_path) as image:
        original = image.convert("RGB")  # Fully decode as an RGB PIL image.

    train_transform = build_transform("train")
    val_transform = build_transform("val")

    train_tensor = train_transform(original)
    val_tensor = val_transform(original)
    val_tensor_repeat = val_transform(original)

    expected_shape = (3, *IMAGE_SIZE)
    assert tuple(train_tensor.shape) == expected_shape
    assert tuple(val_tensor.shape) == expected_shape
    assert train_tensor.dtype == torch.float32
    assert val_tensor.dtype == torch.float32
    assert torch.isfinite(train_tensor).all().item()
    assert torch.isfinite(val_tensor).all().item()
    assert torch.equal(val_tensor, val_tensor_repeat), "Validation is not deterministic."

    print("Selected image:", row["relative_path"])
    print("Label:", row["class_name"], row["label"])
    print("Original size:", original.size)
    print("Train tensor shape:", tuple(train_tensor.shape))
    print("Validation tensor shape:", tuple(val_tensor.shape))
    print("Tensor dtype:", val_tensor.dtype)
    print("Validation tensor min/max:",
          f"{val_tensor.min().item():.4f}",
          f"{val_tensor.max().item():.4f}")
    print("Validation deterministic: PASS")
    print("Preprocessing checks: PASS")

    fig, axes = plt.subplots(1, 3, figsize=(11, 4))
    panels = [
        (original, "Original RGB"),
        (to_display_array(val_tensor), "Val/Test (de-normalized)"),
        (to_display_array(train_tensor), "Train (de-normalized)"),
    ]
    for ax, (img, title) in zip(axes, panels):
        ax.imshow(img)
        ax.set_title(title)
        ax.axis("off")

    fig.tight_layout()
    figure_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(figure_path, dpi=160)
    plt.close(fig)
    print("Preview saved:", figure_path)


if __name__ == "__main__":
    main()
