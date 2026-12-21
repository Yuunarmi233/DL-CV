"""Bone marrow four-class classification: image preprocessing policies.

For fair E0/E1 comparisons, reuse these transforms for both models.
"""

from torchvision import transforms
from torchvision.transforms import InterpolationMode

IMAGE_SIZE = (224, 224)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_transform(split: str):
    """Return the image transform used by train, val, or test.

    Training uses conservative random flips. Validation and test have
    deterministic preprocessing only. All splits use identical image size
    and channel normalization.
    """
    if split not in {"train", "val", "test"}:
        raise ValueError(f"Unknown split: {split!r}")

    steps = [
        transforms.Resize(IMAGE_SIZE, interpolation=InterpolationMode.BILINEAR),
    ]

    if split == "train":
        steps.extend([
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
        ])

    steps.extend([
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    return transforms.Compose(steps)
