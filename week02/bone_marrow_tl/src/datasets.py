from pathlib import Path
import csv

from PIL import Image
from torch.utils.data import Dataset


class BoneMarrowDataset(Dataset):

    def __init__(
        self,
        split_csv: Path,
        image_root: Path,
        split: str,
        transform=None,
    ):
        if split not in {"train", "val", "test"}:
            raise ValueError(f"Unknown split: {split}")

        self.image_root = Path(image_root)
        self.transform = transform
        self.samples = []

        # 从固定划分 CSV 中读取指定子集
        with Path(split_csv).open(
            "r", encoding="utf-8-sig", newline=""
        ) as f:
            reader = csv.DictReader(f)

            for row in reader:
                if row["split"] == split:
                    self.samples.append((
                        row["relative_path"],
                        int(row["label"]),
                    ))

        if not self.samples:
            raise ValueError(f"No samples found for {split}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        relative_path, label = self.samples[index]

        image_path = self.image_root / relative_path

        with Image.open(image_path) as img:
            image = img.convert("RGB")

        if self.transform is not None:
            image = self.transform(image)

        return image, label