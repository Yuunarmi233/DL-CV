"""03-02: verify one real training batch updates ResNet18 parameters.

Run from the bone_marrow_tl project root:
    python -m scripts.check_train_step

This is a single-step engineering check, not a formal experiment.
"""

from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from src.datasets import BoneMarrowDataset
from src.image_transforms import build_transform
from src.models import build_resnet18


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SPLIT_CSV = PROJECT_ROOT / "data/splits/focus4_split_seed42.csv"
IMAGE_ROOT = PROJECT_ROOT / "data/bone_marrow_cell_dataset"
BATCH_SIZE = 16
NUM_CLASSES = 4
LEARNING_RATE = 1e-4  # For this check only; not a finalized research setting.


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
        dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0
    )

    images, labels = next(iter(loader))
    images = images.to(device)
    labels = labels.to(device)

    model = build_resnet18(pretrained=False, num_classes=NUM_CLASSES).to(device)
    model.train()
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=0.0
    )

    # Snapshot two layers before the optimizer changes their weights.
    fc_before = model.fc.weight.detach().clone()
    conv_before = model.conv1.weight.detach().clone()

    optimizer.zero_grad(set_to_none=True)
    logits = model(images)
    assert logits.shape == (BATCH_SIZE, NUM_CLASSES)
    loss = loss_fn(logits, labels)
    assert torch.isfinite(loss).item(), "Loss is not finite"

    loss.backward()
    assert model.fc.weight.grad is not None
    assert model.conv1.weight.grad is not None
    fc_grad_norm = model.fc.weight.grad.norm().item()
    conv_grad_norm = model.conv1.weight.grad.norm().item()
    assert torch.isfinite(model.fc.weight.grad).all().item()
    assert torch.isfinite(model.conv1.weight.grad).all().item()
    assert fc_grad_norm > 0 and conv_grad_norm > 0, "Gradient is zero"

    optimizer.step()
    fc_change = (model.fc.weight.detach() - fc_before).abs().max().item()
    conv_change = (model.conv1.weight.detach() - conv_before).abs().max().item()
    assert fc_change > 0 and conv_change > 0, "Weights did not update"

    print("Device:", device)
    print("Images:", tuple(images.shape))
    print("Labels:", tuple(labels.shape))
    print("Logits:", tuple(logits.shape))
    print(f"Loss: {loss.item():.6f}")
    print(f"FC gradient norm: {fc_grad_norm:.6f}")
    print(f"Conv1 gradient norm: {conv_grad_norm:.6f}")
    print(f"FC max weight change: {fc_change:.8f}")
    print(f"Conv1 max weight change: {conv_change:.8f}")
    print("Single-batch training check: PASS")


if __name__ == "__main__":
    main()
