"""04-02: verify ImageNet ResNet18 weights, trainability and real-batch shapes.

Run from the bone_marrow_tl project root:
    python -u -m scripts.check_imagenet_pretraining

This is a loading smoke test, NOT a training experiment:
- checks official ImageNet-1K V1 weights in the backbone;
- confirms that the new four-class head is trainable;
- runs a validation forward pass and a training-batch backward pass;
- does NOT call optimizer.step(), write checkpoints, or access TEST images.
"""

from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision.models import ResNet18_Weights

from src.datasets import BoneMarrowDataset
from src.image_transforms import build_transform
from src.models import build_resnet18


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SPLIT_CSV = PROJECT_ROOT / "data/splits/focus4_split_seed42.csv"
IMAGE_ROOT = PROJECT_ROOT / "data/bone_marrow_cell_dataset"
BATCH_SIZE = 16
NUM_CLASSES = 4
SEED = 42


def first_batch(split: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Return one real batch; the fixed split CSV is never modified."""
    dataset = BoneMarrowDataset(
        split_csv=SPLIT_CSV,
        image_root=IMAGE_ROOT,
        split=split,
        transform=build_transform(split),
    )
    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=(split == "train"),
        generator=(torch.Generator().manual_seed(SEED) if split == "train" else None),
        num_workers=0,
        drop_last=False,
        pin_memory=False,
    )
    return next(iter(loader))


def main() -> None:
    torch.manual_seed(SEED)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    weights = ResNet18_Weights.IMAGENET1K_V1

    print("Weight version:", weights.name, flush=True)
    print("Weight source:", weights.url, flush=True)
    print("Loading pretrained weights (first use may download files)...", flush=True)

    # Both models come from the project's existing, unchanged constructor.
    scratch = build_resnet18(pretrained=False, num_classes=NUM_CLASSES)
    pretrained = build_resnet18(pretrained=True, num_classes=NUM_CLASSES)

    # 1. Same model architecture and parameter shapes, only initialization differs.
    scratch_shapes = {name: tuple(t.shape) for name, t in scratch.state_dict().items()}
    pretrained_shapes = {name: tuple(t.shape) for name, t in pretrained.state_dict().items()}
    assert scratch_shapes == pretrained_shapes, "E0/E1 network structures differ"

    # 2. Verify pretrained backbone tensors match the official V1 state dict.
    #    The extra get_state_dict call uses the same torchvision cache after loading.
    official = weights.get_state_dict(progress=False, check_hash=True)
    assert tuple(official["fc.weight"].shape) == (1000, 512)
    for key in ("conv1.weight", "layer4.1.conv2.weight", "bn1.running_mean"):
        actual = pretrained.state_dict()[key].detach().cpu()
        assert torch.equal(actual, official[key].cpu()), f"Official weight mismatch: {key}"
    del official

    assert not torch.equal(
        scratch.conv1.weight.detach(), pretrained.conv1.weight.detach()
    ), "Scratch and pretrained conv1 weights unexpectedly match"

    # 3. Official 1000-way classifier has been replaced with a new 4-way head.
    assert isinstance(pretrained.fc, nn.Linear)
    assert pretrained.fc.in_features == 512
    assert pretrained.fc.out_features == NUM_CLASSES
    assert tuple(pretrained.fc.weight.shape) == (NUM_CLASSES, 512)
    assert tuple(pretrained.fc.bias.shape) == (NUM_CLASSES,)

    # 4. Full fine-tuning: backbone AND the new head require gradients.
    frozen = [name for name, p in pretrained.named_parameters() if not p.requires_grad]
    assert not frozen, f"Unexpectedly frozen parameters: {frozen[:5]}"
    trainable_count = sum(p.numel() for p in pretrained.parameters() if p.requires_grad)
    assert trainable_count == sum(p.numel() for p in scratch.parameters())

    # 5. Real validation batch: forward only, with no weight update.
    val_images, val_labels = first_batch("val")
    assert val_images.shape == (BATCH_SIZE, 3, 224, 224)
    assert val_labels.shape == (BATCH_SIZE,)
    pretrained = pretrained.to(device)
    pretrained.eval()
    with torch.inference_mode():
        val_logits = pretrained(val_images.to(device))
    assert val_logits.shape == (BATCH_SIZE, NUM_CLASSES)
    assert torch.isfinite(val_logits).all().item()

    # 6. Real TRAIN batch: backward check only, without an optimizer step.
    #    Validation samples are never used for gradient calculations.
    train_images, train_labels = first_batch("train")
    before_conv = pretrained.conv1.weight.detach().clone()
    before_fc = pretrained.fc.weight.detach().clone()
    pretrained.train()
    pretrained.zero_grad(set_to_none=True)
    train_logits = pretrained(train_images.to(device))
    loss = nn.CrossEntropyLoss()(train_logits, train_labels.to(device))
    assert torch.isfinite(loss).item(), "Non-finite training-batch loss"
    loss.backward()

    conv_grad = pretrained.conv1.weight.grad
    fc_grad = pretrained.fc.weight.grad
    assert conv_grad is not None and fc_grad is not None, "Missing backbone/head gradients"
    assert torch.isfinite(conv_grad).all().item() and torch.isfinite(fc_grad).all().item()
    conv_grad_norm = conv_grad.norm().item()
    fc_grad_norm = fc_grad.norm().item()
    assert conv_grad_norm > 0 and fc_grad_norm > 0, "Unexpected zero gradient"
    assert torch.equal(pretrained.conv1.weight.detach(), before_conv), "Backbone modified"
    assert torch.equal(pretrained.fc.weight.detach(), before_fc), "Classifier modified"

    print("\n========== IMAGENET PRETRAINING CHECK ==========")
    print("Device:", device)
    print("E0/E1 structure and shapes identical: PASS")
    print("Backbone matches official ImageNet V1 weights: PASS")
    print("Pretrained backbone differs from scratch: PASS")
    print("New classifier: Linear(512, 4): PASS")
    print("All model parameters trainable: PASS")
    print("Trainable parameters:", trainable_count)
    print("Validation images:", tuple(val_images.shape))
    print("Validation logits:", tuple(val_logits.shape))
    print("One training-batch loss:", f"{loss.item():.6f}")
    print("Conv1 gradient norm:", f"{conv_grad_norm:.6f}")
    print("FC gradient norm:", f"{fc_grad_norm:.6f}")
    print("No optimizer step / no weight changes: PASS")
    print("Stage 04-02 ImageNet loading check: PASS")
    print("Only TRAIN and VAL sampled; TEST not accessed. No training epochs run.")


if __name__ == "__main__":
    main()
