"""ResNet18 construction for the four-class bone marrow experiment."""

from torch import nn
from torchvision.models import ResNet18_Weights, resnet18


def build_resnet18(pretrained: bool = False, num_classes: int = 4) -> nn.Module:
    """Build a ResNet18 with a newly initialized task-specific classifier."""
    if num_classes < 2:
        raise ValueError("num_classes must be at least 2")

    weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model
