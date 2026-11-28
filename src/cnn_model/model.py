"""ResNet-50 (ImageNet-pretrained) with a new 6-class head.

forward(x) returns logits; embed(x) returns the 2048-d pooled features that the
intermediate-fusion model uses.
"""

from pathlib import Path

import torch
from torch import nn
from torchvision.models import ResNet50_Weights, resnet50

from cnn_model.data import CLASSES

EMBED_DIM = 2048


class LesionResNet(nn.Module):
    def __init__(self, pretrained: bool = True, dropout: float = 0.3, n_classes: int = len(CLASSES)):
        super().__init__()
        self.backbone = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
        self.backbone.fc = nn.Identity()
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(EMBED_DIM, n_classes))

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.embed(x))


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_model(path: str | Path, device: torch.device | str = "cpu") -> LesionResNet:
    """Load weights saved by train.py (stored as float16 to keep the file small)."""
    model = LesionResNet(pretrained=False)
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in state.items()})
    return model.to(device).eval()
