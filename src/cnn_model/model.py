import torch
from torch import nn
from torchvision.models import ResNet50_Weights, resnet50

from cnn_model.data import CLASSES


class LesionResNet(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        weights = ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        self.backbone = resnet50(weights=weights)
        self.backbone.fc = nn.Identity()  # remove the ImageNet layer, so the backbone outputs 2048 features
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(2048, len(CLASSES)))

    def embed(self, x):
        # The 2048-d features, which intermediate fusion uses
        return self.backbone(x)

    def forward(self, x):
        return self.head(self.backbone(x))


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_model(path, device="cpu"):
    model = LesionResNet(pretrained=False)
    # The weights were saved as float16 to keep the file small; load_state_dict converts them back
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.to(device).eval()
