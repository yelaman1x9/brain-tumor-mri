"""The three models. Shapes in comments: B = batch size, default config values."""
import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

NUM_CLASSES = 3


class MLP(nn.Module):
    """Baseline: no convolutions, the image is just a vector of pixels."""

    def __init__(self, image_size: int, hidden: list[int], dropout: float):
        super().__init__()
        h1, h2 = hidden
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(image_size * image_size, h1)
        self.fc2 = nn.Linear(h1, h2)
        self.out = nn.Linear(h2, NUM_CLASSES)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 1, 128, 128)
        x = self.flatten(x)                       # (B, 16384)
        x = self.dropout(self.relu(self.fc1(x)))  # (B, 512)
        x = self.dropout(self.relu(self.fc2(x)))  # (B, 128)
        return self.out(x)                        # (B, 3) logits, softmax is inside the loss


class ConvBlock(nn.Module):
    """Conv 3x3 -> BatchNorm -> ReLU -> MaxPool. Halves height and width."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        # padding=1 keeps H and W; no bias because BatchNorm has its own shift
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool2d(kernel_size=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C_in, H, W)
        x = self.conv(x)     # (B, C_out, H, W)
        x = self.bn(x)       # (B, C_out, H, W)
        x = self.relu(x)     # (B, C_out, H, W)
        return self.pool(x)  # (B, C_out, H/2, W/2)


class SimpleCNN(nn.Module):
    """Own CNN: four conv blocks and one fully connected layer."""

    def __init__(self, image_size: int, channels: list[int]):
        super().__init__()
        self.blocks = nn.ModuleList(
            ConvBlock(c_in, c_out) for c_in, c_out in zip([1] + channels[:-1], channels)
        )
        final_size = image_size // 2 ** len(channels)  # every block halves the size
        self.flatten = nn.Flatten()
        self.fc = nn.Linear(channels[-1] * final_size * final_size, NUM_CLASSES)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 1, 224, 224)
        for block in self.blocks:
            x = block(x)
            # block 1: (B, 32, 112, 112)
            # block 2: (B, 64, 56, 56)
            # block 3: (B, 128, 28, 28)
            # block 4: (B, 256, 14, 14)
        x = self.flatten(x)  # (B, 50176) = 256 * 14 * 14
        return self.fc(x)    # (B, 3) logits


class ResNet18(nn.Module):
    """torchvision ResNet18 with a new 3-class output layer."""

    def __init__(self, pretrained: bool):
        super().__init__()
        self.net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        self.net.fc = nn.Linear(self.net.fc.in_features, NUM_CLASSES)  # was 512 -> 1000

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Same steps as torchvision's own forward, written out to show the shapes.
        net = self.net
        # x: (B, 3, 224, 224)
        x = net.relu(net.bn1(net.conv1(x)))  # (B, 64, 112, 112)
        x = net.maxpool(x)                   # (B, 64, 56, 56)
        x = net.layer1(x)                    # (B, 64, 56, 56)
        x = net.layer2(x)                    # (B, 128, 28, 28)
        x = net.layer3(x)                    # (B, 256, 14, 14)
        x = net.layer4(x)                    # (B, 512, 7, 7)
        x = net.avgpool(x)                   # (B, 512, 1, 1)
        x = torch.flatten(x, 1)              # (B, 512)
        return net.fc(x)                     # (B, 3) logits


def build_model(cfg: dict, load_pretrained: bool = True) -> nn.Module:
    """Create the model from the config.

    load_pretrained=False skips the ImageNet weights: they are not needed when
    a trained checkpoint is loaded right after.
    """
    model_cfg, image_size = cfg["model"], cfg["data"]["image_size"]
    if model_cfg["type"] == "mlp":
        return MLP(image_size, model_cfg["hidden"], model_cfg["dropout"])
    if model_cfg["type"] == "cnn":
        return SimpleCNN(image_size, model_cfg["channels"])
    if model_cfg["type"] == "resnet18":
        return ResNet18(model_cfg["pretrained"] and load_pretrained)
    raise ValueError(f"Unknown model type: {model_cfg['type']}")


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
