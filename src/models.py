"""U-Net and a simple MLP baseline in plain PyTorch, written from scratch. Shapes in comments: B = batch size, default config values."""
import torch
from torch import nn
from torch.nn import functional as F


class DoubleConv(nn.Module):
    """(Conv 3x3 -> BatchNorm -> ReLU) twice. Keeps height and width."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)  # (B, C_in, H, W) -> (B, C_out, H, W)


class UNet(nn.Module):
    """U-Net with two outputs: a tumor score for every pixel and the tumor type of the whole image.

    Encoder (down): the image gets smaller, the network understands WHAT is there.
    Decoder (up): the size is restored, the network decides WHERE it is.
    Skip connections: fine details of the encoder are handed over to the decoder.
    Type head: averages the deepest features over the image and chooses one of the tumor types.
    """

    def __init__(self, channels: list[int], types: int):
        super().__init__()
        c1, c2, c3, c4, c5 = channels
        self.pool = nn.MaxPool2d(kernel_size=2)  # halves H and W
        self.down1, self.down2 = DoubleConv(1, c1), DoubleConv(c1, c2)
        self.down3, self.down4 = DoubleConv(c2, c3), DoubleConv(c3, c4)
        self.bottom = DoubleConv(c4, c5)
        # ConvTranspose2d doubles H and W; a skip connection doubles the number of channels, hence 2 *
        self.up4, self.dec4 = nn.ConvTranspose2d(c5, c4, kernel_size=2, stride=2), DoubleConv(2 * c4, c4)
        self.up3, self.dec3 = nn.ConvTranspose2d(c4, c3, kernel_size=2, stride=2), DoubleConv(2 * c3, c3)
        self.up2, self.dec2 = nn.ConvTranspose2d(c3, c2, kernel_size=2, stride=2), DoubleConv(2 * c2, c2)
        self.up1, self.dec1 = nn.ConvTranspose2d(c2, c1, kernel_size=2, stride=2), DoubleConv(2 * c1, c1)
        self.out = nn.Conv2d(c1, 1, kernel_size=1)   # output 1: mask
        self.type_head = nn.Linear(c5, types)        # output 2: tumor type

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # x: (B, 1, 256, 256)
        # encoder
        s1 = self.down1(x)               # (B, 32, 256, 256)   s1..s4 are kept for the skip connections
        s2 = self.down2(self.pool(s1))   # (B, 64, 128, 128)
        s3 = self.down3(self.pool(s2))   # (B, 128, 64, 64)
        s4 = self.down4(self.pool(s3))   # (B, 256, 32, 32)
        x = self.bottom(self.pool(s4))   # (B, 512, 16, 16)
        # type head: one average per channel, (B, 512, 16, 16) -> (B, 512) -> (B, 3)
        tumor_type = self.type_head(x.mean(dim=(2, 3)))
        # decoder: up -> join with the skip connection along the channels -> two convolutions
        x = self.dec4(torch.cat([s4, self.up4(x)], dim=1))  # (B, 256 + 256, 32, 32)   -> (B, 256, 32, 32)
        x = self.dec3(torch.cat([s3, self.up3(x)], dim=1))  # (B, 128 + 128, 64, 64)   -> (B, 128, 64, 64)
        x = self.dec2(torch.cat([s2, self.up2(x)], dim=1))  # (B, 64 + 64, 128, 128)   -> (B, 64, 128, 128)
        x = self.dec1(torch.cat([s1, self.up1(x)], dim=1))  # (B, 32 + 32, 256, 256)   -> (B, 32, 256, 256)
        # (B, 1, 256, 256) logits, sigmoid gives the tumor probability; (B, 3) logits, softmax gives the type probabilities
        return self.out(x), tumor_type


class PatchMLP(nn.Module):
    """Baseline: fully connected layers look at a small square and decide about its central pixel.

    The same small network is applied to the square around every pixel of the image.
    It never sees anything outside the square. Type head: averages the features of all pixels, like in the U-Net.
    """

    def __init__(self, patch: int, hidden: list[int], types: int):
        super().__init__()
        self.patch = patch
        h1, h2 = hidden
        self.layers = nn.Sequential(
            nn.Linear(patch * patch, h1), nn.ReLU(),
            nn.Linear(h1, h2), nn.ReLU(),
        )
        self.out = nn.Linear(h2, 1)            # output 1: mask
        self.type_head = nn.Linear(h2, types)  # output 2: tumor type

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b, _, h, w = x.shape                                            # (B, 1, 256, 256)
        x = F.pad(x, [self.patch // 2] * 4, mode="replicate")           # so that border pixels have a square too
        squares = F.unfold(x, kernel_size=self.patch).transpose(1, 2)   # (B, 65536, 81): a row of 81 numbers per pixel
        features = self.layers(squares)                                 # (B, 65536, 64): 64 features per pixel
        tumor_type = self.type_head(features.mean(dim=1))               # (B, 64) -> (B, 3) logits
        return self.out(features).transpose(1, 2).reshape(b, 1, h, w), tumor_type  # (B, 1, 256, 256) and (B, 3)


def build_model(cfg: dict) -> nn.Module:
    model = cfg["model"]
    if model["type"] == "mlp":
        return PatchMLP(model["patch"], model["hidden"], model["types"])
    return UNet(model["channels"], model["types"])


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
