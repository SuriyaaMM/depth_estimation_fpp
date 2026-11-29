import logging

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


class DoubleConv(nn.Module):
    """Double convolution block: (Conv3x3 => BatchNorm => ReLU) * 2"""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class LUNet(nn.Module):
    """
    LU-Net Architecture: Lightweight U-Shaped Network optimized for
    high-resolution biomedical and structural segmentation tasks.
    """

    def __init__(
        self, in_channels: int = 1, out_channels: int = 1, base_channels: int = 32
    ):
        super().__init__()

        # Encoder (Contracting Path) with streamlined/flat channel sizing
        self.inc = DoubleConv(in_channels, base_channels)
        self.down1 = nn.Sequential(
            nn.MaxPool2d(2), DoubleConv(base_channels, base_channels)
        )
        self.down2 = nn.Sequential(
            nn.MaxPool2d(2), DoubleConv(base_channels, base_channels)
        )
        self.down3 = nn.Sequential(
            nn.MaxPool2d(2), DoubleConv(base_channels, base_channels)
        )

        # Bottleneck
        self.bot = nn.Sequential(
            nn.MaxPool2d(2), DoubleConv(base_channels, base_channels)
        )

        # Decoder (Expanding Path) with skip connections
        self.up1 = nn.ConvTranspose2d(
            base_channels, base_channels, kernel_size=2, stride=2
        )
        self.conv1 = DoubleConv(base_channels * 2, base_channels)

        self.up2 = nn.ConvTranspose2d(
            base_channels, base_channels, kernel_size=2, stride=2
        )
        self.conv2 = DoubleConv(base_channels * 2, base_channels)

        self.up3 = nn.ConvTranspose2d(
            base_channels, base_channels, kernel_size=2, stride=2
        )
        self.conv3 = DoubleConv(base_channels * 2, base_channels)

        self.up4 = nn.ConvTranspose2d(
            base_channels, base_channels, kernel_size=2, stride=2
        )
        self.conv4 = DoubleConv(base_channels * 2, base_channels)

        # Output Head
        self.outc = nn.Sequential(
            nn.Conv2d(base_channels, out_channels, kernel_size=1), nn.Sigmoid()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Encoder path
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)

        # Bottleneck
        x_bot = self.bot(x4)

        # Decoder path with skip connections
        x = self.up1(x_bot)
        x = torch.cat([x, x4], dim=1)
        x = self.conv1(x)

        x = self.up2(x)
        x = torch.cat([x, x3], dim=1)
        x = self.conv2(x)

        x = self.up3(x)
        x = torch.cat([x, x2], dim=1)
        x = self.conv3(x)

        x = self.up4(x)
        x = torch.cat([x, x1], dim=1)
        x = self.conv4(x)

        return self.outc(x)


def get(encoder_weights: str = None):
    model = LUNet(in_channels=1, out_channels=1, base_channels=32)

    if encoder_weights is not None:
        try:
            state_dict = torch.load(encoder_weights, map_location="cpu")
            model.load_state_dict(state_dict)
            logger.info(f"Successfully loaded weights from {encoder_weights}")
        except Exception as e:
            logger.warning(f"Could not load weights from {encoder_weights}: {e}")

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"lunet - trainable parameters count = {trainable_params}")

    return model
