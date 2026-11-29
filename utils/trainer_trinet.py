import logging

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)


class ConvBlock(nn.Module):
    """Modular convolution block to easily scale parameters."""

    def __init__(self, in_channels, out_channels, double_conv=False):
        super().__init__()
        layers = [
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        ]

        if double_conv:
            layers.extend(
                [
                    nn.Conv2d(
                        out_channels, out_channels, kernel_size=3, padding=1, bias=False
                    ),
                    nn.BatchNorm2d(out_channels),
                    nn.ReLU(inplace=True),
                ]
            )

        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


class VanillaAttention(nn.Module):
    """Standard Self-Attention (Non-Local) module."""

    def __init__(self, in_channels):
        super().__init__()
        self.query = nn.Conv2d(in_channels, in_channels // 8, 1)
        self.key = nn.Conv2d(in_channels, in_channels // 8, 1)
        self.value = nn.Conv2d(in_channels, in_channels, 1)
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        B, C, H, W = x.shape
        q = self.query(x).view(B, -1, H * W).permute(0, 2, 1)
        k = self.key(x).view(B, -1, H * W)
        v = self.value(x).view(B, -1, H * W)

        attn = F.softmax(torch.bmm(q, k), dim=-1)
        out = torch.bmm(v, attn.permute(0, 2, 1))
        out = out.view(B, C, H, W)
        return x + self.gamma * out


class SiamAttention(nn.Module):
    """Spatial and Channel Attention Module (CBAM-style)."""

    def __init__(self, in_channels, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // reduction, in_channels, 1, bias=False),
        )

        self.spatial_conv = nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        channel_attn = self.sigmoid(avg_out + max_out)
        x = x * channel_attn

        avg_spatial = torch.mean(x, dim=1, keepdim=True)
        max_spatial, _ = torch.max(x, dim=1, keepdim=True)
        spatial_cat = torch.cat([avg_spatial, max_spatial], dim=1)
        spatial_attn = self.sigmoid(self.spatial_conv(spatial_cat))

        return x * spatial_attn


class TriNet(nn.Module):
    """
    True 4-Stage TriNet Architecture (Matching Paper Ablation d4).
    """

    def __init__(
        self,
        in_channels: int = 1,
        out_channels_phase: int = 1,
        out_channels_wrap: int = 25,
        base_channels: int = 32,
        attention_type: str = "none",
        double_conv: bool = False,
    ):
        super().__init__()

        # ================== ENCODER ==================
        self.enc1 = ConvBlock(in_channels, base_channels, double_conv)
        self.pool1 = nn.MaxPool2d(2)

        self.enc2 = ConvBlock(base_channels, base_channels * 2, double_conv)
        self.pool2 = nn.MaxPool2d(2)

        self.enc3 = ConvBlock(base_channels * 2, base_channels * 4, double_conv)
        self.pool3 = nn.MaxPool2d(2)

        self.enc4 = ConvBlock(base_channels * 4, base_channels * 8, double_conv)
        self.pool4 = nn.MaxPool2d(2)

        self.bottleneck = ConvBlock(base_channels * 8, base_channels * 16, double_conv)

        # Bottleneck Attention
        b_channels = base_channels * 16
        if attention_type == "siam":
            self.attention = SiamAttention(b_channels)
        else:
            self.attention = nn.Identity()

        # ================== DECODER 1 (Phase) ==================
        self.up4_p = nn.ConvTranspose2d(b_channels, base_channels * 8, 4, 2, 1)
        self.dec4_p = ConvBlock(base_channels * 16, base_channels * 8, double_conv)

        self.up3_p = nn.ConvTranspose2d(base_channels * 8, base_channels * 4, 4, 2, 1)
        self.dec3_p = ConvBlock(base_channels * 8, base_channels * 4, double_conv)

        self.up2_p = nn.ConvTranspose2d(base_channels * 4, base_channels * 2, 4, 2, 1)
        self.dec2_p = ConvBlock(base_channels * 4, base_channels * 2, double_conv)

        self.up1_p = nn.ConvTranspose2d(base_channels * 2, base_channels, 4, 2, 1)
        self.dec1_p = ConvBlock(base_channels * 2, base_channels, double_conv)

        self.final_phase = nn.Sequential(
            nn.Conv2d(base_channels, out_channels_phase, 3, padding=1), nn.Sigmoid()
        )

        # ================== DECODER 2 (Wrap Count) ==================
        self.up4_w = nn.ConvTranspose2d(b_channels, base_channels * 8, 4, 2, 1)
        self.dec4_w = ConvBlock(base_channels * 16, base_channels * 8, double_conv)

        self.up3_w = nn.ConvTranspose2d(base_channels * 8, base_channels * 4, 4, 2, 1)
        self.dec3_w = ConvBlock(base_channels * 8, base_channels * 4, double_conv)

        self.up2_w = nn.ConvTranspose2d(base_channels * 4, base_channels * 2, 4, 2, 1)
        self.dec2_w = ConvBlock(base_channels * 4, base_channels * 2, double_conv)

        self.up1_w = nn.ConvTranspose2d(base_channels * 2, base_channels, 4, 2, 1)
        self.dec1_w = ConvBlock(base_channels * 2, base_channels, double_conv)

        self.final_wrap = nn.Conv2d(base_channels, out_channels_wrap, 3, padding=1)

    def forward(self, x: torch.Tensor):
        # Encoder
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        e3 = self.enc3(self.pool2(e2))
        e4 = self.enc4(self.pool3(e3))
        b = self.bottleneck(self.pool4(e4))

        b = self.attention(b)

        # Decoder 1 (Phase)
        d4_p = self.dec4_p(torch.cat([self.up4_p(b), e4], dim=1))
        d3_p = self.dec3_p(torch.cat([self.up3_p(d4_p), e3], dim=1))
        d2_p = self.dec2_p(torch.cat([self.up2_p(d3_p), e2], dim=1))
        d1_p = self.dec1_p(torch.cat([self.up1_p(d2_p), e1], dim=1))
        out_phase = self.final_phase(d1_p)

        # Decoder 2 (Wrap Count)
        d4_w = self.dec4_w(torch.cat([self.up4_w(b), e4], dim=1))
        d3_w = self.dec3_w(torch.cat([self.up3_w(d4_w), e3], dim=1))
        d2_w = self.dec2_w(torch.cat([self.up2_w(d3_w), e2], dim=1))
        d1_w = self.dec1_w(torch.cat([self.up1_w(d2_w), e1], dim=1))
        out_wrap = self.final_wrap(d1_w)

        return out_phase, out_wrap


def get(
    encoder_weights: str = None,
    attention_type: str = "none",
    double_conv: bool = False,
    base_channels: int = 32,
):
    """Factory function for True Multi-Task TriNet."""
    model = TriNet(
        in_channels=1,
        out_channels_phase=1,
        out_channels_wrap=25,
        base_channels=base_channels,
        attention_type=attention_type,
        double_conv=double_conv,
    )

    if encoder_weights is not None:
        try:
            state_dict = torch.load(
                encoder_weights, map_location="cpu", weights_only=True
            )
            model.load_state_dict(state_dict)
            logger.info(f"Successfully loaded weights from {encoder_weights}")
        except Exception as e:
            logger.warning(f"Could not load weights from {encoder_weights}: {e}")

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    variant_name = f"trinet_dual_{attention_type}" + ("_heavy" if double_conv else "")
    logger.info(f"{variant_name} - trainable parameters count = {trainable_params}")

    return model
