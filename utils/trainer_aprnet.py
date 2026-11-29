import logging

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)


class ConvBNReLU(nn.Module):
    def __init__(self, in_ch, out_ch, dirate=1):
        super().__init__()
        self.conv = nn.Conv2d(
            in_ch, out_ch, 3, padding=dirate, dilation=dirate, bias=False
        )
        self.bn = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))


class ResBlock(nn.Module):
    """Basic Residual Block used in RGC"""

    def __init__(self, channels):
        super().__init__()
        self.conv1 = ConvBNReLU(channels, channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        identity = x
        out = self.conv1(x)
        out = self.bn2(self.conv2(out))
        return self.relu(out + identity)


class RSU(nn.Module):
    """Residual U-block (RSU-L)"""

    def __init__(self, L, in_ch, mid_ch, out_ch):
        super().__init__()
        self.in_conv = ConvBNReLU(in_ch, out_ch)

        self.down_convs = nn.ModuleList()
        for i in range(L - 1):
            c_in = out_ch if i == 0 else mid_ch
            self.down_convs.append(ConvBNReLU(c_in, mid_ch))

        self.bottom = ConvBNReLU(mid_ch, mid_ch, dirate=2)

        self.up_convs = nn.ModuleList()
        for i in range(L - 2):
            self.up_convs.append(ConvBNReLU(mid_ch * 2, mid_ch))
        self.up_convs.append(ConvBNReLU(mid_ch * 2, out_ch))

    def forward(self, x):
        x_in = self.in_conv(x)

        features = []
        out = x_in
        for i, conv in enumerate(self.down_convs):
            out = conv(out)
            features.append(out)
            if i < len(self.down_convs) - 1:
                out = F.max_pool2d(out, 2, ceil_mode=True)

        out = self.bottom(out)

        for i, conv in enumerate(self.up_convs):
            # Upsample previous out to match feature map size
            target_size = features[-(i + 1)].shape[2:]
            if out.shape[2:] != target_size:
                out = F.interpolate(
                    out, size=target_size, mode="bilinear", align_corners=False
                )

            out = torch.cat([out, features[-(i + 1)]], dim=1)
            out = conv(out)

        return x_in + out


class RSU4F(nn.Module):
    """RSU-4F block utilizing dilated convolutions instead of pooling"""

    def __init__(self, in_ch, mid_ch, out_ch):
        super().__init__()
        self.conv_in = ConvBNReLU(in_ch, out_ch)
        self.conv1 = ConvBNReLU(out_ch, mid_ch, dirate=1)
        self.conv2 = ConvBNReLU(mid_ch, mid_ch, dirate=2)
        self.conv3 = ConvBNReLU(mid_ch, mid_ch, dirate=4)
        self.conv4 = ConvBNReLU(mid_ch, mid_ch, dirate=8)

        self.conv3_up = ConvBNReLU(mid_ch * 2, mid_ch, dirate=4)
        self.conv2_up = ConvBNReLU(mid_ch * 2, mid_ch, dirate=2)
        self.conv1_up = ConvBNReLU(mid_ch * 2, out_ch, dirate=1)

    def forward(self, x):
        hx = self.conv_in(x)
        h1 = self.conv1(hx)
        h2 = self.conv2(h1)
        h3 = self.conv3(h2)
        h4 = self.conv4(h3)

        hu3 = self.conv3_up(torch.cat([h4, h3], dim=1))
        hu2 = self.conv2_up(torch.cat([hu3, h2], dim=1))
        hu1 = self.conv1_up(torch.cat([hu2, h1], dim=1))
        return hx + hu1


class SharedRGC(nn.Module):
    """Parameter-shared Relative Global Calibration (RGC) Module"""

    def __init__(self, channels=128):
        super().__init__()
        self.res_left = ResBlock(channels)
        self.res_right = ResBlock(channels)
        self.gmp = nn.AdaptiveMaxPool2d(1)
        self.res_out = ResBlock(channels)

    def forward(self, left, right):
        l = self.res_left(left)
        r = self.res_right(right)

        # Global max pooling on right branch to compress global information
        r_pool = self.gmp(r)  # shape [B, C, 1, 1]

        # Centralized information interaction (broadcast multiply)
        fused = l * r_pool
        return self.res_out(fused)


class APRNet(nn.Module):
    """Absolute Phase Retrieval Network (APR-Net / DFCP)"""

    def __init__(self, in_channels=1, out_channels=1):
        super().__init__()

        # ENCODERS (from Table 1)
        self.en1 = RSU(7, in_channels, 32, 64)
        self.en2 = RSU(7, 64, 32, 128)
        self.en3 = RSU(7, 128, 64, 256)
        self.en4 = RSU(7, 256, 128, 512)
        self.en5 = RSU4F(512, 256, 512)
        self.en6 = RSU4F(512, 256, 512)

        # RGC Shared Module
        self.rgc = SharedRGC(channels=128)

        # Projections to RGC's required 128 channels
        self.proj_en1 = nn.Conv2d(64, 128, 1)
        self.proj_en2 = nn.Conv2d(128, 128, 1)
        self.proj_en3 = nn.Conv2d(256, 128, 1)
        self.proj_en4 = nn.Conv2d(512, 128, 1)
        self.proj_en5 = nn.Conv2d(512, 128, 1)
        self.proj_en6 = nn.Conv2d(512, 128, 1)

        # DECODERS (from Table 1)
        # Concat dimensions = upsampled De_{i+1} + RGC (which outputs 128 channels)
        self.de5 = RSU4F(512 + 128, 256, 512)  # 640 input
        self.de4 = RSU(7, 512 + 128, 128, 256)  # 640 input
        self.de3 = RSU(7, 256 + 128, 64, 128)  # 384 input
        self.de2 = RSU(7, 128 + 128, 32, 64)  # 256 input
        self.de1 = RSU(7, 64 + 128, 16, 64)  # 192 input

        # Side output convolutions (Seven-map strategy)
        self.side6 = nn.Conv2d(512, out_channels, 3, padding=1)
        self.side5 = nn.Conv2d(512, out_channels, 3, padding=1)
        self.side4 = nn.Conv2d(256, out_channels, 3, padding=1)
        self.side3 = nn.Conv2d(128, out_channels, 3, padding=1)
        self.side2 = nn.Conv2d(64, out_channels, 3, padding=1)
        self.side1 = nn.Conv2d(64, out_channels, 3, padding=1)

        # Final Fusion layer (Concatenates 6 side outputs)
        self.final_fuse = nn.Sequential(
            nn.Conv2d(out_channels * 6, out_channels, 1),
            nn.Sigmoid(),  # Normalizes output to [0, 1] for continuous phase
        )
        self.sig = nn.Sigmoid()

    def forward(self, x):
        H, W = x.shape[2:]

        # Encoder pass
        e1 = self.en1(x)
        e2 = self.en2(F.max_pool2d(e1, 2, ceil_mode=True))
        e3 = self.en3(F.max_pool2d(e2, 2, ceil_mode=True))
        e4 = self.en4(F.max_pool2d(e3, 2, ceil_mode=True))
        e5 = self.en5(F.max_pool2d(e4, 2, ceil_mode=True))
        e6 = self.en6(F.max_pool2d(e5, 2, ceil_mode=True))

        # Project Encoders for Shared RGC
        p_e1 = self.proj_en1(e1)
        p_e2 = self.proj_en2(e2)
        p_e3 = self.proj_en3(e3)
        p_e4 = self.proj_en4(e4)
        p_e5 = self.proj_en5(e5)
        p_e6 = self.proj_en6(e6)

        # Decoder 5
        rgc5 = self.rgc(p_e5, p_e6)
        e6_up = F.interpolate(
            e6, size=e5.shape[2:], mode="bilinear", align_corners=False
        )
        d5 = self.de5(torch.cat([e6_up, rgc5], dim=1))

        # Decoder 4
        rgc4 = self.rgc(p_e4, p_e6)
        d5_up = F.interpolate(
            d5, size=e4.shape[2:], mode="bilinear", align_corners=False
        )
        d4 = self.de4(torch.cat([d5_up, rgc4], dim=1))

        # Decoder 3
        rgc3 = self.rgc(p_e3, p_e6)
        d4_up = F.interpolate(
            d4, size=e3.shape[2:], mode="bilinear", align_corners=False
        )
        d3 = self.de3(torch.cat([d4_up, rgc3], dim=1))

        # Decoder 2
        rgc2 = self.rgc(p_e2, p_e6)
        d3_up = F.interpolate(
            d3, size=e2.shape[2:], mode="bilinear", align_corners=False
        )
        d2 = self.de2(torch.cat([d3_up, rgc2], dim=1))

        # Decoder 1
        rgc1 = self.rgc(p_e1, p_e6)
        d2_up = F.interpolate(
            d2, size=e1.shape[2:], mode="bilinear", align_corners=False
        )
        d1 = self.de1(torch.cat([d2_up, rgc1], dim=1))

        # Generate the 6 side outputs (upsampled to original resolution)
        ap6 = F.interpolate(
            self.sig(self.side6(e6)), size=(H, W), mode="bilinear", align_corners=False
        )
        ap5 = F.interpolate(
            self.sig(self.side5(d5)), size=(H, W), mode="bilinear", align_corners=False
        )
        ap4 = F.interpolate(
            self.sig(self.side4(d4)), size=(H, W), mode="bilinear", align_corners=False
        )
        ap3 = F.interpolate(
            self.sig(self.side3(d3)), size=(H, W), mode="bilinear", align_corners=False
        )
        ap2 = F.interpolate(
            self.sig(self.side2(d2)), size=(H, W), mode="bilinear", align_corners=False
        )
        ap1 = F.interpolate(
            self.sig(self.side1(d1)), size=(H, W), mode="bilinear", align_corners=False
        )

        # Fuse to get the 7th output
        ap_fuse = self.final_fuse(torch.cat([ap1, ap2, ap3, ap4, ap5, ap6], dim=1))

        # Training: Return all 7 maps for multi-level supervision
        if self.training:
            return ap1, ap2, ap3, ap4, ap5, ap6, ap_fuse

        # Inference/Evaluation: Only return the final refined map
        return ap_fuse


def get(encoder_weights: str = None):
    model = APRNet(in_channels=1, out_channels=1)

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
    logger.info(f"APRNet (DFCP) - trainable parameters count = {trainable_params}")

    return model
