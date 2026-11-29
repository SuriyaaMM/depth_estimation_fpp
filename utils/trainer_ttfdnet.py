import logging

import segmentation_models_pytorch as smp
import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)


class PCCD_Preprocessor(nn.Module):
    """
    Precise Contour and Coarse Depth (PCCD) Pre-processor.
    Extracts global features using a Transformer Encoder and decodes them via Conv layers.
    Outputs a 2-channel feature map (Contour + Coarse Depth).
    """

    def __init__(
        self,
        in_channels=1,
        out_channels=2,
        embed_dim=256,
        depth=4,
        num_heads=8,
        patch_size=16,
    ):
        super().__init__()
        self.patch_size = patch_size

        # 1. Patch Embedding
        self.patch_embed = nn.Conv2d(
            in_channels, embed_dim, kernel_size=patch_size, stride=patch_size
        )

        # Base position embedding (scaled for 640x640 input -> 40x40 grid)
        # We make it dynamic in the forward pass to support any resolution
        self.pos_embed = nn.Parameter(
            torch.zeros(1, embed_dim, 640 // patch_size, 640 // patch_size)
        )

        # 2. Transformer Encoder (4 layers as per the paper)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            batch_first=True,
            norm_first=True,
            activation="gelu",
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=depth)

        # 3. CNN Decoder (Upsamples the 40x40 grid back to 640x640 via 4 stages)
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(embed_dim, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(32, out_channels, kernel_size=4, stride=2, padding=1),
        )

    def forward(self, x):
        B, C, H, W = x.shape

        # Patch embed
        x_emb = self.patch_embed(x)  # [B, embed_dim, H/16, W/16]

        # Dynamic position embedding interpolation (supports non-640x640 resolutions)
        if x_emb.shape[2:] != self.pos_embed.shape[2:]:
            pos = F.interpolate(
                self.pos_embed,
                size=x_emb.shape[2:],
                mode="bicubic",
                align_corners=False,
            )
        else:
            pos = self.pos_embed

        x_emb = x_emb + pos

        # Flatten for transformer: [B, embed_dim, H', W'] -> [B, H'*W', embed_dim]
        x_seq = x_emb.flatten(2).transpose(1, 2)

        # Pass through Transformer
        x_trans = self.transformer(x_seq)

        # Reshape back to spatial grid
        x_out = x_trans.transpose(1, 2).view(B, -1, x_emb.shape[2], x_emb.shape[3])

        # Decode to 2 channels
        return self.decoder(x_out)


class TTFDNet(nn.Module):
    """
    Complete TTFDNet Architecture: PCCD + GMDF + PDE
    """

    def __init__(self, in_channels=1, out_channels=1, use_pretrained_pde=True):
        super().__init__()

        # Module 1: PCCD (Outputs 2 channels: coarse depth & contour)
        self.pccd = PCCD_Preprocessor(in_channels=in_channels, out_channels=2)

        # Module 2 & 3: GMDF & PDE
        # GMDF simply concatenates original input (1) + PCCD (2) = 3 channels.
        # PDE is a U-Net with a ResNet18 encoder taking the 3-channel fusion.
        encoder_weights = "imagenet" if use_pretrained_pde else None
        self.pde = smp.Unet(
            encoder_name="resnet18",
            encoder_weights=encoder_weights,
            in_channels=3,
            classes=out_channels,
            activation="sigmoid",
        )

    def forward(self, x):
        # 1. Precise Contour and Coarse Depth Pre-processor
        pccd_features = self.pccd(x)  # Shape: [B, 2, H, W]

        # 2. Global Multi-Dimensional Fusion (GMDF)
        # Concatenate the original 1-channel fringe with the 2-channel PCCD output
        fused_input = torch.cat([x, pccd_features], dim=1)  # Shape: [B, 3, H, W]

        # 3. Progressive Depth Extractor (PDE)
        final_depth = self.pde(fused_input)  # Shape: [B, 1, H, W]

        return final_depth


def get(encoder_weights: str = None):
    # Pass 'True' to load ImageNet weights for the ResNet18 PDE encoder
    model = TTFDNet(in_channels=1, out_channels=1, use_pretrained_pde=True)

    if encoder_weights is not None:
        try:
            state_dict = torch.load(
                encoder_weights, map_location="cpu", weights_only=True
            )
            model.load_state_dict(state_dict)
            logger.info(f"Successfully loaded global weights from {encoder_weights}")
        except Exception as e:
            logger.warning(f"Could not load global weights from {encoder_weights}: {e}")

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"TTFDNet - trainable parameters count = {trainable_params}")

    return model
