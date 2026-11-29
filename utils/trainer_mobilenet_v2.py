import logging

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)

import segmentation_models_pytorch as smp


def get(encoder_weights: str = None):
    model = smp.Unet(
        encoder_name="mobilenet_v2",
        encoder_weights="imagenet",
        in_channels=1,
        classes=1,
        activation=nn.Sigmoid,
    )

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    logger.info(f"unet_mobilenet_v2 - trainable parameters count = {trainable_params}")

    return model
