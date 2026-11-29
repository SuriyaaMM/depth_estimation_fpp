import logging

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)


class hNet(nn.Module):
    def __get_ctranspose_block(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 2,
    ):
        return nn.Sequential(
            nn.ConvTranspose2d(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=stride,
                stride=stride,
            ),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(inplace=True),
        )

    def __init__(
        self,
        in_channels: int = 1,
        pretrained: int = True,
        internal_channels: int = 1,
    ):
        super().__init__()

        self.backbone = timm.create_model(
            "swin_base_patch4_window7_224",
            pretrained=pretrained,
            features_only=True,
            in_chans=in_channels,
            img_size=640,
        )
        # self.backbone.requires_grad_(False)

        self.up1 = self.__get_ctranspose_block(
            in_channels=1024, out_channels=internal_channels, stride=32
        )
        self.up2 = self.__get_ctranspose_block(
            in_channels=512, out_channels=internal_channels, stride=16
        )
        self.up3 = self.__get_ctranspose_block(
            in_channels=256, out_channels=internal_channels, stride=8
        )
        self.up4 = self.__get_ctranspose_block(
            in_channels=128, out_channels=internal_channels, stride=4
        )
        self.c1x1_up1 = nn.Conv2d(
            in_channels=internal_channels, out_channels=1, kernel_size=1
        )
        self.c1x1_up2 = nn.Conv2d(
            in_channels=internal_channels, out_channels=1, kernel_size=1
        )
        self.c1x1_up3 = nn.Conv2d(
            in_channels=internal_channels, out_channels=1, kernel_size=1
        )
        self.c1x1_up4 = nn.Conv2d(
            in_channels=internal_channels, out_channels=1, kernel_size=1
        )
        self.c1x1_final = nn.Conv2d(
            in_channels=internal_channels * 4, out_channels=1, kernel_size=1
        )

    def forward(self, x):
        features = self.backbone(x)

        # [B, 56, 56, 128] -> [B, 128, 56, 56]
        f1 = features[0].permute(0, 3, 1, 2).contiguous()
        # [B, 28, 28, 256] -> [B, 256, 28, 28]
        f2 = features[1].permute(0, 3, 1, 2).contiguous()
        # [B, 14, 14, 512] -> [B, 512, 14, 14]
        f3 = features[2].permute(0, 3, 1, 2).contiguous()
        # [B, 7, 7, 1024] -> [B, 1024, 7, 7]
        f4 = features[3].permute(0, 3, 1, 2).contiguous()

        o1 = self.up4(f1)
        o2 = self.up3(f2)
        o3 = self.up2(f3)
        o4 = self.up1(f4)

        o5 = torch.cat([o1, o2, o3, o4], dim=1)
        final_out = F.sigmoid(self.c1x1_final(o5))

        o1 = F.sigmoid(self.c1x1_up1(o1))
        o2 = F.sigmoid(self.c1x1_up2(o2))
        o3 = F.sigmoid(self.c1x1_up3(o3))
        o4 = F.sigmoid(self.c1x1_up4(o4))

        return o1, o2, o3, o4, final_out


def get(pretrained: bool = True):
    model = hNet(in_channels=1, pretrained=pretrained)

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"hnet - trainable parameters count = {trainable_params}")

    return model


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    model = get(pretrained=False)

    dummy_input = torch.randn(1, 1, 224, 224)
    output = model(dummy_input)
    print(f"Final output shape: {output[0].shape}")
    print(f"Final output shape: {output[3].shape}")
