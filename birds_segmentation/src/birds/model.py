from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

ENCODERS = {
    "resnet18": (torchvision.models.resnet18, torchvision.models.ResNet18_Weights.DEFAULT),
    "resnet34": (torchvision.models.resnet34, torchvision.models.ResNet34_Weights.DEFAULT),
    "resnet50": (torchvision.models.resnet50, torchvision.models.ResNet50_Weights.DEFAULT),
}


class DoubleConv(nn.Sequential):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )


class ResNetEncoder(nn.Module):
    def __init__(self, name: str = "resnet18", pretrained: bool = True) -> None:
        super().__init__()
        builder, weights = ENCODERS[name]
        network = builder(weights=weights if pretrained else None)

        self.stem = nn.Sequential(network.conv1, network.bn1, network.relu)
        self.pool = network.maxpool
        self.layer1 = network.layer1
        self.layer2 = network.layer2
        self.layer3 = network.layer3
        self.layer4 = network.layer4

        if name == "resnet50":
            self.out_channels = [64, 256, 512, 1024, 2048]
        else:
            self.out_channels = [64, 64, 128, 256, 512]

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        c0 = self.stem(x)
        x = self.pool(c0)
        c1 = self.layer1(x)
        c2 = self.layer2(c1)
        c3 = self.layer3(c2)
        c4 = self.layer4(c3)
        return c0, c1, c2, c3, c4


class DecoderBlock(nn.Module):
    def __init__(self, in_channels: int, skip_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv = DoubleConv(in_channels + skip_channels, out_channels)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(
            x, size=skip.shape[-2:], mode="bilinear", align_corners=False
        )
        return self.conv(torch.cat([x, skip], dim=1))


class UNet(nn.Module):
    def __init__(
        self,
        encoder: str = "resnet18",
        pretrained: bool = True,
        decoder_channels: tuple[int, ...] = (256, 128, 64, 32),
        classes: int = 1,
    ) -> None:
        super().__init__()
        self.encoder = ResNetEncoder(encoder, pretrained)
        channels = self.encoder.out_channels

        self.decoder4 = DecoderBlock(channels[4], channels[3], decoder_channels[0])
        self.decoder3 = DecoderBlock(
            decoder_channels[0], channels[2], decoder_channels[1]
        )
        self.decoder2 = DecoderBlock(
            decoder_channels[1], channels[1], decoder_channels[2]
        )
        self.decoder1 = DecoderBlock(
            decoder_channels[2], channels[0], decoder_channels[3]
        )
        self.head = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            DoubleConv(decoder_channels[3], decoder_channels[3] // 2),
            nn.Conv2d(decoder_channels[3] // 2, classes, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        c0, c1, c2, c3, c4 = self.encoder(x)
        x = self.decoder4(c4, c3)
        x = self.decoder3(x, c2)
        x = self.decoder2(x, c1)
        x = self.decoder1(x, c0)
        return self.head(x)


def build_model(config) -> UNet:
    return UNet(
        encoder=str(config.encoder),
        pretrained=bool(config.pretrained),
        decoder_channels=tuple(int(channel) for channel in config.decoder_channels),
        classes=int(config.get("classes", 1)),
    )
