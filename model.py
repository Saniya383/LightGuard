from __future__ import annotations

from dataclasses import dataclass
from typing import List

import torch
from torch import nn


@dataclass
class LightGuardConfig:


    num_classes: int = 14  
    input_channels: int = 1


class GhostModule(nn.Module):
    

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 1,
        ratio: int = 2,
        stride: int = 1,
        relu: bool = True,
    ) -> None:
        super().__init__()
        init_channels = int(out_channels / ratio)
        new_channels = out_channels - init_channels

        padding = kernel_size // 2

        self.primary_conv = nn.Sequential(
            nn.Conv2d(
                in_channels,
                init_channels,
                kernel_size,
                stride=stride,
                padding=padding,
                bias=False,
            ),
            nn.BatchNorm2d(init_channels),
            nn.ReLU(inplace=True) if relu else nn.Identity(),
        )

        self.cheap_operation = nn.Sequential(
            nn.Conv2d(
                init_channels,
                new_channels,
                kernel_size=3,
                stride=1,
                padding=1,
                groups=init_channels,
                bias=False,
            ),
            nn.BatchNorm2d(new_channels),
            nn.ReLU(inplace=True) if relu else nn.Identity(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        x_primary = self.primary_conv(x)
        x_cheap = self.cheap_operation(x_primary)
        out = torch.cat([x_primary, x_cheap], dim=1)
        return out


class ChannelShuffle(nn.Module):
    """Channel shuffle layer used in ShuffleNetV2."""

    def __init__(self, groups: int = 2) -> None:
        super().__init__()
        self.groups = groups

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        b, c, h, w = x.size()
        assert (
            c % self.groups == 0
        ), "Number of channels must be divisible by groups for channel shuffle."
        channels_per_group = c // self.groups

        x = x.view(b, self.groups, channels_per_group, h, w)
        x = torch.transpose(x, 1, 2).contiguous()
        x = x.view(b, c, h, w)
        return x


class LRBStride1(nn.Module):

    def __init__(self, in_channels: int) -> None:
        super().__init__()
        branch_channels = in_channels // 2
        self.branch1_channels = branch_channels
        self.branch2_channels = in_channels - branch_channels

        # Branch 2: two Ghost modules with an internal residual (shortcut)
        # matching Fig. 5(a) – basic block (stride=1).
        self.branch2_ghost1 = GhostModule(self.branch2_channels, self.branch2_channels)
        self.branch2_ghost2 = GhostModule(self.branch2_channels, self.branch2_channels)

        self.channel_shuffle = ChannelShuffle(groups=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        x1, x2 = torch.split(x, [self.branch1_channels, self.branch2_channels], dim=1)
        y = self.branch2_ghost1(x2)
        z = self.branch2_ghost2(y)
        out2 = z + y  # shortcut connection inside branch 2
        out = torch.cat((x1, out2), dim=1)
        out = self.channel_shuffle(out)
        return out


class LRBStride2(nn.Module):

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        assert (
            out_channels >= in_channels
        ), "Output channels must be >= input channels for stride-2 LRB."

        mid_channels = out_channels // 2
        branch1_channels = out_channels - mid_channels  # Ensure total equals out_channels

        self.branch1 = nn.Sequential(
            nn.Conv2d(
                in_channels,
                branch1_channels,
                kernel_size=3,
                stride=2,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(branch1_channels),
        )

        self.branch2_ghost1 = GhostModule(
            in_channels, mid_channels, kernel_size=1, stride=1
        )
        self.branch2_dw = nn.Sequential(
            nn.Conv2d(
                mid_channels,
                mid_channels,
                kernel_size=3,
                stride=2,
                padding=1,
                groups=mid_channels,
                bias=False,
            ),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
        )
        self.branch2_ghost2 = GhostModule(
            mid_channels, mid_channels, kernel_size=1, stride=1
        )

        self.channel_shuffle = ChannelShuffle(groups=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        out1 = self.branch1(x)
        y = self.branch2_ghost1(x)
        z = self.branch2_dw(y)
        w = self.branch2_ghost2(z)
        out2 = w + z  # shortcut connection inside branch 2
        out = torch.cat((out1, out2), dim=1)
        out = self.channel_shuffle(out)
        return out


class LightGuardModel(nn.Module):
   

    def __init__(self, config: LightGuardConfig) -> None:
        super().__init__()
        self.config = config

        layers: List[nn.Module] = []

        # Initial convolution layer: 32 filters, 3x3, stride 2
        layers.append(
            nn.Sequential(
                nn.Conv2d(
                    config.input_channels,
                    32,
                    kernel_size=3,
                    stride=2,
                    padding=1,
                    bias=False,
                ),
                nn.BatchNorm2d(32),
                nn.ReLU(inplace=True),
            )
        )

        # LRB stack roughly based on the paper figure:
        # D32 -> D32 (s1) -> D32 (s1) -> D64 (s2) -> D64 (s1)
        # -> D128 (s2) -> D128 (s1) -> D256 (s2) -> D256 (s1)
        channels = 32

        def add_stride1(c: int) -> None:
            layers.append(LRBStride1(c))

        def add_stride2(cin: int, cout: int) -> None:
            layers.append(LRBStride2(cin, cout))

        add_stride1(32)
        add_stride1(32)
        add_stride2(32, 64)
        channels = 64
        add_stride1(channels)
        add_stride2(channels, 128)
        channels = 128
        add_stride1(channels)
        add_stride2(channels, 256)
        channels = 256
        add_stride1(channels)

        self.features = nn.Sequential(*layers)
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(channels, config.num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        x = self.features(x)
        x = self.global_pool(x)
        x = torch.flatten(x, 1)
        logits = self.classifier(x)
        return logits


def build_lightguard(num_classes: int) -> LightGuardModel:
    """Factory to build a LightGuardModel with the given number of classes."""
    cfg = LightGuardConfig(num_classes=num_classes)
    return LightGuardModel(cfg)
