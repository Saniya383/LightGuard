from __future__ import annotations

from typing import Tuple

import torch
from torch import nn


class OneDCNNBaseline(nn.Module):
    """
    Simple 1D-CNN baseline.

    The 28x28 image is flattened to a length-784 sequence and processed
    with 1D convolutions, then pooled and classified.
    """

    def __init__(self, num_classes: int) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(1, 64, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2, stride=2),
            nn.Conv1d(64, 128, kernel_size=5, stride=1, padding=2),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Conv1d(128, 256, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool1d(1),
        )
        self.classifier = nn.Linear(256, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        b = x.shape[0]
        x = x.view(b, 1, -1)  # (B, 1, 784)
        x = self.features(x)
        x = x.squeeze(-1)
        return self.classifier(x)


class TemporalBlock(nn.Module):
    """Basic TCN block with dilated causal convolutions."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, dilation: int):
        super().__init__()
        padding = (kernel_size - 1) * dilation
        self.conv1 = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size,
            padding=padding,
            dilation=dilation,
        )
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = (
            nn.Conv1d(in_channels, out_channels, kernel_size=1)
            if in_channels != out_channels
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        out = self.conv1(x)
        # Causal: remove future padding
        out = out[:, :, : x.size(2)]
        out = self.relu(self.bn1(out))
        res = self.downsample(x)
        return self.relu(out + res)


class TCNBaseline(nn.Module):
    """Temporal Convolutional Network baseline over flattened bytes."""

    def __init__(self, num_classes: int) -> None:
        super().__init__()
        layers = []
        in_ch = 1
        for i, out_ch in enumerate([32, 64, 128, 256]):
            layers.append(TemporalBlock(in_ch, out_ch, kernel_size=3, dilation=2**i))
            in_ch = out_ch
        self.tcn = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(in_ch, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        b = x.shape[0]
        x = x.view(b, 1, -1)
        x = self.tcn(x)
        x = self.pool(x).squeeze(-1)
        return self.fc(x)


class CNNBiLSTMBaseline(nn.Module):
    """
    CNN-BiLSTM baseline.

    The image is processed with 2D convs, then each row is treated as a timestep
    for a bidirectional LSTM.
    """

    def __init__(self, num_classes: int, hidden_size: int = 128) -> None:
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        self.lstm = nn.LSTM(
            input_size=64 * 14,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.fc = nn.Linear(hidden_size * 2, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        b = x.size(0)
        x = self.cnn(x)  # (B, 64, H', W')
        b, c, h, w = x.size()
        x = x.permute(0, 2, 1, 3).contiguous().view(b, h, c * w)
        out, _ = self.lstm(x)
        out = out[:, -1, :]
        return self.fc(out)


class ViTBaseline(nn.Module):
    """Small ViT-like model for 28x28 images."""

    def __init__(
        self,
        num_classes: int,
        embed_dim: int = 128,
        num_heads: int = 4,
        num_layers: int = 4,
        patch_size: int = 4,
    ) -> None:
        super().__init__()
        assert 28 % patch_size == 0
        num_patches = (28 // patch_size) ** 2
        self.patch_size = patch_size
        self.num_patches = num_patches

        self.patch_embed = nn.Conv2d(
            1,
            embed_dim,
            kernel_size=patch_size,
            stride=patch_size,
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=num_heads, batch_first=True
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        b = x.size(0)
        x = self.patch_embed(x)  # (B, E, H', W')
        x = x.flatten(2).transpose(1, 2)  # (B, N, E)

        cls_tokens = self.cls_token.expand(b, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)
        x = x + self.pos_embed[:, : x.size(1), :]

        x = self.encoder(x)
        x = self.norm(x[:, 0])  # CLS token
        return self.head(x)


class MAGRUBaseline(nn.Module):
    """
    MAGRU-style baseline: GRU with self-attention on top of byte sequences.
    """

    def __init__(self, num_classes: int, hidden_size: int = 128) -> None:
        super().__init__()
        self.embedding = nn.Linear(1, hidden_size)
        self.gru = nn.GRU(
            input_size=hidden_size,
            hidden_size=hidden_size,
            batch_first=True,
            bidirectional=True,
        )
        self.attention = nn.Linear(hidden_size * 2, 1)
        self.fc = nn.Linear(hidden_size * 2, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        b = x.size(0)
        seq = x.view(b, -1, 1)
        emb = self.embedding(seq)
        out, _ = self.gru(emb)
        scores = self.attention(out).squeeze(-1)
        weights = torch.softmax(scores, dim=1).unsqueeze(-1)
        context = (out * weights).sum(dim=1)
        return self.fc(context)


class ShuffleNetV2Block(nn.Module):
    """Minimal ShuffleNetV2 block used for the baseline."""

    def __init__(self, in_channels: int, out_channels: int, stride: int):
        super().__init__()
        self.stride = stride
        mid = out_channels // 2

        if stride == 1:
            self.branch2 = nn.Sequential(
                nn.Conv2d(in_channels // 2, mid, 1, 1, 0, bias=False),
                nn.BatchNorm2d(mid),
                nn.ReLU(inplace=True),
                nn.Conv2d(mid, mid, 3, stride, 1, groups=mid, bias=False),
                nn.BatchNorm2d(mid),
                nn.Conv2d(mid, mid, 1, 1, 0, bias=False),
                nn.BatchNorm2d(mid),
                nn.ReLU(inplace=True),
            )
        else:
            self.branch1 = nn.Sequential(
                nn.Conv2d(in_channels, in_channels, 3, stride, 1, groups=in_channels, bias=False),
                nn.BatchNorm2d(in_channels),
                nn.Conv2d(in_channels, mid, 1, 1, 0, bias=False),
                nn.BatchNorm2d(mid),
                nn.ReLU(inplace=True),
            )
            self.branch2 = nn.Sequential(
                nn.Conv2d(in_channels, mid, 1, 1, 0, bias=False),
                nn.BatchNorm2d(mid),
                nn.ReLU(inplace=True),
                nn.Conv2d(mid, mid, 3, stride, 1, groups=mid, bias=False),
                nn.BatchNorm2d(mid),
                nn.Conv2d(mid, mid, 1, 1, 0, bias=False),
                nn.BatchNorm2d(mid),
                nn.ReLU(inplace=True),
            )

    def channel_shuffle(self, x: torch.Tensor, groups: int = 2) -> torch.Tensor:
        b, c, h, w = x.size()
        x = x.view(b, groups, c // groups, h, w)
        x = x.permute(0, 2, 1, 3, 4).contiguous()
        return x.view(b, c, h, w)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        if self.stride == 1:
            c = x.shape[1]
            x1, x2 = x[:, : c // 2, :, :], x[:, c // 2 :, :, :]
            out2 = self.branch2(x2)
            out = torch.cat((x1, out2), dim=1)
        else:
            out1 = self.branch1(x)
            out2 = self.branch2(x)
            out = torch.cat((out1, out2), dim=1)
        return self.channel_shuffle(out)


class ShuffleNetV2Baseline(nn.Module):
    """Small ShuffleNetV2-like baseline."""

    def __init__(self, num_classes: int) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, 24, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.ReLU(inplace=True),
        )
        self.stage2 = ShuffleNetV2Block(24, 64, stride=2)
        self.stage3 = ShuffleNetV2Block(64, 128, stride=2)
        self.stage4 = ShuffleNetV2Block(128, 256, stride=2)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(256, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        x = self.stem(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.pool(x).view(x.size(0), -1)
        return self.fc(x)


class GhostNetBaseline(nn.Module):
    """
    GhostNet-style baseline built from Ghost modules only.
    """

    def __init__(self, num_classes: int, ghost_module_cls) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, 16, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
        )
        self.blocks = nn.Sequential(
            ghost_module_cls(16, 32),
            nn.MaxPool2d(2),
            ghost_module_cls(32, 64),
            nn.MaxPool2d(2),
            ghost_module_cls(64, 128),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(128, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        x = self.stem(x)
        x = self.blocks(x)
        x = self.pool(x).view(x.size(0), -1)
        return self.fc(x)


def build_baseline(name: str, num_classes: int, ghost_module_cls=None) -> nn.Module:
    """
    Factory to create baseline models by name.

    Names (case-insensitive):
      - "1d-cnn"
      - "tcn"
      - "cnn-bilstm"
      - "vit"
      - "magru"
      - "shufflenetv2"
      - "ghostnet"
    """
    n = name.lower()
    if n == "1d-cnn":
        return OneDCNNBaseline(num_classes)
    if n == "tcn":
        return TCNBaseline(num_classes)
    if n == "cnn-bilstm":
        return CNNBiLSTMBaseline(num_classes)
    if n == "vit":
        return ViTBaseline(num_classes)
    if n == "magru":
        return MAGRUBaseline(num_classes)
    if n == "shufflenetv2":
        return ShuffleNetV2Baseline(num_classes)
    if n == "ghostnet":
        assert ghost_module_cls is not None, "ghost_module_cls must be provided for GhostNet"
        return GhostNetBaseline(num_classes, ghost_module_cls)
    raise ValueError(f"Unknown baseline model name: {name}")

