"""大纲第 7 节的小型卷积网络。从头训练，不使用 Dropout，也不使用预训练。"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

if __name__ == "__main__" and __package__ in {None, ""}:
    _PROJECT_ROOT = Path(__file__).resolve().parents[1]
    if str(_PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(_PROJECT_ROOT))

import torch
from torch import nn

from src.config import load_config


class ModelError(RuntimeError):
    """网络结构偏离了实验大纲第 7 节。"""


class SmallCNN(nn.Module):
    """六层 3×3 卷积。padding 为 1，因此池化前的高宽保持不变。

    卷积不带偏置，因为后面紧跟 BatchNorm。每两层卷积之后做一次 2×2 最大池化，
    32×32 会变成 16、8、4。最后是 256 维全连接层和 10 类输出。
    """

    def __init__(self, channels: list[int], fc_dim: int, num_classes: int) -> None:
        super().__init__()
        if channels != [64, 64, 128, 128, 256, 256]:
            raise ModelError("容量检查之前，通道数必须是 64、64、128、128、256、256。")
        if fc_dim != 256 or num_classes != 10:
            raise ModelError("全连接宽度必须是 256，输出必须是 10 类。")
        blocks: list[nn.Module] = []
        in_channels = 3
        for index, out_channels in enumerate(channels):
            blocks.append(
                nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False)
            )
            blocks.append(nn.BatchNorm2d(out_channels))
            blocks.append(nn.ReLU(inplace=True))
            if index % 2 == 1:
                blocks.append(nn.MaxPool2d(kernel_size=2))
            in_channels = out_channels
        self.features = nn.Sequential(*blocks)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(channels[-1] * 4 * 4, fc_dim),
            nn.ReLU(inplace=True),
            nn.Linear(fc_dim, num_classes),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(images))


def build_model(config: dict[str, Any] | None = None) -> SmallCNN:
    cfg = config or load_config()
    if float(cfg["model"]["dropout"]) != 0.0:
        raise ModelError("这个网络不使用 Dropout。")
    return SmallCNN(
        [int(channel) for channel in cfg["model"]["channels"]],
        int(cfg["model"]["fc_dim"]),
        int(cfg["dataset"]["num_classes"]),
    )


def parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


def main() -> None:
    model = build_model()
    images = torch.zeros(2, 3, 32, 32)
    logits = model(images)
    if tuple(logits.shape) != (2, 10):
        raise ModelError(f"输出形状应为 (2, 10)，实际 {tuple(logits.shape)}。")
    print("gpu_required_for_this_step: false")
    print(f"parameter_count: {parameter_count(model)}")
    print(f"output_shape: {tuple(logits.shape)}")


if __name__ == "__main__":
    main()
