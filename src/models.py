"""Lightweight deep image classifier loaders and normalization wrappers for CPU execution."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import torch
import torch.nn as nn
import torchvision.models as tv_models

CIFAR10_CLASSES: tuple[str, ...] = (
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)


class NormalizedModel(nn.Module):
    """Wrap a classifier so all forward passes accept [0, 1] tensors directly."""

    def __init__(self, backbone: nn.Module, mean: Sequence[float], std: Sequence[float]) -> None:
        super().__init__()
        self.backbone = backbone
        mean_t = torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1)
        std_t = torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1)
        self.register_buffer("mean", mean_t)
        self.register_buffer("std", std_t)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_norm = (x - self.mean) / self.std
        return self.backbone(x_norm)


class _ResidualBlock(nn.Module):
    """Compact residual block designed for fast CPU CIFAR-10 training and evaluation."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)

        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.relu(out + self.shortcut(x))
        return out


class TinyResNetCIFAR(nn.Module):
    """Compact ~275K parameter ResNet for 32x32 CIFAR-10 images, fast on HP 15s CPUs."""

    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.stage1 = _ResidualBlock(32, 32, stride=1)
        self.stage2 = _ResidualBlock(32, 64, stride=2)
        self.stage3 = _ResidualBlock(64, 128, stride=2)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(128, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.pool(x).flatten(1)
        return self.fc(x)


@dataclass
class LoadedClassifier:
    """Loaded classifier bundle with class names, input resolution, and parameter count."""

    model: NormalizedModel
    class_names: list[str]
    input_size: int
    model_name: str
    num_params: int


IMAGENET_MODEL_SPECS = {
    "MobileNetV2 (HP 15s Recommended)": (
        tv_models.mobilenet_v2,
        tv_models.MobileNet_V2_Weights.DEFAULT,
    ),
    "ShuffleNetV2 x1.0 (Ultra-Light CPU)": (
        tv_models.shufflenet_v2_x1_0,
        tv_models.ShuffleNet_V2_X1_0_Weights.DEFAULT,
    ),
    "ResNet-18 (Standard Baseline)": (
        tv_models.resnet18,
        tv_models.ResNet18_Weights.DEFAULT,
    ),
}


def load_imagenet_classifier(
    model_key: str = "MobileNetV2 (HP 15s Recommended)",
    device: torch.device | None = None,
) -> LoadedClassifier:
    """Load a lightweight pretrained ImageNet model wrapped for [0, 1] inputs."""
    if model_key not in IMAGENET_MODEL_SPECS:
        raise ValueError(f"Unsupported model '{model_key}'. Choose from {list(IMAGENET_MODEL_SPECS)}")

    builder, weights = IMAGENET_MODEL_SPECS[model_key]
    backbone = builder(weights=weights)
    backbone.eval()

    wrapped = NormalizedModel(backbone=backbone, mean=IMAGENET_MEAN, std=IMAGENET_STD)
    if device is not None:
        wrapped = wrapped.to(device)
    wrapped.eval()

    categories = list(weights.meta.get("categories", [f"class_{i}" for i in range(1000)]))
    num_params = sum(p.numel() for p in wrapped.parameters())
    return LoadedClassifier(
        model=wrapped,
        class_names=categories,
        input_size=224,
        model_name=model_key,
        num_params=num_params,
    )


def create_cifar_classifier(
    checkpoint_path: Path | None = None,
    device: torch.device | None = None,
    label: str = "TinyResNet-CIFAR10",
) -> LoadedClassifier:
    """Instantiate TinyResNetCIFAR and optionally restore a saved checkpoint."""
    backbone = TinyResNetCIFAR(num_classes=10)
    wrapped = NormalizedModel(backbone=backbone, mean=CIFAR10_MEAN, std=CIFAR10_STD)
    if checkpoint_path is not None and checkpoint_path.exists():
        state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        wrapped.load_state_dict(state)
    if device is not None:
        wrapped = wrapped.to(device)
    wrapped.eval()
    num_params = sum(p.numel() for p in wrapped.parameters())
    return LoadedClassifier(
        model=wrapped,
        class_names=list(CIFAR10_CLASSES),
        input_size=32,
        model_name=label,
        num_params=num_params,
    )
