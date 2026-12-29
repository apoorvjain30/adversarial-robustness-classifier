"""Image preprocessing, built-in safety-critical sample generation, and CIFAR-10 helpers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


def pil_to_model_tensor(pil_img: Image.Image, input_size: int, device: torch.device) -> torch.Tensor:
    """Resize a PIL image to (1, 3, input_size, input_size) float32 tensor in [0, 1]."""
    resized = pil_img.convert("RGB").resize((input_size, input_size), Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous().unsqueeze(0).to(device)


def tensor_to_pil_display(tensor: torch.Tensor) -> Image.Image:
    """Convert a (1, 3, H, W) or (3, H, W) tensor in [0, 1] to PIL Image."""
    if tensor.dim() == 4:
        tensor = tensor[0]
    arr = (tensor.detach().clamp(0.0, 1.0).permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def amplify_perturbation_heatmap(delta: torch.Tensor, gain: float = 12.0) -> Image.Image:
    """Visualize subtle perturbations by centering at 0.5 and amplifying magnitude."""
    if delta.dim() == 4:
        delta = delta[0]
    vis = torch.clamp(0.5 + delta.detach().cpu() * gain, 0.0, 1.0)
    arr = (vis.permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def create_builtin_samples(samples_dir: Path) -> dict[str, Path]:
    """Generate clean, deterministic safety-critical sample images locally if absent."""
    samples_dir.mkdir(parents=True, exist_ok=True)
    generated: dict[str, Path] = {}

    # 1. Traffic Stop-Sign style octagonal scene
    stop_path = samples_dir / "sample_traffic_stop.png"
    if not stop_path.exists():
        img = Image.new("RGB", (224, 224), (135, 190, 235))
        draw = ImageDraw.Draw(img)
        draw.rectangle([0, 150, 224, 224], fill=(80, 85, 90))
        draw.rectangle([107, 130, 117, 224], fill=(120, 120, 125))
        cx, cy, r = 112, 92, 54
        oct_pts = [
            (cx + int(r * np.cos(a)), cy + int(r * np.sin(a)))
            for a in np.linspace(np.pi / 8, 2 * np.pi + np.pi / 8, 8, endpoint=False)
        ]
        draw.polygon(oct_pts, fill=(205, 30, 35), outline=(245, 245, 245))
        draw.rectangle([78, 84, 146, 100], fill=(250, 250, 250))
        img.save(stop_path)
    generated["Traffic Stop Sign (Synthetic)"] = stop_path

    # 2. Geometric Digital Clock / Dial pattern
    dial_path = samples_dir / "sample_analog_clock.png"
    if not dial_path.exists():
        img = Image.new("RGB", (224, 224), (240, 238, 232))
        draw = ImageDraw.Draw(img)
        draw.ellipse([32, 32, 192, 192], fill=(255, 255, 255), outline=(35, 35, 45), width=6)
        for angle in np.linspace(0, 2 * np.pi, 12, endpoint=False):
            x1 = 112 + int(64 * np.cos(angle))
            y1 = 112 + int(64 * np.sin(angle))
            x2 = 112 + int(74 * np.cos(angle))
            y2 = 112 + int(74 * np.sin(angle))
            draw.line([x1, y1, x2, y2], fill=(40, 40, 45), width=3)
        draw.line([112, 112, 112, 58], fill=(25, 25, 30), width=5)
        draw.line([112, 112, 155, 112], fill=(190, 40, 40), width=4)
        img.save(dial_path)
    generated["Analog Dial / Clock (Synthetic)"] = dial_path

    # 3. High-contrast Checker / Zebra Crossing pattern
    zebra_path = samples_dir / "sample_crosswalk.png"
    if not zebra_path.exists():
        img = Image.new("RGB", (224, 224), (55, 60, 68))
        draw = ImageDraw.Draw(img)
        for y in range(24, 204, 34):
            draw.rectangle([28, y, 196, y + 18], fill=(238, 238, 232))
        img.save(zebra_path)
    generated["Crosswalk Pattern (Synthetic)"] = zebra_path

    return generated


def get_cifar10_loaders(
    data_dir: Path,
    train_subset: int = 4000,
    test_subset: int = 500,
    batch_size: int = 32,
    download: bool = True,
) -> tuple[DataLoader, DataLoader]:
    """Build lightweight CIFAR-10 loaders capped for quick CPU execution on HP 15s."""
    to_tensor = transforms.ToTensor()
    train_ds = datasets.CIFAR10(root=str(data_dir), train=True, download=download, transform=to_tensor)
    test_ds = datasets.CIFAR10(root=str(data_dir), train=False, download=download, transform=to_tensor)

    if 0 < train_subset < len(train_ds):
        train_ds = Subset(train_ds, list(range(train_subset)))
    if 0 < test_subset < len(test_ds):
        test_ds = Subset(test_ds, list(range(test_subset)))

    # num_workers=0 avoids Windows multiprocessing memory duplication on 8GB laptops.
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    return train_loader, test_loader
