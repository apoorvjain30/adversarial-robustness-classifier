"""Adversarial defence mechanisms (input-sanitization and model-level defences)."""

from __future__ import annotations

import io
import time
from dataclasses import dataclass
from typing import Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageFilter

from src.attacks import pgd_attack


@dataclass
class DefencePrediction:
    """Output from applying a defence and evaluating a classifier."""

    defence_name: str
    sanitized_images: torch.Tensor
    logits: torch.Tensor
    probs: torch.Tensor
    preds: torch.Tensor
    latency_ms: float


def _tensor_to_pil(img_tensor: torch.Tensor) -> Image.Image:
    """Convert a (C, H, W) tensor in [0, 1] to a PIL RGB image."""
    arr = (img_tensor.detach().clamp(0.0, 1.0).permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def _pil_to_tensor(pil_img: Image.Image, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Convert a PIL RGB image back to a (C, H, W) tensor in [0, 1]."""
    arr = np.asarray(pil_img, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).to(device=device, dtype=dtype)


def jpeg_compression_defence(images: torch.Tensor, quality: int = 75) -> torch.Tensor:
    """Apply in-memory JPEG compression to strip high-frequency adversarial perturbations."""
    quality = int(max(10, min(95, quality)))
    out = []
    for img in images:
        pil_img = _tensor_to_pil(img)
        buf = io.BytesIO()
        pil_img.save(buf, format="JPEG", quality=quality)
        buf.seek(0)
        decoded = Image.open(buf).convert("RGB")
        out.append(_pil_to_tensor(decoded, images.device, images.dtype))
    return torch.stack(out, dim=0)


def bit_depth_reduction_defence(images: torch.Tensor, bits: int = 4) -> torch.Tensor:
    """Quantize pixel intensities to 2^bits levels (Feature Squeezing)."""
    bits = int(max(1, min(8, bits)))
    levels = float((1 << bits) - 1)
    return torch.round(images.clamp(0.0, 1.0) * levels) / levels


def median_smoothing_defence(images: torch.Tensor, kernel_size: int = 3) -> torch.Tensor:
    """Apply spatial median filtering to suppress localized pixel-level perturbations."""
    size = int(kernel_size)
    if size % 2 == 0:
        size += 1
    out = []
    for img in images:
        pil_img = _tensor_to_pil(img)
        filtered = pil_img.filter(ImageFilter.MedianFilter(size=size))
        out.append(_pil_to_tensor(filtered, images.device, images.dtype))
    return torch.stack(out, dim=0)


def gaussian_smoothing_defence(images: torch.Tensor, radius: float = 1.0) -> torch.Tensor:
    """Apply spatial Gaussian blur to attenuate high-frequency adversarial noise."""
    out = []
    for img in images:
        pil_img = _tensor_to_pil(img)
        filtered = pil_img.filter(ImageFilter.GaussianBlur(radius=float(radius)))
        out.append(_pil_to_tensor(filtered, images.device, images.dtype))
    return torch.stack(out, dim=0)


@torch.inference_mode()
def randomized_smoothing_predict(
    model: nn.Module,
    images: torch.Tensor,
    sigma: float = 0.06,
    n_samples: int = 12,
) -> DefencePrediction:
    """Monte Carlo randomized smoothing: average predictions over Gaussian-perturbed copies."""
    t0 = time.perf_counter()
    model.eval()
    n_samples = max(1, int(n_samples))
    prob_sum = None
    logit_sum = None

    for _ in range(n_samples):
        noisy = torch.clamp(images + torch.randn_like(images) * sigma, 0.0, 1.0)
        logits = model(noisy)
        probs = F.softmax(logits, dim=1)
        logit_sum = logits if logit_sum is None else (logit_sum + logits)
        prob_sum = probs if prob_sum is None else (prob_sum + probs)

    mean_logits = logit_sum / float(n_samples)
    mean_probs = prob_sum / float(n_samples)
    preds = mean_probs.argmax(dim=1)
    latency_ms = (time.perf_counter() - t0) * 1000.0
    return DefencePrediction(
        defence_name=f"Randomized Smoothing (n={n_samples}, sigma={sigma:.2f})",
        sanitized_images=images.detach(),
        logits=mean_logits,
        probs=mean_probs,
        preds=preds,
        latency_ms=latency_ms,
    )


PREPROCESS_DEFENCE_REGISTRY: dict[str, Callable[[torch.Tensor], torch.Tensor]] = {
    "None (Undefended)": lambda x: x,
    "JPEG Compression (Q=75)": lambda x: jpeg_compression_defence(x, quality=75),
    "Bit-Depth Reduction (4-bit)": lambda x: bit_depth_reduction_defence(x, bits=4),
    "Median Filter (3x3)": lambda x: median_smoothing_defence(x, kernel_size=3),
    "Gaussian Smoothing (r=0.9)": lambda x: gaussian_smoothing_defence(x, radius=0.9),
}


@torch.inference_mode()
def predict_with_defence(
    model: nn.Module,
    images: torch.Tensor,
    defence_name: str,
    smoothing_samples: int = 12,
    smoothing_sigma: float = 0.06,
) -> DefencePrediction:
    """Run inference on images using the specified defence strategy."""
    model.eval()
    if defence_name == "Randomized Smoothing":
        return randomized_smoothing_predict(
            model=model,
            images=images,
            sigma=smoothing_sigma,
            n_samples=smoothing_samples,
        )

    if defence_name not in PREPROCESS_DEFENCE_REGISTRY:
        raise ValueError(
            f"Unknown defence '{defence_name}'. Available: "
            f"{list(PREPROCESS_DEFENCE_REGISTRY) + ['Randomized Smoothing']}"
        )

    t0 = time.perf_counter()
    sanitized = PREPROCESS_DEFENCE_REGISTRY[defence_name](images)
    logits = model(sanitized)
    probs = F.softmax(logits, dim=1)
    preds = probs.argmax(dim=1)
    latency_ms = (time.perf_counter() - t0) * 1000.0
    return DefencePrediction(
        defence_name=defence_name,
        sanitized_images=sanitized.detach(),
        logits=logits,
        probs=probs,
        preds=preds,
        latency_ms=latency_ms,
    )


def adversarial_train_step(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    images: torch.Tensor,
    labels: torch.Tensor,
    eps: float = 0.03,
    pgd_steps: int = 3,
    mix_clean_ratio: float = 0.5,
) -> float:
    """Perform one lightweight adversarial training step suitable for CPU execution."""
    model.eval()
    adv_res = pgd_attack(model=model, images=images, labels=labels, eps=eps, steps=pgd_steps)
    adv_images = adv_res.adv_images

    # Re-enable parameter gradients for training update.
    for param in model.parameters():
        param.requires_grad_(True)

    model.train()
    optimizer.zero_grad(set_to_none=True)

    clean_logits = model(images)
    adv_logits = model(adv_images)
    loss_clean = F.cross_entropy(clean_logits, labels)
    loss_adv = F.cross_entropy(adv_logits, labels)
    loss = mix_clean_ratio * loss_clean + (1.0 - mix_clean_ratio) * loss_adv

    loss.backward()
    optimizer.step()
    return float(loss.item())
