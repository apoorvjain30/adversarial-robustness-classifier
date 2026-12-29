"""Adversarial attack implementations operating in [0, 1] pixel space."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class AttackResult:
    """Container for adversarial examples and perturbation diagnostics."""

    adv_images: torch.Tensor
    perturbation: torch.Tensor
    linf_norm: float
    l2_norm: float
    latency_ms: float
    attack_name: str
    epsilon: float


def _compute_norms(delta: torch.Tensor) -> tuple[float, float]:
    """Compute mean per-sample L_inf and L_2 norms across a batch."""
    flat = delta.detach().reshape(delta.size(0), -1)
    linf = float(flat.abs().max(dim=1).values.mean().item())
    l2 = float(torch.linalg.vector_norm(flat, ord=2, dim=1).mean().item())
    return linf, l2


def _ensure_grad_off(model: nn.Module) -> None:
    """Freeze model weights during input-space optimization to save CPU memory."""
    for param in model.parameters():
        param.requires_grad_(False)


def fgsm_attack(
    model: nn.Module,
    images: torch.Tensor,
    labels: torch.Tensor,
    eps: float = 0.03,
    targeted: bool = False,
    **_: object,
) -> AttackResult:
    """Fast Gradient Sign Method (Goodfellow et al., 2014) under L_inf constraint."""
    t0 = time.perf_counter()
    if eps <= 0:
        zeros = torch.zeros_like(images)
        return AttackResult(images.detach().clone(), zeros, 0.0, 0.0, 0.0, "FGSM", eps)

    model.eval()
    _ensure_grad_off(model)

    x_adv = images.detach().clone().requires_grad_(True)
    logits = model(x_adv)
    loss = F.cross_entropy(logits, labels)
    grad = torch.autograd.grad(loss, x_adv, retain_graph=False, create_graph=False)[0]

    direction = -grad.sign() if targeted else grad.sign()
    x_adv = torch.clamp(images.detach() + eps * direction, 0.0, 1.0)
    delta = x_adv - images.detach()
    linf, l2 = _compute_norms(delta)
    latency_ms = (time.perf_counter() - t0) * 1000.0
    return AttackResult(x_adv.detach(), delta.detach(), linf, l2, latency_ms, "FGSM", eps)


def _iterative_linf_attack(
    model: nn.Module,
    images: torch.Tensor,
    labels: torch.Tensor,
    eps: float,
    alpha: float | None,
    steps: int,
    random_start: bool,
    targeted: bool,
    attack_name: str,
) -> AttackResult:
    """Shared iterative L_inf attack engine for BIM/I-FGSM and PGD."""
    t0 = time.perf_counter()
    if eps <= 0 or steps <= 0:
        zeros = torch.zeros_like(images)
        return AttackResult(images.detach().clone(), zeros, 0.0, 0.0, 0.0, attack_name, eps)

    model.eval()
    _ensure_grad_off(model)

    step_size = alpha if alpha is not None else max(eps / max(steps, 1) * 1.5, eps / 4.0)
    x_orig = images.detach()

    if random_start:
        x_adv = x_orig + torch.empty_like(x_orig).uniform_(-eps, eps)
        x_adv = torch.clamp(x_adv, 0.0, 1.0)
    else:
        x_adv = x_orig.clone()

    for _ in range(steps):
        x_adv.requires_grad_(True)
        logits = model(x_adv)
        loss = F.cross_entropy(logits, labels)
        grad = torch.autograd.grad(loss, x_adv, retain_graph=False, create_graph=False)[0]

        with torch.no_grad():
            direction = -grad.sign() if targeted else grad.sign()
            x_adv = x_adv + step_size * direction
            delta = torch.clamp(x_adv - x_orig, -eps, eps)
            x_adv = torch.clamp(x_orig + delta, 0.0, 1.0)

    delta = x_adv.detach() - x_orig
    linf, l2 = _compute_norms(delta)
    latency_ms = (time.perf_counter() - t0) * 1000.0
    return AttackResult(x_adv.detach(), delta.detach(), linf, l2, latency_ms, attack_name, eps)


def bim_attack(
    model: nn.Module,
    images: torch.Tensor,
    labels: torch.Tensor,
    eps: float = 0.03,
    alpha: float | None = None,
    steps: int = 7,
    targeted: bool = False,
    **_: object,
) -> AttackResult:
    """Basic Iterative Method (I-FGSM) without random initialization."""
    return _iterative_linf_attack(
        model=model,
        images=images,
        labels=labels,
        eps=eps,
        alpha=alpha,
        steps=steps,
        random_start=False,
        targeted=targeted,
        attack_name="BIM (I-FGSM)",
    )


def pgd_attack(
    model: nn.Module,
    images: torch.Tensor,
    labels: torch.Tensor,
    eps: float = 0.03,
    alpha: float | None = None,
    steps: int = 10,
    random_start: bool = True,
    targeted: bool = False,
    **_: object,
) -> AttackResult:
    """Projected Gradient Descent (Madry et al., 2017) under L_inf constraint."""
    return _iterative_linf_attack(
        model=model,
        images=images,
        labels=labels,
        eps=eps,
        alpha=alpha,
        steps=steps,
        random_start=random_start,
        targeted=targeted,
        attack_name="PGD",
    )


def gaussian_noise_attack(
    model: nn.Module,
    images: torch.Tensor,
    labels: torch.Tensor,
    eps: float = 0.03,
    **_: object,
) -> AttackResult:
    """Non-adversarial uniform/Gaussian noise baseline bounded by [-eps, eps]."""
    del model, labels
    t0 = time.perf_counter()
    if eps <= 0:
        zeros = torch.zeros_like(images)
        return AttackResult(images.detach().clone(), zeros, 0.0, 0.0, 0.0, "Gaussian Noise", eps)

    noise = torch.clamp(torch.randn_like(images) * (eps * 0.5), -eps, eps)
    x_noisy = torch.clamp(images.detach() + noise, 0.0, 1.0)
    delta = x_noisy - images.detach()
    linf, l2 = _compute_norms(delta)
    latency_ms = (time.perf_counter() - t0) * 1000.0
    return AttackResult(x_noisy.detach(), delta.detach(), linf, l2, latency_ms, "Gaussian Noise", eps)


ATTACK_REGISTRY: dict[str, Callable[..., AttackResult]] = {
    "FGSM": fgsm_attack,
    "BIM": bim_attack,
    "PGD": pgd_attack,
    "Gaussian Noise": gaussian_noise_attack,
}


def run_attack(
    attack_name: str,
    model: nn.Module,
    images: torch.Tensor,
    labels: torch.Tensor,
    eps: float = 0.03,
    steps: int = 10,
    targeted: bool = False,
) -> AttackResult:
    """Dispatch an adversarial attack by name using a uniform API."""
    if attack_name not in ATTACK_REGISTRY:
        raise ValueError(f"Unknown attack '{attack_name}'. Available: {list(ATTACK_REGISTRY)}")
    fn = ATTACK_REGISTRY[attack_name]
    return fn(model=model, images=images, labels=labels, eps=eps, steps=steps, targeted=targeted)
