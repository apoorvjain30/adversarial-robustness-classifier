"""Evaluation engine for single-image diagnostics and multi-epsilon robustness benchmarks."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import matplotlib
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.attacks import AttackResult, run_attack
from src.defences import predict_with_defence

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


@dataclass
class TopKPrediction:
    """Top-K class label and probability pair."""

    label: str
    class_idx: int
    confidence: float


@dataclass
class DefenceEvalRow:
    """Single-image defence outcome against an adversarial example."""

    defence_name: str
    predicted_label: str
    predicted_idx: int
    confidence: float
    recovered_clean_pred: bool
    latency_ms: float
    sanitized_image: torch.Tensor


@dataclass
class SingleImageReport:
    """Complete evaluation report for one input image under attack and defences."""

    clean_top_k: list[TopKPrediction]
    adv_top_k: list[TopKPrediction]
    attack_result: AttackResult
    attack_succeeded: bool
    confidence_drop: float
    psnr_db: float
    clean_latency_ms: float
    defence_rows: list[DefenceEvalRow]


def _top_k_from_probs(probs: torch.Tensor, class_names: list[str], k: int = 3) -> list[TopKPrediction]:
    k = min(k, probs.size(-1))
    values, indices = torch.topk(probs[0], k=k)
    return [
        TopKPrediction(
            label=class_names[int(idx)] if int(idx) < len(class_names) else f"class_{int(idx)}",
            class_idx=int(idx),
            confidence=float(val),
        )
        for val, idx in zip(values.tolist(), indices.tolist())
    ]


def _compute_psnr(clean: torch.Tensor, adv: torch.Tensor) -> float:
    mse = float(F.mse_loss(clean, adv).item())
    if mse <= 1e-12:
        return 100.0
    return float(10.0 * torch.log10(torch.tensor(1.0 / mse)).item())


def evaluate_single_image(
    model: nn.Module,
    image: torch.Tensor,
    class_names: list[str],
    attack_name: str = "FGSM",
    eps: float = 0.03,
    steps: int = 10,
    defences: Iterable[str] | None = None,
    true_label_idx: int | None = None,
    smoothing_samples: int = 12,
    top_k: int = 3,
) -> SingleImageReport:
    """Evaluate clean, adversarial, and defended predictions on a single (1, 3, H, W) image."""
    model.eval()
    t0 = time.perf_counter()
    with torch.inference_mode():
        clean_logits = model(image)
        clean_probs = F.softmax(clean_logits, dim=1)
    clean_latency_ms = (time.perf_counter() - t0) * 1000.0

    clean_top_k = _top_k_from_probs(clean_probs, class_names, k=top_k)
    ref_idx = true_label_idx if true_label_idx is not None else clean_top_k[0].class_idx
    target_tensor = torch.tensor([ref_idx], dtype=torch.long, device=image.device)

    attack_res = run_attack(
        attack_name=attack_name,
        model=model,
        images=image,
        labels=target_tensor,
        eps=eps,
        steps=steps,
        targeted=False,
    )

    with torch.inference_mode():
        adv_logits = model(attack_res.adv_images)
        adv_probs = F.softmax(adv_logits, dim=1)
    adv_top_k = _top_k_from_probs(adv_probs, class_names, k=top_k)

    attack_succeeded = adv_top_k[0].class_idx != clean_top_k[0].class_idx
    clean_conf_on_orig = float(clean_probs[0, clean_top_k[0].class_idx].item())
    adv_conf_on_orig = float(adv_probs[0, clean_top_k[0].class_idx].item())
    confidence_drop = clean_conf_on_orig - adv_conf_on_orig
    psnr_db = _compute_psnr(image, attack_res.adv_images)

    if defences is None:
        defences = [
            "JPEG Compression (Q=75)",
            "Bit-Depth Reduction (4-bit)",
            "Median Filter (3x3)",
            "Gaussian Smoothing (r=0.9)",
            "Randomized Smoothing",
        ]

    defence_rows: list[DefenceEvalRow] = []
    for def_name in defences:
        pred = predict_with_defence(
            model=model,
            images=attack_res.adv_images,
            defence_name=def_name,
            smoothing_samples=smoothing_samples,
        )
        pred_idx = int(pred.preds[0].item())
        conf = float(pred.probs[0, pred_idx].item())
        lbl = class_names[pred_idx] if pred_idx < len(class_names) else f"class_{pred_idx}"
        defence_rows.append(
            DefenceEvalRow(
                defence_name=pred.defence_name,
                predicted_label=lbl,
                predicted_idx=pred_idx,
                confidence=conf,
                recovered_clean_pred=(pred_idx == clean_top_k[0].class_idx),
                latency_ms=pred.latency_ms,
                sanitized_image=pred.sanitized_images,
            )
        )

    return SingleImageReport(
        clean_top_k=clean_top_k,
        adv_top_k=adv_top_k,
        attack_result=attack_res,
        attack_succeeded=attack_succeeded,
        confidence_drop=confidence_drop,
        psnr_db=psnr_db,
        clean_latency_ms=clean_latency_ms,
        defence_rows=defence_rows,
    )


@dataclass
class BenchmarkRow:
    """One row of aggregated robustness metrics for a given (epsilon, defence) pair."""

    model_name: str
    attack_name: str
    epsilon: float
    defence_name: str
    accuracy: float
    attack_success_rate: float
    avg_latency_ms: float
    num_samples: int


def run_robustness_benchmark(
    model: nn.Module,
    model_name: str,
    loader: DataLoader,
    device: torch.device,
    attack_name: str = "FGSM",
    epsilons: list[float] | None = None,
    defences: list[str] | None = None,
    steps: int = 7,
    max_samples: int = 128,
    smoothing_samples: int = 8,
) -> list[BenchmarkRow]:
    """Evaluate clean, attacked, and defended accuracy across perturbation budgets."""
    if epsilons is None:
        epsilons = [0.0, 0.01, 0.03, 0.05]
    if defences is None:
        defences = [
            "None (Undefended)",
            "JPEG Compression (Q=75)",
            "Bit-Depth Reduction (4-bit)",
            "Median Filter (3x3)",
            "Randomized Smoothing",
        ]

    model.eval()
    collected_x: list[torch.Tensor] = []
    collected_y: list[torch.Tensor] = []
    total = 0
    for bx, by in loader:
        collected_x.append(bx)
        collected_y.append(by)
        total += bx.size(0)
        if total >= max_samples:
            break

    images = torch.cat(collected_x, dim=0)[:max_samples].to(device)
    labels = torch.cat(collected_y, dim=0)[:max_samples].to(device)
    n = images.size(0)

    with torch.inference_mode():
        clean_preds = model(images).argmax(dim=1)
    clean_correct_mask = clean_preds == labels

    rows: list[BenchmarkRow] = []
    for eps in epsilons:
        if eps == 0.0:
            adv_images = images
        else:
            adv_res = run_attack(
                attack_name=attack_name,
                model=model,
                images=images,
                labels=labels,
                eps=eps,
                steps=steps,
            )
            adv_images = adv_res.adv_images

        for defence in defences:
            pred = predict_with_defence(
                model=model,
                images=adv_images,
                defence_name=defence,
                smoothing_samples=smoothing_samples,
            )
            correct = int((pred.preds == labels).sum().item())
            acc = correct / float(n)

            # ASR is measured among originally correctly classified samples.
            if int(clean_correct_mask.sum().item()) > 0:
                fooled = int(((pred.preds != labels) & clean_correct_mask).sum().item())
                asr = fooled / float(int(clean_correct_mask.sum().item()))
            else:
                asr = 0.0

            rows.append(
                BenchmarkRow(
                    model_name=model_name,
                    attack_name=attack_name,
                    epsilon=float(eps),
                    defence_name=defence,
                    accuracy=round(acc, 4),
                    attack_success_rate=round(asr, 4),
                    avg_latency_ms=round(pred.latency_ms / float(n), 3),
                    num_samples=n,
                )
            )
    return rows


def save_benchmark_artifacts(rows: list[BenchmarkRow], output_dir: Path) -> tuple[Path, Path]:
    """Save benchmark results to JSON and render a publication-ready robustness curve PNG."""
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "benchmark_report.json"
    plot_path = output_dir / "robustness_curve.png"

    json_path.write_text(json.dumps([asdict(r) for r in rows], indent=2), encoding="utf-8")

    # Group by (model_name, defence_name)
    series: dict[str, list[tuple[float, float]]] = {}
    for row in rows:
        key = f"{row.model_name} | {row.defence_name}"
        series.setdefault(key, []).append((row.epsilon, row.accuracy * 100.0))

    fig, ax = plt.subplots(figsize=(8.5, 4.8), dpi=130)
    for label, pts in series.items():
        pts_sorted = sorted(pts, key=lambda p: p[0])
        xs = [p[0] for p in pts_sorted]
        ys = [p[1] for p in pts_sorted]
        ax.plot(xs, ys, marker="o", linewidth=2.0, label=label)

    ax.set_title("Adversarial Robustness Evaluation: Accuracy vs Perturbation Budget (L_inf)")
    ax.set_xlabel("Perturbation Budget (epsilon)")
    ax.set_ylabel("Classification Accuracy (%)")
    ax.set_ylim(0, 105)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(plot_path)
    plt.close(fig)

    return json_path, plot_path
