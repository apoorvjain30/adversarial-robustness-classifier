"""Automated unit and integration tests for attacks, defences, hardware config, and evaluator."""

from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset

from src.attacks import run_attack
from src.defences import (
    adversarial_train_step,
    bit_depth_reduction_defence,
    gaussian_smoothing_defence,
    jpeg_compression_defence,
    median_smoothing_defence,
    predict_with_defence,
)
from src.evaluator import evaluate_single_image, run_robustness_benchmark, save_benchmark_artifacts
from src.hardware import configure_cpu_runtime, get_device
from src.models import CIFAR10_CLASSES, create_cifar_classifier
from src.samples import amplify_perturbation_heatmap, create_builtin_samples, pil_to_model_tensor


def test_hardware_defaults_to_cpu() -> None:
    profile = configure_cpu_runtime(prefer_cpu=True)
    assert profile.device == "cpu"
    assert profile.hp15s_compatible_mode is True
    assert 1 <= profile.recommended_threads <= 4
    assert get_device(prefer_cpu=True).type == "cpu"


def test_attacks_respect_linf_and_pixel_bounds() -> None:
    bundle = create_cifar_classifier(device=torch.device("cpu"))
    x = torch.rand(4, 3, 32, 32)
    y = torch.tensor([0, 1, 2, 3], dtype=torch.long)
    eps = 0.04

    for attack_name in ("FGSM", "BIM", "PGD", "Gaussian Noise"):
        res = run_attack(attack_name=attack_name, model=bundle.model, images=x, labels=y, eps=eps, steps=5)
        assert res.adv_images.shape == x.shape
        assert float(res.adv_images.min().item()) >= 0.0 - 1e-6
        assert float(res.adv_images.max().item()) <= 1.0 + 1e-6
        max_delta = float((res.adv_images - x).abs().max().item())
        assert max_delta <= eps + 1e-5, f"{attack_name} exceeded epsilon: {max_delta} > {eps}"


def test_attacks_degrade_linearly_separable_classifier() -> None:
    # Train a tiny CIFAR classifier for a few steps on a synthetic separable task
    # so clean accuracy is high and verify PGD reliably degrades accuracy.
    torch.manual_seed(42)
    bundle = create_cifar_classifier(device=torch.device("cpu"))
    model = bundle.model
    opt = torch.optim.Adam(model.parameters(), lr=5e-3)

    x = torch.zeros(16, 3, 32, 32)
    y = torch.arange(16) % 2
    for i in range(16):
        if y[i] == 0:
            x[i, 0, :, :] = 0.60
            x[i, 2, :, :] = 0.40
        else:
            x[i, 0, :, :] = 0.40
            x[i, 2, :, :] = 0.60

    for _ in range(12):
        for p in model.parameters():
            p.requires_grad_(True)
        model.train()
        opt.zero_grad(set_to_none=True)
        loss = torch.nn.functional.cross_entropy(model(x), y)
        loss.backward()
        opt.step()

    model.eval()
    with torch.inference_mode():
        clean_acc = float((model(x).argmax(dim=1) == y).float().mean().item())
    assert clean_acc >= 0.9

    adv_res = run_attack("PGD", model=model, images=x, labels=y, eps=0.25, steps=10)
    with torch.inference_mode():
        adv_acc = float((model(adv_res.adv_images).argmax(dim=1) == y).float().mean().item())
    assert adv_acc < clean_acc


def test_defences_preserve_shape_and_range() -> None:
    x = torch.rand(2, 3, 32, 32)
    for out in (
        jpeg_compression_defence(x, quality=70),
        bit_depth_reduction_defence(x, bits=4),
        median_smoothing_defence(x, kernel_size=3),
        gaussian_smoothing_defence(x, radius=0.8),
    ):
        assert out.shape == x.shape
        assert float(out.min().item()) >= 0.0
        assert float(out.max().item()) <= 1.0


def test_predict_with_defences_and_randomized_smoothing() -> None:
    bundle = create_cifar_classifier(device=torch.device("cpu"))
    x = torch.rand(2, 3, 32, 32)
    for name in (
        "None (Undefended)",
        "JPEG Compression (Q=75)",
        "Bit-Depth Reduction (4-bit)",
        "Median Filter (3x3)",
        "Gaussian Smoothing (r=0.9)",
        "Randomized Smoothing",
    ):
        pred = predict_with_defence(bundle.model, x, defence_name=name, smoothing_samples=4)
        assert pred.probs.shape == (2, 10)
        assert pred.preds.shape == (2,)


def test_adversarial_train_step_updates_weights() -> None:
    bundle = create_cifar_classifier(device=torch.device("cpu"))
    opt = torch.optim.Adam(bundle.model.parameters(), lr=1e-3)
    x = torch.rand(4, 3, 32, 32)
    y = torch.tensor([0, 1, 2, 3], dtype=torch.long)
    loss_val = adversarial_train_step(bundle.model, opt, x, y, eps=0.03, pgd_steps=2)
    assert loss_val > 0.0


def test_evaluator_single_image_and_benchmark(tmp_path: Path) -> None:
    samples = create_builtin_samples(tmp_path / "samples")
    assert len(samples) == 3

    bundle = create_cifar_classifier(device=torch.device("cpu"))
    sample_img_path = next(iter(samples.values()))
    from PIL import Image

    with Image.open(sample_img_path) as im:
        tensor_img = pil_to_model_tensor(im, input_size=32, device=torch.device("cpu"))

    report = evaluate_single_image(
        model=bundle.model,
        image=tensor_img,
        class_names=list(CIFAR10_CLASSES),
        attack_name="FGSM",
        eps=0.03,
        smoothing_samples=4,
    )
    assert len(report.clean_top_k) == 3
    assert len(report.defence_rows) == 5
    heatmap = amplify_perturbation_heatmap(report.attack_result.perturbation)
    assert heatmap.size == (32, 32)

    ds = TensorDataset(torch.rand(12, 3, 32, 32), torch.randint(0, 10, (12,)))
    loader = DataLoader(ds, batch_size=4)
    rows = run_robustness_benchmark(
        model=bundle.model,
        model_name="TestTinyResNet",
        loader=loader,
        device=torch.device("cpu"),
        attack_name="FGSM",
        epsilons=[0.0, 0.03],
        defences=["None (Undefended)", "JPEG Compression (Q=75)"],
        max_samples=12,
    )
    assert len(rows) == 4
    json_p, plot_p = save_benchmark_artifacts(rows, tmp_path / "reports")
    assert json_p.exists() and plot_p.exists()
