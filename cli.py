"""CLI runner for HP 15s CPU adversarial robustness training and benchmarking."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F

from src.defences import adversarial_train_step
from src.evaluator import run_robustness_benchmark, save_benchmark_artifacts
from src.hardware import configure_cpu_runtime
from src.models import create_cifar_classifier
from src.samples import get_cifar10_loaders

PROJECT_ROOT = Path(__file__).resolve().parent


def _train_cifar(
    mode: str,
    epochs: int,
    train_subset: int,
    test_subset: int,
    batch_size: int,
    eps: float,
    device: torch.device,
) -> Path:
    data_dir = PROJECT_ROOT / "data"
    ckpt_dir = PROJECT_ROOT / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    train_loader, test_loader = get_cifar10_loaders(
        data_dir=data_dir,
        train_subset=train_subset,
        test_subset=test_subset,
        batch_size=batch_size,
        download=True,
    )
    bundle = create_cifar_classifier(device=device, label=f"TinyResNet-{mode}")
    model = bundle.model
    optimizer = torch.optim.Adam(model.parameters(), lr=1.5e-3)

    for epoch in range(1, epochs + 1):
        running_loss = 0.0
        steps = 0
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            if mode == "adversarial":
                loss_val = adversarial_train_step(
                    model=model,
                    optimizer=optimizer,
                    images=bx,
                    labels=by,
                    eps=eps,
                    pgd_steps=3,
                )
            else:
                for p in model.parameters():
                    p.requires_grad_(True)
                model.train()
                optimizer.zero_grad(set_to_none=True)
                loss = F.cross_entropy(model(bx), by)
                loss.backward()
                optimizer.step()
                loss_val = float(loss.item())
            running_loss += loss_val
            steps += 1

        model.eval()
        correct = 0
        total = 0
        with torch.inference_mode():
            for bx, by in test_loader:
                bx, by = bx.to(device), by.to(device)
                preds = model(bx).argmax(dim=1)
                correct += int((preds == by).sum().item())
                total += by.size(0)
        acc = 100.0 * correct / max(1, total)
        print(f"[{mode.upper()}] Epoch {epoch}/{epochs} | loss={running_loss / max(1, steps):.4f} | clean_acc={acc:.2f}%")

    ckpt_path = ckpt_dir / f"cifar_{mode}.pt"
    torch.save(model.state_dict(), ckpt_path)
    print(f"Saved checkpoint: {ckpt_path}")
    return ckpt_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Adversarial Robustness Evaluation & Defence CLI (HP 15s CPU-Compatible)"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    train_p = sub.add_parser("train", help="Train Standard or Adversarially Trained TinyResNet on CIFAR-10")
    train_p.add_argument("--mode", choices=["standard", "adversarial"], default="standard")
    train_p.add_argument("--epochs", type=int, default=4)
    train_p.add_argument("--train-subset", type=int, default=4000)
    train_p.add_argument("--test-subset", type=int, default=500)
    train_p.add_argument("--eps", type=float, default=0.03)

    bench_p = sub.add_parser("benchmark", help="Run multi-epsilon robustness benchmark on CIFAR-10")
    bench_p.add_argument("--attack", choices=["FGSM", "BIM", "PGD", "Gaussian Noise"], default="PGD")
    bench_p.add_argument("--samples", type=int, default=128)
    bench_p.add_argument("--steps", type=int, default=7)
    bench_p.add_argument("--checkpoint", type=Path, default=None)

    args = parser.parse_args()
    hw = configure_cpu_runtime(prefer_cpu=True)
    device = torch.device(hw.device)
    print(
        f"Hardware: {hw.os_name} | cores={hw.logical_cores} | RAM={hw.total_ram_gb}GB | "
        f"device={hw.device} | threads={hw.recommended_threads} | batch_size={hw.recommended_batch_size}"
    )

    if args.command == "train":
        _train_cifar(
            mode=args.mode,
            epochs=args.epochs,
            train_subset=args.train_subset,
            test_subset=args.test_subset,
            batch_size=hw.recommended_batch_size,
            eps=args.eps,
            device=device,
        )
    elif args.command == "benchmark":
        _, test_loader = get_cifar10_loaders(
            data_dir=PROJECT_ROOT / "data",
            train_subset=100,
            test_subset=args.samples,
            batch_size=hw.recommended_batch_size,
            download=True,
        )
        models_to_eval: list[tuple[str, Path | None]] = []
        std_ckpt = PROJECT_ROOT / "checkpoints" / "cifar_standard.pt"
        adv_ckpt = PROJECT_ROOT / "checkpoints" / "cifar_adversarial.pt"
        if args.checkpoint is not None:
            models_to_eval.append((args.checkpoint.stem, args.checkpoint))
        else:
            if std_ckpt.exists():
                models_to_eval.append(("Standard TinyResNet", std_ckpt))
            if adv_ckpt.exists():
                models_to_eval.append(("Adv-Trained TinyResNet", adv_ckpt))
            if not models_to_eval:
                models_to_eval.append(("Untrained TinyResNet", None))

        all_rows = []
        for label, ckpt in models_to_eval:
            bundle = create_cifar_classifier(checkpoint_path=ckpt, device=device, label=label)
            rows = run_robustness_benchmark(
                model=bundle.model,
                model_name=label,
                loader=test_loader,
                device=device,
                attack_name=args.attack,
                steps=args.steps,
                max_samples=args.samples,
            )
            all_rows.extend(rows)

        json_path, plot_path = save_benchmark_artifacts(all_rows, PROJECT_ROOT / "reports")
        for r in all_rows:
            print(
                f"{r.model_name:22s} | eps={r.epsilon:.2f} | {r.defence_name:28s} | "
                f"acc={r.accuracy*100:5.1f}% | ASR={r.attack_success_rate*100:5.1f}% | "
                f"{r.avg_latency_ms:.2f} ms/img"
            )
        print(f"Report saved to {json_path} and {plot_path}")


if __name__ == "__main__":
    main()
