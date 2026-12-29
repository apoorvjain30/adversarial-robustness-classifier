# Adversarial Robustness Evaluation and Defence of Deep Image Classifier

A CPU-first, **HP 15s laptop compatible** PyTorch + Streamlit project that evaluates how subtle adversarial perturbations (`FGSM`, `BIM`, `PGD`) mislead deep image classifiers before real-world deployment and compares defence mechanisms (`JPEG Compression`, `Bit-Depth Reduction`, `Median Filter`, `Gaussian Smoothing`, `Randomized Smoothing`, and `PGD Adversarial Training`).

## Designed for HP 15s Laptop Specs
- **CPU-Only PyTorch Support**: Uses the lightweight CPU PyTorch build (`~132 MB` wheel, no NVIDIA GPU or CUDA required — compatible with Intel UHD/Iris Xe and AMD Radeon integrated graphics).
- **Thermal & RAM Guardrails (`src/hardware.py`)**: Caps PyTorch intra-op threads (`<= 4`) and caps batch sizes (`16` for 8GB RAM, `32` for 16GB RAM), with `num_workers=0` and `zero_grad(set_to_none=True)` to prevent memory spikes.
- **Lightweight Architectures (`src/models.py`)**:
  - **ImageNet Mode**: `MobileNetV2` (~3.5M params), `ShuffleNetV2 x1.0` (~2.3M params), and `ResNet-18` (~11.7M params) for fast real-time CPU inference on arbitrary uploaded images or built-in samples.
  - **CIFAR-10 Benchmark Mode**: Custom `TinyResNetCIFAR` (~275K params) supporting side-by-side comparison between **Standard Training** and **PGD Adversarial Training**.

## Project Structure
```
adversarial-robustness-classifier/
├── app.py                  # Interactive Streamlit Robustness Lab UI
├── cli.py                  # CLI for CPU training & multi-epsilon benchmarking
├── requirements.txt        # HP 15s CPU-friendly Python dependencies
├── run_app.ps1             # One-click PowerShell launcher for Windows
├── src/
│   ├── hardware.py         # CPU/RAM detection & thread/batch tuning
│   ├── models.py           # NormalizedModel wrapper, ImageNet & TinyResNetCIFAR
│   ├── attacks.py          # FGSM, BIM (I-FGSM), PGD, Gaussian Noise baseline
│   ├── defences.py         # Input preprocessing, Randomized Smoothing, Adv. Training
│   ├── evaluator.py        # Single-image diagnostics & multi-epsilon benchmark curves
│   └── samples.py          # Local safety-critical sample generator & CIFAR-10 loader
└── tests/
    └── test_core.py        # Pytest suite for attacks, defences, and evaluator
```

## Quick Start (Windows / HP 15s)

```powershell
# 1. Create and activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install lightweight CPU-only PyTorch + dependencies
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install streamlit numpy pillow matplotlib scikit-learn pandas pytest

# 3. Launch the interactive dashboard
streamlit run app.py
```

Or simply run:
```powershell
.\run_app.ps1
```

## CLI Usage (Training & Benchmarks)
```powershell
# Train standard & adversarially trained TinyResNet on CIFAR-10 (fast CPU subset)
.\.venv\Scripts\python.exe cli.py train --mode standard --epochs 4
.\.venv\Scripts\python.exe cli.py train --mode adversarial --epochs 4 --eps 0.03

# Run multi-epsilon robustness benchmark and export JSON + robustness_curve.png
.\.venv\Scripts\python.exe cli.py benchmark --attack PGD --samples 128
```

## Verification
```powershell
.\.venv\Scripts\python.exe -m pytest -v
```
