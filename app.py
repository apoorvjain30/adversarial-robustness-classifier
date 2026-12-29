"""Interactive Streamlit dashboard for Adversarial Robustness Evaluation & Defence."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st
import torch
import torch.nn.functional as F
from PIL import Image

from src.attacks import ATTACK_REGISTRY
from src.defences import PREPROCESS_DEFENCE_REGISTRY, adversarial_train_step
from src.evaluator import (
    SingleImageReport,
    evaluate_single_image,
    run_robustness_benchmark,
    save_benchmark_artifacts,
)
from src.hardware import HardwareProfile, configure_cpu_runtime
from src.models import (
    IMAGENET_MODEL_SPECS,
    LoadedClassifier,
    create_cifar_classifier,
    load_imagenet_classifier,
)
from src.samples import (
    amplify_perturbation_heatmap,
    create_builtin_samples,
    get_cifar10_loaders,
    pil_to_model_tensor,
    tensor_to_pil_display,
)

PROJECT_ROOT = Path(__file__).resolve().parent
SAMPLES_DIR = PROJECT_ROOT / "samples"
DATA_DIR = PROJECT_ROOT / "data"
CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"
REPORTS_DIR = PROJECT_ROOT / "reports"

ALL_DEFENCES = [
    "JPEG Compression (Q=75)",
    "Bit-Depth Reduction (4-bit)",
    "Median Filter (3x3)",
    "Gaussian Smoothing (r=0.9)",
    "Randomized Smoothing",
]

st.set_page_config(
    page_title="Adversarial robustness evaluation and defence",
    page_icon=":material/shield:",
    layout="wide",
)


@st.cache_resource
def init_runtime() -> HardwareProfile:
    """Configure CPU threads once per server process for HP 15s stability."""
    return configure_cpu_runtime(prefer_cpu=True)


@st.cache_resource
def get_cached_classifier(model_choice: str) -> LoadedClassifier:
    """Load and cache the selected deep image classifier on CPU."""
    device = torch.device("cpu")
    if model_choice in IMAGENET_MODEL_SPECS:
        return load_imagenet_classifier(model_key=model_choice, device=device)
    if model_choice == "TinyResNet-CIFAR10 (Standard Checkpoint)":
        ckpt = CHECKPOINTS_DIR / "cifar_standard.pt"
        return create_cifar_classifier(
            checkpoint_path=ckpt if ckpt.exists() else None,
            device=device,
            label="TinyResNet-CIFAR10 (Standard)",
        )
    if model_choice == "TinyResNet-CIFAR10 (Adversarially Trained)":
        ckpt = CHECKPOINTS_DIR / "cifar_adversarial.pt"
        return create_cifar_classifier(
            checkpoint_path=ckpt if ckpt.exists() else None,
            device=device,
            label="TinyResNet-CIFAR10 (Adv-Trained)",
        )
    raise ValueError(f"Unknown model choice: {model_choice}")


def _init_session_state() -> None:
    defaults: dict[str, object] = {
        "single_report": None,
        "single_input_pil": None,
        "single_model_name": None,
        "benchmark_df": None,
        "benchmark_json": None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


hw_profile = init_runtime()
_init_session_state()
builtin_samples = create_builtin_samples(SAMPLES_DIR)

with st.container(horizontal=True, vertical_alignment="center"):
    st.title("Adversarial robustness evaluation & defence", anchor=False)
    st.badge(
        f"CPU mode ({hw_profile.recommended_threads} threads)",
        icon=":material/memory:",
        color="blue",
    )

st.caption(
    "Evaluate how subtle pixel perturbations mislead deep image classifiers and compare "
    "inference-time and training-time defences — tuned for HP 15s laptops."
)

mode = st.segmented_control(
    "Workspace mode",
    [
        "Single image attack & defence",
        "CIFAR-10 benchmark & training",
        "Hardware & architecture",
    ],
    default="Single image attack & defence",
    required=True,
    key="workspace_mode",
    label_visibility="collapsed",
)

# ---------------------------------------------------------------------------
# MODE 1: Single Image Attack & Defence Lab
# ---------------------------------------------------------------------------
if mode == "Single image attack & defence":
    model_options = list(IMAGENET_MODEL_SPECS.keys()) + [
        "TinyResNet-CIFAR10 (Standard Checkpoint)",
        "TinyResNet-CIFAR10 (Adversarially Trained)",
    ]

    with st.sidebar:
        st.subheader("Evaluation configuration")
        selected_model_key = st.selectbox(
            "Classifier model",
            model_options,
            index=0,
            key="single_model_select",
        )
        image_source = st.segmented_control(
            "Image source",
            ["Built-in samples", "Upload image"],
            default="Built-in samples",
            required=True,
            key="image_source_mode",
        )

        chosen_pil: Image.Image | None = None
        if image_source == "Built-in samples":
            sample_label = st.selectbox(
                "Select sample image",
                list(builtin_samples.keys()),
                key="builtin_sample_select",
            )
            chosen_pil = Image.open(builtin_samples[sample_label]).convert("RGB")
        else:
            uploaded = st.file_uploader(
                "Upload RGB image (JPG, PNG, WEBP)",
                type=["jpg", "jpeg", "png", "webp"],
                key="uploaded_image_file",
            )
            if uploaded is not None:
                chosen_pil = Image.open(uploaded).convert("RGB")

        attack_name = st.segmented_control(
            "Adversarial attack",
            list(ATTACK_REGISTRY.keys()),
            default="FGSM",
            required=True,
            key="single_attack_select",
        )
        eps = st.slider(
            "Perturbation budget (L_inf epsilon)",
            min_value=0.005,
            max_value=0.150,
            value=0.030,
            step=0.005,
            format="%.3f",
            key="single_eps_slider",
        )
        steps = st.slider(
            "Iterative attack steps (BIM / PGD)",
            min_value=1,
            max_value=20,
            value=10,
            step=1,
            key="single_steps_slider",
        )
        selected_defences = st.pills(
            "Defences to compare",
            ALL_DEFENCES,
            selection_mode="multi",
            default=[
                "JPEG Compression (Q=75)",
                "Bit-Depth Reduction (4-bit)",
                "Median Filter (3x3)",
                "Randomized Smoothing",
            ],
            key="single_defences_pills",
        )
        smoothing_samples = st.slider(
            "Randomized smoothing Monte Carlo samples",
            min_value=4,
            max_value=24,
            value=10,
            step=2,
            key="smoothing_samples_slider",
        )
        run_eval_clicked = st.button(
            "Run attack & defence evaluation",
            type="primary",
            icon=":material/play_arrow:",
            width="stretch",
            key="run_single_eval_btn",
        )

    if chosen_pil is None:
        st.info(
            "Upload a JPG, PNG, or WEBP image from the sidebar, or switch to Built-in samples.",
            title="Waiting for input image",
            icon=":material/image:",
        )
    else:
        if run_eval_clicked:
            try:
                with st.spinner("Loading classifier and evaluating adversarial robustness on CPU..."):
                    bundle = get_cached_classifier(selected_model_key)
                    tensor_img = pil_to_model_tensor(
                        chosen_pil,
                        input_size=bundle.input_size,
                        device=torch.device("cpu"),
                    )
                    report = evaluate_single_image(
                        model=bundle.model,
                        image=tensor_img,
                        class_names=bundle.class_names,
                        attack_name=attack_name,
                        eps=eps,
                        steps=steps,
                        defences=selected_defences or ["None (Undefended)"],
                        smoothing_samples=smoothing_samples,
                    )
                    st.session_state.single_report = report
                    st.session_state.single_input_pil = tensor_to_pil_display(tensor_img)
                    st.session_state.single_model_name = bundle.model_name
            except Exception as exc:
                st.error(
                    f"Could not complete evaluation: {exc}. If loading pretrained ImageNet weights "
                    "for the first time, ensure internet access is available or select TinyResNet-CIFAR10.",
                    title="Evaluation failed",
                    icon=":material/error:",
                )

        report: SingleImageReport | None = st.session_state.single_report
        input_pil: Image.Image | None = st.session_state.single_input_pil

        if report is None or input_pil is None:
            with st.card("Selected input preview", icon=":material/image:"):
                st.image(
                    chosen_pil,
                    caption="Ready for evaluation — click 'Run attack & defence evaluation' in the sidebar.",
                    alt="Selected clean input image preview prior to evaluation",
                    width=320,
                )
        else:
            clean_top = report.clean_top_k[0]
            adv_top = report.adv_top_k[0]
            outcome_text = "Misled" if report.attack_succeeded else "Robust"
            delta_str = f"{-report.confidence_drop * 100:+.1f}% orig conf ({outcome_text})"

            with st.container(horizontal=True):
                st.metric(
                    "Clean prediction",
                    f"{clean_top.label}",
                    f"{clean_top.confidence * 100:.1f}% confidence",
                    border=True,
                )
                st.metric(
                    f"Under {report.attack_result.attack_name} (eps={report.attack_result.epsilon:.3f})",
                    f"{adv_top.label}",
                    delta_str,
                    delta_color="inverse" if report.attack_succeeded else "normal",
                    border=True,
                )
                st.metric(
                    "Perturbation budget",
                    f"L_inf {report.attack_result.linf_norm:.4f}",
                    f"PSNR {report.psnr_db:.1f} dB",
                    border=True,
                )
                st.metric(
                    "CPU latency",
                    f"{report.clean_latency_ms:.1f} ms",
                    f"Attack {report.attack_result.latency_ms:.1f} ms",
                    border=True,
                )

            col1, col2, col3 = st.columns(3)
            with col1.card("Clean input", icon=":material/check_circle:"):
                st.image(
                    input_pil,
                    alt="Original clean image input to the classifier",
                    width="stretch",
                )
                clean_df = pd.DataFrame(
                    [
                        {"Class": p.label, "Confidence (%)": round(p.confidence * 100, 2)}
                        for p in report.clean_top_k
                    ]
                )
                st.dataframe(
                    clean_df,
                    hide_index=True,
                    alt="Top-3 clean image class probabilities",
                )

            with col2.card("Perturbation (12x amplified)", icon=":material/blur_on:"):
                heatmap_pil = amplify_perturbation_heatmap(report.attack_result.perturbation, gain=12.0)
                st.image(
                    heatmap_pil,
                    alt="Amplified pixel perturbation map showing subtle adversarial noise",
                    width="stretch",
                )
                st.caption(
                    f"Mean L_inf: {report.attack_result.linf_norm:.5f} | "
                    f"L_2: {report.attack_result.l2_norm:.3f} | "
                    f"PSNR: {report.psnr_db:.2f} dB"
                )

            with col3.card("Adversarial image", icon=":material/warning:"):
                adv_pil = tensor_to_pil_display(report.attack_result.adv_images)
                st.image(
                    adv_pil,
                    alt="Adversarially perturbed image that remains visually similar to the original",
                    width="stretch",
                )
                adv_df = pd.DataFrame(
                    [
                        {"Class": p.label, "Confidence (%)": round(p.confidence * 100, 2)}
                        for p in report.adv_top_k
                    ]
                )
                st.dataframe(
                    adv_df,
                    hide_index=True,
                    alt="Top-3 adversarial image class probabilities",
                )

            with st.card("Defence recovery comparison", icon=":material/security:"):
                def_rows = [
                    {
                        "Defence": row.defence_name,
                        "Predicted Class": row.predicted_label,
                        "Confidence (%)": round(row.confidence * 100.0, 2),
                        "Status": "Recovered" if row.recovered_clean_pred else "Still Misled",
                        "CPU Latency (ms)": round(row.latency_ms, 2),
                    }
                    for row in report.defence_rows
                ]
                def_df = pd.DataFrame(def_rows)

                st.echarts_chart(
                    {
                        "tooltip": {"trigger": "axis"},
                        "dataset": {"source": def_df},
                        "xAxis": {"type": "category", "axisLabel": {"rotate": 12}},
                        "yAxis": {"type": "value", "name": "Confidence (%)", "max": 100},
                        "series": [
                            {
                                "type": "bar",
                                "name": "Confidence (%)",
                                "encode": {"x": "Defence", "y": "Confidence (%)"},
                            }
                        ],
                    },
                    height=300,
                    alt="Post-defence prediction confidence across evaluated adversarial defences",
                )

                st.dataframe(
                    def_df,
                    hide_index=True,
                    alt="Comparison table of defended predictions, recovery outcomes, and CPU latency",
                )

                prep_rows = [r for r in report.defence_rows if "Randomized Smoothing" not in r.defence_name]
                if prep_rows:
                    st.caption("Sanitized image outputs from preprocessing defences:")
                    san_imgs = [tensor_to_pil_display(r.sanitized_image) for r in prep_rows]
                    san_caps = [f"{r.defence_name}: {r.predicted_label}" for r in prep_rows]
                    san_alts = [
                        f"Image sanitized with {r.defence_name}, predicted as {r.predicted_label}"
                        for r in prep_rows
                    ]
                    st.image(san_imgs, caption=san_caps, alt=san_alts, width=150)

# ---------------------------------------------------------------------------
# MODE 2: CIFAR-10 Benchmark & Adversarial Training
# ---------------------------------------------------------------------------
elif mode == "CIFAR-10 benchmark & training":
    std_ckpt = CHECKPOINTS_DIR / "cifar_standard.pt"
    adv_ckpt = CHECKPOINTS_DIR / "cifar_adversarial.pt"

    col_train, col_bench = st.columns([1, 1.4])

    with col_train.card("CPU Adversarial Training (TinyResNetCIFAR)", icon=":material/model_training:"):
        st.caption(
            f"Checkpoint status — Standard: {'Ready' if std_ckpt.exists() else 'Not trained'} | "
            f"Adv-Trained: {'Ready' if adv_ckpt.exists() else 'Not trained'}"
        )
        with st.form("cifar_train_form"):
            train_mode = st.segmented_control(
                "Training regime",
                ["standard", "adversarial"],
                default="adversarial",
                required=True,
                key="train_mode_ctrl",
            )
            epochs = st.slider("Epochs", 1, 8, 3, key="train_epochs")
            train_subset = st.slider(
                "Training subset size (HP 15s CPU-friendly)",
                500,
                10000,
                2000,
                step=500,
                key="train_subset_slider",
            )
            train_eps = st.slider(
                "Training PGD epsilon",
                0.01,
                0.08,
                0.03,
                step=0.01,
                key="train_eps_slider",
            )
            start_train = st.form_submit_button(
                "Train model on CPU",
                type="primary",
                icon=":material/play_circle:",
                width="stretch",
            )

        if start_train:
            try:
                device = torch.device("cpu")
                train_loader, test_loader = get_cifar10_loaders(
                    data_dir=DATA_DIR,
                    train_subset=train_subset,
                    test_subset=400,
                    batch_size=hw_profile.recommended_batch_size,
                    download=True,
                )
                bundle = create_cifar_classifier(device=device, label=f"TinyResNet-{train_mode}")
                model = bundle.model
                optimizer = torch.optim.Adam(model.parameters(), lr=1.5e-3)
                progress = st.progress(0, text="Starting training...")
                log_rows = []

                for ep in range(1, epochs + 1):
                    loss_sum = 0.0
                    batches = 0
                    for bx, by in train_loader:
                        bx, by = bx.to(device), by.to(device)
                        if train_mode == "adversarial":
                            loss_val = adversarial_train_step(
                                model=model,
                                optimizer=optimizer,
                                images=bx,
                                labels=by,
                                eps=train_eps,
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
                        loss_sum += loss_val
                        batches += 1

                    model.eval()
                    correct = 0
                    total = 0
                    with torch.inference_mode():
                        for bx, by in test_loader:
                            preds = model(bx.to(device)).argmax(dim=1)
                            correct += int((preds == by.to(device)).sum().item())
                            total += by.size(0)
                    acc = 100.0 * correct / max(1, total)
                    log_rows.append(
                        {"Epoch": ep, "Loss": round(loss_sum / max(1, batches), 4), "Clean Acc (%)": round(acc, 2)}
                    )
                    progress.progress(ep / epochs, text=f"Epoch {ep}/{epochs} — Clean Acc: {acc:.1f}%")

                CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
                out_ckpt = CHECKPOINTS_DIR / f"cifar_{train_mode}.pt"
                torch.save(model.state_dict(), out_ckpt)
                get_cached_classifier.clear()
                st.success(
                    f"Saved {train_mode} checkpoint to {out_ckpt.name}.",
                    title="Training complete",
                    icon=":material/check:",
                )
                st.dataframe(
                    pd.DataFrame(log_rows),
                    hide_index=True,
                    alt="Epoch training loss and clean validation accuracy",
                )
            except Exception as exc:
                st.error(
                    f"Training failed: {exc}",
                    title="CIFAR-10 training error",
                    icon=":material/error:",
                )

    with col_bench.card("Multi-epsilon robustness benchmark", icon=":material/analytics:"):
        with st.form("cifar_bench_form"):
            bench_attack = st.segmented_control(
                "Benchmark attack",
                ["FGSM", "BIM", "PGD"],
                default="PGD",
                required=True,
                key="bench_attack_ctrl",
            )
            bench_samples = st.slider(
                "Evaluation test samples",
                32,
                256,
                96,
                step=32,
                key="bench_samples_slider",
            )
            bench_defences = st.pills(
                "Defences to benchmark",
                ["None (Undefended)"] + ALL_DEFENCES,
                selection_mode="multi",
                default=["None (Undefended)", "JPEG Compression (Q=75)", "Bit-Depth Reduction (4-bit)"],
                key="bench_defences_pills",
            )
            run_bench = st.form_submit_button(
                "Run robustness benchmark",
                type="primary",
                icon=":material/speed:",
                width="stretch",
            )

        if run_bench:
            try:
                device = torch.device("cpu")
                _, test_loader = get_cifar10_loaders(
                    data_dir=DATA_DIR,
                    train_subset=100,
                    test_subset=bench_samples,
                    batch_size=hw_profile.recommended_batch_size,
                    download=True,
                )
                targets: list[tuple[str, Path | None]] = []
                if std_ckpt.exists():
                    targets.append(("Standard", std_ckpt))
                if adv_ckpt.exists():
                    targets.append(("Adv-Trained", adv_ckpt))
                if not targets:
                    targets.append(("Untrained Baseline", None))

                all_rows = []
                with st.spinner("Running multi-epsilon CIFAR-10 robustness evaluation..."):
                    for lbl, ckpt in targets:
                        bundle = create_cifar_classifier(checkpoint_path=ckpt, device=device, label=lbl)
                        rows = run_robustness_benchmark(
                            model=bundle.model,
                            model_name=lbl,
                            loader=test_loader,
                            device=device,
                            attack_name=bench_attack,
                            epsilons=[0.0, 0.01, 0.03, 0.05],
                            defences=bench_defences or ["None (Undefended)"],
                            steps=7,
                            max_samples=bench_samples,
                            smoothing_samples=6,
                        )
                        all_rows.extend(rows)

                json_path, _ = save_benchmark_artifacts(all_rows, REPORTS_DIR)
                df_rows = pd.DataFrame(
                    [
                        {
                            "Series": f"{r.model_name} | {r.defence_name}",
                            "Model": r.model_name,
                            "Defence": r.defence_name,
                            "Epsilon": str(r.epsilon),
                            "Accuracy (%)": round(r.accuracy * 100.0, 2),
                            "ASR (%)": round(r.attack_success_rate * 100.0, 2),
                            "Latency (ms/img)": r.avg_latency_ms,
                        }
                        for r in all_rows
                    ]
                )
                st.session_state.benchmark_df = df_rows
                st.session_state.benchmark_json = json_path.read_text(encoding="utf-8")
            except Exception as exc:
                st.error(
                    f"Benchmark failed: {exc}",
                    title="Benchmark error",
                    icon=":material/error:",
                )

        if st.session_state.benchmark_df is not None:
            bdf: pd.DataFrame = st.session_state.benchmark_df
            wide = bdf.pivot(index="Epsilon", columns="Series", values="Accuracy (%)").reset_index()
            st.echarts_chart(
                {
                    "legend": {"type": "scroll", "bottom": 0},
                    "tooltip": {"trigger": "axis"},
                    "dataset": {"source": wide},
                    "xAxis": {"type": "category", "name": "Epsilon"},
                    "yAxis": {"type": "value", "name": "Accuracy (%)", "min": 0, "max": 100},
                    "series": [
                        {"type": "line", "name": col_name, "encode": {"x": "Epsilon", "y": col_name}}
                        for col_name in wide.columns[1:]
                    ],
                },
                height=340,
                alt="Classification accuracy across epsilon values showing degradation and defence recovery",
            )
            st.dataframe(
                bdf[["Model", "Defence", "Epsilon", "Accuracy (%)", "ASR (%)", "Latency (ms/img)"]],
                hide_index=True,
                alt="Detailed multi-epsilon robustness benchmark metrics",
            )
            if st.session_state.benchmark_json:
                st.download_button(
                    "Download JSON benchmark report",
                    data=st.session_state.benchmark_json,
                    file_name="benchmark_report.json",
                    mime="application/json",
                    icon=":material/download:",
                )
        else:
            st.info(
                "Train a Standard or Adversarially Trained TinyResNet on the left (optional) and click "
                "'Run robustness benchmark' to generate robustness-accuracy curves.",
                title="Benchmark ready",
                icon=":material/info:",
            )

# ---------------------------------------------------------------------------
# MODE 3: Hardware & Architecture Profile
# ---------------------------------------------------------------------------
else:
    with st.container(horizontal=True):
        st.metric("Operating system", hw_profile.os_name, hw_profile.architecture, border=True)
        st.metric(
            "CPU & threads",
            f"{hw_profile.logical_cores} logical cores",
            f"PyTorch capped at {hw_profile.recommended_threads} threads",
            border=True,
        )
        st.metric(
            "System memory",
            f"{hw_profile.total_ram_gb or 'Unknown'} GB RAM",
            f"Batch size {hw_profile.recommended_batch_size}",
            border=True,
        )
        st.metric(
            "Execution target",
            hw_profile.device.upper(),
            "HP 15s CPU-first compatible",
            border=True,
        )

    with st.card("HP 15s compatibility & engineering choices", icon=":material/laptop_windows:"):
        st.markdown(
            "- **CPU-only PyTorch wheel**: Avoids multi-gigabyte CUDA binaries and works on Intel UHD/Iris Xe "
            "or AMD Radeon integrated graphics.\n"
            "- **Thermal & UI responsiveness guardrails**: Caps `torch.set_num_threads` to at most 4 threads "
            "and uses `num_workers=0` in DataLoaders to prevent Windows memory duplication on 8 GB RAM laptops.\n"
            "- **Lightweight models**: `MobileNetV2` (~3.5M params), `ShuffleNetV2` (~2.3M params), and "
            "`TinyResNetCIFAR` (~275K params) run inference and attacks in milliseconds on CPU."
        )

    with st.card("Evaluation & defence pipeline architecture", icon=":material/account_tree:"):
        st.mermaid_chart(
            """
            flowchart LR
                A[Clean Image Input] --> B[Normalized Classifier]
                A --> C[Adversarial Attack Engine: FGSM / BIM / PGD]
                C --> D[Adversarial Example x_adv]
                D --> E[Undefended Evaluation]
                D --> F[Input Defences: JPEG / Bit-Depth / Median / Gaussian]
                D --> G[Model Defences: Randomized Smoothing / PGD Adv-Training]
                E --> H[Robustness Metrics & Latency Report]
                F --> H
                G --> H
            """,
            alt="Flowchart of clean image input through adversarial attacks and defences to robustness metrics",
        )
