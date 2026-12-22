
from pathlib import Path
import gc
import time

import pandas as pd
import psutil
import torch
import torch.profiler as profiler
import torchlens as tl
from torchlens.options import CaptureOptions

from source.config import MODEL_CFG
from source.experiment1.vit import ViT


# --------------------------------------------------
# Configuration
# --------------------------------------------------

DEVICE = torch.device("cuda")
BATCH_SIZE = 16
WARMUP_STEPS = 5
MEASURED_STEPS = 10
REPEATS = 3
SEED = 42

OUTPUT_DIR = Path("runs/experiment4")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

ACTIVITIES = [
    profiler.ProfilerActivity.CPU,
    profiler.ProfilerActivity.CUDA,
]


def synchronize():
    if DEVICE.type == "cuda":
        torch.cuda.synchronize(DEVICE)


def run_forward(model, x):
    with torch.no_grad():
        return model(x)


def run_torchlens(model, x, capture_options):
    trace = tl.trace(
        model,
        inputs=x,
        capture=capture_options,
        save="all",
    )
    return trace


def warmup(mode, model, x, capture_options):
    for _ in range(WARMUP_STEPS):
        if mode == "torchlens":
            trace = run_torchlens(model, x, capture_options)
            trace.cleanup()
        else:
            run_forward(model, x)

    synchronize()
    gc.collect()


def measure_mode(mode, model, x, repeat, capture_options):
    """
    Measures an equivalent number of forward passes.

    Trace export and CSV generation are deliberately outside
    the timed region.
    """

    process = psutil.Process()
    rss_before = process.memory_info().rss

    synchronize()
    torch.cuda.reset_peak_memory_stats(DEVICE)

    profiler_context = None
    last_trace = None

    if mode == "basic_profiler":
        profiler_context = profiler.profile(
            activities=ACTIVITIES,
        )

    elif mode == "detailed_profiler":
        profiler_context = profiler.profile(
            activities=ACTIVITIES,
            record_shapes=True,
            with_stack=True,
        )

    if profiler_context is not None:
        profiler_context.__enter__()

    synchronize()
    start = time.perf_counter()

    if mode == "torchlens":
        for step in range(MEASURED_STEPS):
            trace = run_torchlens(model, x, capture_options)

            if last_trace is not None:
                last_trace.cleanup()

            last_trace = trace

    else:
        for _ in range(MEASURED_STEPS):
            run_forward(model, x)

    synchronize()
    elapsed = time.perf_counter() - start

    if profiler_context is not None:
        profiler_context.__exit__(None, None, None)

    # Export profiler traces outside the timed region.
    if profiler_context is not None:
        trace_path = OUTPUT_DIR / (
            f"{mode}_repeat{repeat}.json"
        )
        profiler_context.export_chrome_trace(str(trace_path))

    # Export TorchLens operation metadata outside timed region.
    if last_trace is not None:
        operation_path = OUTPUT_DIR / (
            f"torchlens_benchmark_repeat{repeat}.csv"
        )
        last_trace.to_pandas().to_csv(operation_path, index=False)
        last_trace.cleanup()
        del last_trace

    synchronize()

    rss_after = process.memory_info().rss

    peak_allocated = torch.cuda.max_memory_allocated(DEVICE)
    peak_reserved = torch.cuda.max_memory_reserved(DEVICE)

    return {
        "mode": mode,
        "repeat": repeat,
        "steps": MEASURED_STEPS,
        "elapsed_seconds": elapsed,
        "step_time_ms": elapsed * 1000 / MEASURED_STEPS,
        "throughput_images_per_second": (
            BATCH_SIZE * MEASURED_STEPS / elapsed
        ),
        "cuda_peak_allocated_mib": peak_allocated / (1024 ** 2),
        "cuda_peak_reserved_mib": peak_reserved / (1024 ** 2),
        "process_rss_before_mib": rss_before / (1024 ** 2),
        "process_rss_after_mib": rss_after / (1024 ** 2),
        "process_rss_delta_mib": (
            rss_after - rss_before
        ) / (1024 ** 2),
    }


def main():
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.set_float32_matmul_precision("highest")

    model = ViT(**MODEL_CFG).to(DEVICE)
    model.eval()

    x = torch.randn(
        BATCH_SIZE,
        3,
        MODEL_CFG["img_size"],
        MODEL_CFG["img_size"],
        device=DEVICE,
        dtype=torch.float32,
    )

    capture_options = CaptureOptions(
        inference_only=True,
        detach_saved_activations=True,
        output_device="cpu",
        unwrap_when_done=True,
    )

    modes = [
        "baseline",
        "basic_profiler",
        "detailed_profiler",
        "torchlens",
    ]

    print("=== Experiment 4: Instrumentation overhead ===")
    print("GPU:", torch.cuda.get_device_name(0))
    print("PyTorch:", torch.__version__)
    print("TorchLens:", __import__("importlib.metadata").metadata.version("torchlens"))
    print("Model configuration:", MODEL_CFG)
    print("Parameters:", sum(p.numel() for p in model.parameters()))
    print("Batch size:", BATCH_SIZE)
    print("Warmup steps:", WARMUP_STEPS)
    print("Measured steps:", MEASURED_STEPS)
    print("Repeats:", REPEATS)
    print("Precision: FP32")

    results = []

    for mode in modes:
        print(f"\n=== Preparing {mode} ===")
        warmup(mode, model, x, capture_options)

    for repeat in range(1, REPEATS + 1):
        print(f"\n=== Repeat {repeat}/{REPEATS} ===")

        for mode in modes:
            print(f"Measuring {mode}...")

            warmup(mode, model, x, capture_options)

            result = measure_mode(
                mode,
                model,
                x,
                repeat,
                capture_options,
            )

            results.append(result)

            print(
                f"  {result['step_time_ms']:.3f} ms/forward, "
                f"{result['throughput_images_per_second']:.1f} images/s"
            )

            gc.collect()
            synchronize()

    metrics = pd.DataFrame(results)

    baseline_mean = metrics.loc[
        metrics["mode"] == "baseline", "step_time_ms"
    ].mean()

    metrics["overhead_percent"] = (
        metrics["step_time_ms"] / baseline_mean - 1
    ) * 100

    metrics.to_csv(
        OUTPUT_DIR / "overhead_metrics.csv",
        index=False,
    )

    summary = (
        metrics.groupby("mode")
        .agg(
            mean_step_time_ms=("step_time_ms", "mean"),
            std_step_time_ms=("step_time_ms", "std"),
            mean_overhead_percent=("overhead_percent", "mean"),
            mean_cuda_peak_allocated_mib=(
                "cuda_peak_allocated_mib", "mean"
            ),
            mean_cuda_peak_reserved_mib=(
                "cuda_peak_reserved_mib", "mean"
            ),
            mean_process_rss_delta_mib=(
                "process_rss_delta_mib", "mean"
            ),
        )
        .reset_index()
    )

    summary.to_csv(
        OUTPUT_DIR / "overhead_summary.csv",
        index=False,
    )

    print("\n=== Experiment 4 summary ===")
    print(summary.round(3).to_string(index=False))

    print("\nResults saved to:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
