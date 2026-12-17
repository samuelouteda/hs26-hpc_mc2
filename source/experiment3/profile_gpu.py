
import csv
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.profiler import ProfilerActivity, profile

from source.config import MODEL_CFG
from source.experiment1.vit import ViT


# Experiment configuration
BATCH_SIZES = [2, 16]
REPEATS = 3
WARMUP_STEPS = 5
MEASURED_STEPS = 20
PROFILE_STEPS = 5
NUM_CLASSES = 365
SEED = 17

DEVICE = torch.device("cuda")

OUTPUT_DIR = Path("runs/experiment3")


def configure_gpu():
    """Configure reproducible GPU execution settings."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available.")

    torch.manual_seed(SEED)
    torch.set_float32_matmul_precision("highest")


def create_training_components(batch_size):
    """Create model, optimizer, loss function, and GPU-resident data."""
    model = ViT(**MODEL_CFG).to(DEVICE)
    model.train()

    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    criterion = nn.CrossEntropyLoss()

    # Generate data on CPU, then move it to the GPU.
    x = torch.randn(
        batch_size,
        3,
        MODEL_CFG["img_size"],
        MODEL_CFG["img_size"],
    ).to(DEVICE)

    targets = torch.randint(0, NUM_CLASSES, (batch_size,)).to(DEVICE)

    return model, optimizer, criterion, x, targets


def training_step(model, optimizer, criterion, x, targets):
    """Execute one complete training step."""
    optimizer.zero_grad(set_to_none=True)

    outputs = model(x)
    loss = criterion(outputs, targets)

    loss.backward()
    optimizer.step()

    return loss


def benchmark_batch_size(batch_size):
    """Benchmark GPU training steps with data already on the device."""
    results = []

    for repeat in range(1, REPEATS + 1):
        model, optimizer, criterion, x, targets = (
            create_training_components(batch_size)
        )

        # Warm up before measuring.
        for _ in range(WARMUP_STEPS):
            training_step(model, optimizer, criterion, x, targets)

        # Ensure warm-up GPU work has finished.
        torch.cuda.synchronize()

        start = time.perf_counter()

        for _ in range(MEASURED_STEPS):
            training_step(model, optimizer, criterion, x, targets)

        # Wait for all measured GPU work to finish.
        torch.cuda.synchronize()

        elapsed = time.perf_counter() - start

        step_time_ms = (elapsed / MEASURED_STEPS) * 1000
        throughput = (batch_size * MEASURED_STEPS) / elapsed

        result = {
            "batch_size": batch_size,
            "repeat": repeat,
            "device": torch.cuda.get_device_name(DEVICE),
            "steps": MEASURED_STEPS,
            "elapsed_seconds": elapsed,
            "step_time_ms": step_time_ms,
            "throughput_images_per_second": throughput,
        }

        results.append(result)

        print(
            f"Batch size {batch_size}, repeat {repeat}: "
            f"{step_time_ms:.2f} ms/step, "
            f"{throughput:.2f} images/s"
        )

        del model, optimizer, criterion, x, targets

    return results


def profile_training_step(batch_size):
    """Capture CPU/CUDA operator statistics and a Chrome trace."""
    model, optimizer, criterion, x, targets = (
        create_training_components(batch_size)
    )

    # Warm up outside the profiler.
    for _ in range(WARMUP_STEPS):
        training_step(model, optimizer, criterion, x, targets)

    torch.cuda.synchronize()

    with profile(
        activities=[
            ProfilerActivity.CPU,
            ProfilerActivity.CUDA,
        ],
        record_shapes=True,
        profile_memory=True,
    ) as prof:
        for _ in range(PROFILE_STEPS):
            training_step(model, optimizer, criterion, x, targets)
            prof.step()

    torch.cuda.synchronize()

    trace_path = OUTPUT_DIR / f"profiler_trace_bs{batch_size}.json"
    prof.export_chrome_trace(str(trace_path))

    # Preserve shape-specific operator statistics.
    events = prof.key_averages(group_by_input_shape=True)

    summary_path = OUTPUT_DIR / f"operator_summary_bs{batch_size}.csv"

    with summary_path.open("w", newline="") as file:
        writer = csv.writer(file)

        writer.writerow([
            "operator",
            "calls",
            "self_cpu_time_us",
            "total_cpu_time_us",
            "self_device_time_us",
            "total_device_time_us",
            "self_cpu_memory_bytes",
            "total_cpu_memory_bytes",
            "input_shapes",
        ])

        for event in events:
            self_device_time = getattr(
                event,
                "self_device_time_total",
                getattr(event, "self_cuda_time_total", 0),
            )

            total_device_time = getattr(
                event,
                "device_time_total",
                getattr(event, "cuda_time_total", 0),
            )

            writer.writerow([
                event.key,
                event.count,
                event.self_cpu_time_total,
                event.cpu_time_total,
                self_device_time,
                total_device_time,
                event.self_cpu_memory_usage,
                event.cpu_memory_usage,
                str(event.input_shapes),
            ])

    print(f"\nProfiler trace saved to: {trace_path}")
    print(f"Operator summary saved to: {summary_path}")

    del model, optimizer, criterion, x, targets


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    configure_gpu()

    print("Experiment 3: GPU performance")
    print(f"GPU: {torch.cuda.get_device_name(DEVICE)}")
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA version: {torch.version.cuda}")
    print(f"Float32 matmul precision: {torch.get_float32_matmul_precision()}")
    print(
        f"Model parameters: "
        f"{sum(p.numel() for p in ViT(**MODEL_CFG).parameters()):,}"
    )

    all_results = []

    for batch_size in BATCH_SIZES:
        print(f"\nBenchmarking batch size {batch_size}...")
        all_results.extend(benchmark_batch_size(batch_size))

    metrics_path = OUTPUT_DIR / "metrics.csv"

    with metrics_path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=all_results[0].keys())
        writer.writeheader()
        writer.writerows(all_results)

    print(f"\nBenchmark measurements saved to: {metrics_path}")

    for batch_size in BATCH_SIZES:
        print(f"\nProfiling batch size {batch_size}...")
        profile_training_step(batch_size)

    print("\nExperiment 3 GPU profiling completed.")


if __name__ == "__main__":
    main()
