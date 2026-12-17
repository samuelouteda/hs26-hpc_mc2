
import csv
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.profiler import ProfilerActivity, profile

from source.config import MODEL_CFG
from source.experiment1.vit import ViT


# Experiment configuration
CPU_THREADS = 4
BATCH_SIZES = [2, 16]
REPEATS = 3
WARMUP_STEPS = 5
MEASURED_STEPS = 20
PROFILE_BATCH_SIZE = 16
PROFILE_STEPS = 5
NUM_CLASSES = 365
SEED = 17

OUTPUT_DIR = Path("runs/experiment2")


def configure_cpu():
    """Configure deterministic CPU execution settings."""
    torch.manual_seed(SEED)
    torch.set_num_threads(CPU_THREADS)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")


def create_training_components(batch_size):
    """Create a model, optimizer, loss function, and synthetic batch."""
    model = ViT(**MODEL_CFG)
    model.train()

    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    criterion = nn.CrossEntropyLoss()

    # Synthetic data: suitable for performance profiling, not accuracy claims.
    x = torch.randn(batch_size, 3, MODEL_CFG["img_size"], MODEL_CFG["img_size"])
    targets = torch.randint(0, NUM_CLASSES, (batch_size,))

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
    """Benchmark complete training steps over multiple repetitions."""
    results = []

    for repeat in range(1, REPEATS + 1):
        model, optimizer, criterion, x, targets = (
            create_training_components(batch_size)
        )

        # Warm up before measuring.
        for _ in range(WARMUP_STEPS):
            training_step(model, optimizer, criterion, x, targets)

        # Measure only the training steps.
        start = time.perf_counter()

        for _ in range(MEASURED_STEPS):
            training_step(model, optimizer, criterion, x, targets)

        elapsed = time.perf_counter() - start

        step_time_ms = (elapsed / MEASURED_STEPS) * 1000
        throughput = (batch_size * MEASURED_STEPS) / elapsed

        result = {
            "batch_size": batch_size,
            "repeat": repeat,
            "cpu_threads": CPU_THREADS,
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


def profile_training_step(profile_batch_size):
    """Capture CPU operator statistics and a Chrome trace."""
    model, optimizer, criterion, x, targets = (
        create_training_components(profile_batch_size)
    )

    # Warm up outside the profiler.
    for _ in range(WARMUP_STEPS):
        training_step(model, optimizer, criterion, x, targets)

    with profile(
        activities=[ProfilerActivity.CPU],
        record_shapes=True,
        profile_memory=True,
    ) as prof:
        for _ in range(PROFILE_STEPS):
            training_step(model, optimizer, criterion, x, targets)
            prof.step()

    # Save a trace that can be opened in Perfetto or Chrome tracing tools.
    trace_path = OUTPUT_DIR / f"profiler_trace_bs{profile_batch_size}.json"
    prof.export_chrome_trace(str(trace_path))

    # Keep shape-specific statistics for the CSV.
    events = prof.key_averages(group_by_input_shape=True)

    # Aggregate operators across input shapes for the top-three ranking.
    aggregated_events = sorted(
        prof.key_averages(),
        key=lambda event: event.self_cpu_time_total,
        reverse=True,
    )

    summary_path = OUTPUT_DIR / f"operator_summary_bs{profile_batch_size}.csv"

    with summary_path.open("w", newline="") as file:
        writer = csv.writer(file)

        writer.writerow([
            "operator",
            "calls",
            "self_cpu_time_us",
            "total_cpu_time_us",
            "self_cpu_memory_bytes",
            "total_cpu_memory_bytes",
            "input_shapes",
        ])

        for event in events:
            writer.writerow([
                event.key,
                event.count,
                event.self_cpu_time_total,
                event.cpu_time_total,
                event.self_cpu_memory_usage,
                event.cpu_memory_usage,
                str(event.input_shapes),
            ])

    print("\nTop 3 distinct operators by CPU self time:")

    for event in aggregated_events[:3]:
        print(
            f"{event.key}: "
            f"{event.self_cpu_time_total / 1000:.2f} ms self CPU time, "
            f"{event.count} calls"
        )

    print(f"\nProfiler trace saved to: {trace_path}")
    print(f"Operator summary saved to: {summary_path}")

    del model, optimizer, criterion, x, targets


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    configure_cpu()

    print("Experiment 2: CPU profiling")
    print(f"CPU threads: {torch.get_num_threads()}")
    print(f"Float32 matmul precision: {torch.get_float32_matmul_precision()}")
    print(f"Model parameters: {sum(p.numel() for p in ViT(**MODEL_CFG).parameters()):,}")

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

    print("\nExperiment 2 CPU profiling completed.")


if __name__ == "__main__":
    main()
