from pathlib import Path
import csv
import statistics
import time

import torch
import torch.nn.functional as F

from source.config import MODEL_CFG
from source.experiment1.vit import ViT


DEVICE = torch.device("cuda")
BATCH_SIZES = [1, 4, 16, 64]
WARMUP_STEPS = 10
MEASURED_STEPS = 30
REPEATS = 3
LEARNING_RATE = 3e-4
SEED = 17

OUTPUT_DIR = Path("runs/experiment5")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def training_step(model, optimizer, images, labels):
    optimizer.zero_grad(set_to_none=True)
    loss = F.cross_entropy(model(images), labels)
    loss.backward()
    optimizer.step()


def run_repeat(batch_size, repeat, initial_state):
    # Every repeat starts from exactly the same model weights.
    model = ViT(**MODEL_CFG).to(DEVICE)
    model.load_state_dict(initial_state)
    model.train()

    # Fresh optimizer: AdamW state is independent for every repeat.
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)

    # Fixed synthetic batch, created before timing and kept on the GPU.
    generator = torch.Generator(device=DEVICE)
    generator.manual_seed(SEED + batch_size)

    images = torch.randn(
        batch_size, 3, MODEL_CFG["img_size"], MODEL_CFG["img_size"],
        device=DEVICE, dtype=torch.float32, generator=generator
    )
    labels = torch.randint(
        0, 365, (batch_size,), device=DEVICE, generator=generator
    )

    # Warm up kernels and initialize AdamW's internal state.
    for _ in range(WARMUP_STEPS):
        training_step(model, optimizer, images, labels)

    torch.cuda.synchronize(DEVICE)
    optimizer.zero_grad(set_to_none=True)
    torch.cuda.synchronize(DEVICE)

    # Measure steady-state peak memory, excluding warm-up peaks.
    torch.cuda.reset_peak_memory_stats(DEVICE)

    # Synchronize only at the measurement-window boundaries.
    torch.cuda.synchronize(DEVICE)
    start = time.perf_counter()

    for _ in range(MEASURED_STEPS):
        training_step(model, optimizer, images, labels)

    torch.cuda.synchronize(DEVICE)
    elapsed = time.perf_counter() - start

    step_time_ms = elapsed * 1000 / MEASURED_STEPS
    throughput = batch_size * MEASURED_STEPS / elapsed
    peak_allocated_mib = torch.cuda.max_memory_allocated(DEVICE) / (1024 ** 2)
    peak_reserved_mib = torch.cuda.max_memory_reserved(DEVICE) / (1024 ** 2)

    result = {
        "batch_size": batch_size,
        "repeat": repeat,
        "status": "success",
        "steps": MEASURED_STEPS,
        "images": batch_size * MEASURED_STEPS,
        "elapsed_seconds": elapsed,
        "step_time_ms": step_time_ms,
        "throughput_images_per_second": throughput,
        "peak_allocated_mib": peak_allocated_mib,
        "peak_reserved_mib": peak_reserved_mib,
    }

    del model, optimizer, images, labels
    torch.cuda.empty_cache()
    return result


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def summarize(results):
    summaries = []

    for batch_size in BATCH_SIZES:
        successful = [
            r for r in results
            if r["batch_size"] == batch_size and r["status"] == "success"
        ]

        if not successful:
            summaries.append({
                "batch_size": batch_size,
                "successful_repeats": 0,
                "status": "no successful measurements",
            })
            continue

        times = [r["step_time_ms"] for r in successful]
        throughputs = [r["throughput_images_per_second"] for r in successful]
        allocated = [r["peak_allocated_mib"] for r in successful]
        reserved = [r["peak_reserved_mib"] for r in successful]

        summaries.append({
            "batch_size": batch_size,
            "successful_repeats": len(successful),
            "status": "success",
            "steps_per_repeat": MEASURED_STEPS,
            "images_per_repeat": batch_size * MEASURED_STEPS,
            "mean_step_time_ms": statistics.mean(times),
            "std_step_time_ms": statistics.stdev(times) if len(times) > 1 else 0,
            "mean_throughput_images_per_second": statistics.mean(throughputs),
            "std_throughput_images_per_second": (
                statistics.stdev(throughputs) if len(throughputs) > 1 else 0
            ),
            "peak_allocated_mib": max(allocated),
            "peak_reserved_mib": max(reserved),
        })

    return summaries


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available.")

    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.set_float32_matmul_precision("highest")

    print("Experiment 5: batch-size sweep")
    print("Device:", torch.cuda.get_device_name(DEVICE))
    print("Model config:", MODEL_CFG)
    print("Parameters:", sum(p.numel() for p in ViT(**MODEL_CFG).parameters()))
    print(f"Warm-up: {WARMUP_STEPS}, measured: {MEASURED_STEPS}, repeats: {REPEATS}")

    # Save one common starting point for every batch size and repeat.
    reference_model = ViT(**MODEL_CFG)
    initial_state = {
        key: value.detach().cpu().clone()
        for key, value in reference_model.state_dict().items()
    }
    del reference_model

    results = []

    for batch_size in BATCH_SIZES:
        print(f"\n--- Batch size {batch_size} ---")

        for repeat in range(1, REPEATS + 1):
            print(f"Repeat {repeat}/{REPEATS}...", flush=True)

            try:
                result = run_repeat(batch_size, repeat, initial_state)
                results.append(result)
                print(
                    f"  {result['step_time_ms']:.3f} ms/step | "
                    f"{result['throughput_images_per_second']:.1f} images/s | "
                    f"{result['peak_allocated_mib']:.1f} MiB allocated",
                    flush=True,
                )

            except torch.cuda.OutOfMemoryError:
                print(f"  OOM at batch size {batch_size}.", flush=True)
                results.append({
                    "batch_size": batch_size,
                    "repeat": repeat,
                    "status": "OOM",
                })
                torch.cuda.empty_cache()
                break

    write_csv(OUTPUT_DIR / "benchmark_repeats.csv", results)
    summaries = summarize(results)
    write_csv(OUTPUT_DIR / "benchmark_summary.csv", summaries)

    print("\nSummary:")
    for row in summaries:
        print(row)

    print("\nResults saved in", OUTPUT_DIR)


if __name__ == "__main__":
    main()