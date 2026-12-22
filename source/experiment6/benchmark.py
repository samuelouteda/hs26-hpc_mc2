from pathlib import Path
import csv
import statistics
import time

import torch
import torch.nn.functional as F

from source.config import MODEL_CFG
from source.experiment1.vit import ViT


DEVICE = torch.device("cuda")

BATCH_SIZES = [4, 64]
WARMUP_STEPS = 10
MEASURED_STEPS = 30
REPEATS = 3

LEARNING_RATE = 3e-4
SEED = 17

RTOL = 1e-4
ATOL = 1e-5

OUTPUT_DIR = Path("runs/experiment6")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def training_step(model, optimizer, images, labels):
    optimizer.zero_grad(set_to_none=True)
    loss = F.cross_entropy(model(images), labels)
    loss.backward()
    optimizer.step()


def write_csv(path, rows):
    if not rows:
        return

    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def create_inputs(batch_size):
    generator = torch.Generator(device=DEVICE)
    generator.manual_seed(SEED + batch_size)

    images = torch.randn(
        batch_size,
        3,
        MODEL_CFG["img_size"],
        MODEL_CFG["img_size"],
        device=DEVICE,
        dtype=torch.float32,
        generator=generator,
    )

    labels = torch.randint(
        0,
        365,
        (batch_size,),
        device=DEVICE,
        generator=generator,
    )

    return images, labels


def create_model(initial_state):
    model = ViT(**MODEL_CFG).to(DEVICE)
    model.load_state_dict(initial_state)
    model.train()
    return model


def measure_first_step(model, optimizer, images, labels):
    # Measures the first complete training step.
    # For compiled mode, this includes lazy compilation.
    torch.cuda.synchronize(DEVICE)
    start = time.perf_counter()

    training_step(model, optimizer, images, labels)

    torch.cuda.synchronize(DEVICE)
    elapsed = time.perf_counter() - start

    return elapsed * 1000


def run_mode(batch_size, mode, initial_state):
    print(f"\nBatch size {batch_size} | Mode: {mode}", flush=True)

    model = create_model(initial_state)

    if mode == "compiled":
        execution_model = torch.compile(model)
    else:
        execution_model = model

    images, labels = create_inputs(batch_size)

    # Measure the first complete training step separately.
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
    )

    first_call_ms = measure_first_step(
        execution_model,
        optimizer,
        images,
        labels,
    )

    print(
        f"First training step: {first_call_ms:.3f} ms",
        flush=True,
    )

    del optimizer
    torch.cuda.empty_cache()

    repeat_results = []

    for repeat in range(1, REPEATS + 1):
        print(f"Repeat {repeat}/{REPEATS}", flush=True)

        # Every repeat starts from identical model weights.
        model.load_state_dict(initial_state)

        # A fresh optimizer ensures independent AdamW state.
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=LEARNING_RATE,
        )

        # Warm up the complete training step, including backward.
        for _ in range(WARMUP_STEPS):
            training_step(execution_model, optimizer, images, labels)

        torch.cuda.synchronize(DEVICE)
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize(DEVICE)

        torch.cuda.reset_peak_memory_stats(DEVICE)

        # Synchronize only at measurement boundaries.
        torch.cuda.synchronize(DEVICE)
        start = time.perf_counter()

        for _ in range(MEASURED_STEPS):
            training_step(execution_model, optimizer, images, labels)

        torch.cuda.synchronize(DEVICE)
        elapsed = time.perf_counter() - start

        step_time_ms = elapsed * 1000 / MEASURED_STEPS
        throughput = batch_size * MEASURED_STEPS / elapsed

        peak_allocated = (
            torch.cuda.max_memory_allocated(DEVICE) / (1024 ** 2)
        )
        peak_reserved = (
            torch.cuda.max_memory_reserved(DEVICE) / (1024 ** 2)
        )

        result = {
            "batch_size": batch_size,
            "mode": mode,
            "repeat": repeat,
            "status": "success",
            "steps": MEASURED_STEPS,
            "images": batch_size * MEASURED_STEPS,
            "elapsed_seconds": elapsed,
            "step_time_ms": step_time_ms,
            "throughput_images_per_second": throughput,
            "peak_allocated_mib": peak_allocated,
            "peak_reserved_mib": peak_reserved,
        }

        repeat_results.append(result)

        print(
            f"  {step_time_ms:.3f} ms/step | "
            f"{throughput:.1f} images/s | "
            f"{peak_allocated:.1f} MiB allocated",
            flush=True,
        )

        del optimizer

    del execution_model, model, images, labels
    torch.cuda.empty_cache()

    return first_call_ms, repeat_results


def summarize(results):
    summaries = []

    for batch_size in BATCH_SIZES:
        for mode in ["eager", "compiled"]:
            successful = [
                row for row in results
                if row["batch_size"] == batch_size
                and row["mode"] == mode
                and row["status"] == "success"
            ]

            if not successful:
                continue

            times = [row["step_time_ms"] for row in successful]
            throughputs = [
                row["throughput_images_per_second"]
                for row in successful
            ]

            summaries.append({
                "batch_size": batch_size,
                "mode": mode,
                "successful_repeats": len(successful),
                "steps_per_repeat": MEASURED_STEPS,
                "images_per_repeat": batch_size * MEASURED_STEPS,
                "mean_step_time_ms": statistics.mean(times),
                "std_step_time_ms": (
                    statistics.stdev(times) if len(times) > 1 else 0
                ),
                "mean_throughput_images_per_second": statistics.mean(
                    throughputs
                ),
                "std_throughput_images_per_second": (
                    statistics.stdev(throughputs)
                    if len(throughputs) > 1 else 0
                ),
                "peak_allocated_mib": max(
                    row["peak_allocated_mib"] for row in successful
                ),
                "peak_reserved_mib": max(
                    row["peak_reserved_mib"] for row in successful
                ),
            })

    return summaries


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available.")

    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.set_float32_matmul_precision("highest")

    print("Experiment 6: eager vs compiled training")
    print("GPU:", torch.cuda.get_device_name(DEVICE))
    print("PyTorch:", torch.__version__)
    print("CUDA:", torch.version.cuda)
    print("Model config:", MODEL_CFG)
    print(f"Warm-up: {WARMUP_STEPS}")
    print(f"Measured steps: {MEASURED_STEPS}")
    print(f"Repeats: {REPEATS}")

    # Initialize CUDA before collecting first-call timings.
    torch.cuda.init()
    torch.cuda.synchronize(DEVICE)

    reference_model = ViT(**MODEL_CFG)
    initial_state = {
        key: value.detach().cpu().clone()
        for key, value in reference_model.state_dict().items()
    }
    del reference_model

    all_results = []
    first_call_results = []

    for batch_size in BATCH_SIZES:
        print(f"\n{'=' * 60}")
        print(f"BATCH SIZE {batch_size}")
        print(f"{'=' * 60}")

        eager_first_ms, eager_results = run_mode(
            batch_size, "eager", initial_state
        )

        compiled_first_ms, compiled_results = run_mode(
            batch_size, "compiled", initial_state
        )

        all_results.extend(eager_results)
        all_results.extend(compiled_results)

        # This is an estimate of the additional first-call cost.
        # It includes compilation and any other first-call overhead.
        first_call_results.append({
            "batch_size": batch_size,
            "eager_first_step_ms": eager_first_ms,
            "compiled_first_step_ms": compiled_first_ms,
            "additional_first_call_cost_ms": (
                compiled_first_ms - eager_first_ms
            ),
        })

    write_csv(
        OUTPUT_DIR / "benchmark_repeats.csv",
        all_results,
    )

    summaries = summarize(all_results)

    # Add compiled/eager speedup for each batch size.
    for row in summaries:
        eager = next(
            item for item in summaries
            if item["batch_size"] == row["batch_size"]
            and item["mode"] == "eager"
        )
        compiled = next(
            item for item in summaries
            if item["batch_size"] == row["batch_size"]
            and item["mode"] == "compiled"
        )

        row["throughput_speedup"] = (
            compiled["mean_throughput_images_per_second"]
            / eager["mean_throughput_images_per_second"]
        )

    write_csv(
        OUTPUT_DIR / "benchmark_summary.csv",
        summaries,
    )

    write_csv(
        OUTPUT_DIR / "compilation_times.csv",
        first_call_results,
    )

    print("\nBenchmark summary:")
    for row in summaries:
        print(row)

    print("\nFirst-call measurements:")
    for row in first_call_results:
        print(row)

    print("\nResults saved in", OUTPUT_DIR)


if __name__ == "__main__":
    main()