
from pathlib import Path
import csv
import json
import statistics

import torch
import torch.nn.functional as F
from torch.profiler import ProfilerActivity, profile, record_function

from source.config import MODEL_CFG
from source.experiment1.vit import ViT


DEVICE = torch.device("cuda")

BATCH_SIZES = [4, 64]
WARMUP_STEPS = 10
PROFILE_STEPS = 5
LEARNING_RATE = 3e-4
SEED = 17

OUTPUT_DIR = Path("runs/experiment6/traces")


def create_inputs(batch_size):
    generator = torch.Generator(device="cpu")
    generator.manual_seed(SEED + batch_size)

    images = torch.randn(
        batch_size, 3, MODEL_CFG["img_size"], MODEL_CFG["img_size"],
        generator=generator,
    ).to(DEVICE)

    labels = torch.randint(
        0, 365, (batch_size,),
        generator=generator,
    ).to(DEVICE)

    return images, labels


def training_step(model, optimizer, images, labels):
    optimizer.zero_grad(set_to_none=True)
    logits = model(images)
    loss = F.cross_entropy(logits, labels)
    loss.backward()
    optimizer.step()


def create_model(initial_state):
    model = ViT(**MODEL_CFG).to(DEVICE)
    model.load_state_dict(initial_state)
    model.train()
    return model


def profile_configuration(batch_size, mode, initial_state):
    print(f"\nProfiling {mode}, batch size {batch_size}")

    # Fresh model and optimizer for every configuration.
    model = create_model(initial_state)

    if mode == "compiled":
        model = torch.compile(model)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
    )

    images, labels = create_inputs(batch_size)

    # Warm-up includes forward, backward, and optimizer updates.
    # For compiled mode, this also triggers compilation.
    print(f"Running {WARMUP_STEPS} warm-up steps...")

    for _ in range(WARMUP_STEPS):
        training_step(model, optimizer, images, labels)

    torch.cuda.synchronize()
    optimizer.zero_grad(set_to_none=True)

    # Capture only steady-state training steps.
    trace_name = f"{mode}_batch{batch_size}"

    print(f"Capturing {PROFILE_STEPS} profiling steps...")

    with profile(
        activities=[
            ProfilerActivity.CPU,
            ProfilerActivity.CUDA,
        ],
        record_shapes=True,
        profile_memory=True,
        with_stack=False,
    ) as prof:

        for _ in range(PROFILE_STEPS):
            with record_function("training_step"):
                training_step(model, optimizer, images, labels)

            prof.step()

    torch.cuda.synchronize()

    # Save Chrome trace for Perfetto.
    trace_path = OUTPUT_DIR / f"{trace_name}.json"
    prof.export_chrome_trace(str(trace_path))

    # Save operator summary.
    table_path = OUTPUT_DIR / f"{trace_name}_operators.txt"

    table = prof.key_averages().table(
        sort_by="self_cuda_time_total",
        row_limit=40,
    )

    table_path.write_text(table, encoding="utf-8")

    print(f"Trace saved: {trace_path}")
    print(f"Operator table saved: {table_path}")

    del optimizer, model, images, labels
    torch.cuda.empty_cache()


def analyze_trace_files():
    """Extract CUDA kernel counts and durations from Chrome traces."""

    summary_rows = []
    kernel_rows = []

    for batch_size in BATCH_SIZES:
        for mode in ["eager", "compiled"]:
            trace_path = OUTPUT_DIR / f"{mode}_batch{batch_size}.json"

            with trace_path.open(encoding="utf-8") as f:
                trace = json.load(f)

            kernel_events = [
                event for event in trace.get("traceEvents", [])
                if event.get("ph") == "X"
                and "kernel" in event.get("cat", "").lower()
                and "dur" in event
            ]

            durations = [event["dur"] for event in kernel_events]

            summary_rows.append({
                "batch_size": batch_size,
                "mode": mode,
                "kernel_count": len(kernel_events),
                "total_kernel_time_ms": sum(durations) / 1000,
                "mean_kernel_time_us": (
                    statistics.mean(durations) if durations else 0
                ),
                "median_kernel_time_us": (
                    statistics.median(durations) if durations else 0
                ),
                "max_kernel_time_us": max(durations) if durations else 0,
            })

            # Aggregate kernel events by name.
            grouped = {}

            for event in kernel_events:
                name = event.get("name", "unknown")
                grouped.setdefault(name, []).append(event["dur"])

            for name, times in grouped.items():
                kernel_rows.append({
                    "batch_size": batch_size,
                    "mode": mode,
                    "kernel_name": name,
                    "calls": len(times),
                    "total_time_ms": sum(times) / 1000,
                    "mean_time_us": statistics.mean(times),
                    "max_time_us": max(times),
                })

    summary_path = OUTPUT_DIR / "kernel_summary.csv"

    with summary_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=summary_rows[0].keys())
        writer.writeheader()
        writer.writerows(summary_rows)

    kernel_path = OUTPUT_DIR / "kernel_details.csv"

    with kernel_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=kernel_rows[0].keys())
        writer.writeheader()
        writer.writerows(kernel_rows)

    print("\n=== CUDA Kernel Summary ===")

    for row in summary_rows:
        print(
            f"{row['mode']:8} batch={row['batch_size']:2} | "
            f"kernels={row['kernel_count']:4} | "
            f"total={row['total_kernel_time_ms']:.3f} ms | "
            f"mean={row['mean_kernel_time_us']:.2f} us"
        )

    print(f"\nSaved: {summary_path}")
    print(f"Saved: {kernel_path}")


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.set_float32_matmul_precision("highest")

    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"PyTorch: {torch.__version__}")
    print(f"CUDA: {torch.version.cuda}")

    # Common initial weights for every configuration.
    reference_model = ViT(**MODEL_CFG)
    initial_state = {
        key: value.detach().cpu().clone()
        for key, value in reference_model.state_dict().items()
    }
    del reference_model

    for batch_size in BATCH_SIZES:
        for mode in ["eager", "compiled"]:
            profile_configuration(batch_size, mode, initial_state)

    analyze_trace_files()

    print("\nExperiment 6 profiling completed.")


if __name__ == "__main__":
    main()
