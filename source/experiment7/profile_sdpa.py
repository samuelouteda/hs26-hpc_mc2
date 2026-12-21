
from contextlib import nullcontext
from pathlib import Path
from collections import defaultdict
import csv
import json

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from source.config import MODEL_CFG
from source.experiment1.vit import ViT as ManualViT
from source.experiment7.vit_sdpa import ViT as SDPAViT


# --------------------------------------------------
# Configuration
# --------------------------------------------------

DEVICE = torch.device("cuda")

BATCH_SIZES = [4, 64]

MODES = {
    "manual_eager": None,
    "sdpa_auto": None,
    "sdpa_math": SDPBackend.MATH,
    "sdpa_memory_efficient": SDPBackend.EFFICIENT_ATTENTION,
}

SEED = 17
LEARNING_RATE = 3e-4

WARMUP_STEPS = 5
PROFILE_STEPS = 5

OUTPUT_DIR = Path("runs/experiment7/profiles")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# Backend selection
# --------------------------------------------------

def backend_context(mode):

    backend = MODES[mode]

    if mode in ("manual_eager", "sdpa_auto"):
        return nullcontext()

    return sdpa_kernel(backends=[backend])


# --------------------------------------------------
# Model initialization
# --------------------------------------------------

def create_reference_state():

    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

    model = ManualViT(**MODEL_CFG)

    return {
        key: value.detach().clone()
        for key, value in model.state_dict().items()
    }


def create_model(mode, reference_state):

    if mode == "manual_eager":
        model = ManualViT(**MODEL_CFG)
    else:
        model = SDPAViT(**MODEL_CFG)

    model.load_state_dict(reference_state, strict=True)

    return model.to(DEVICE)


# --------------------------------------------------
# Chrome trace analysis
# --------------------------------------------------

def extract_kernel_events(trace_path, case_name):

    with open(trace_path, "r") as file:
        trace = json.load(file)

    events = trace.get("traceEvents", [])

    kernel_events = []

    for event in events:

        category = str(event.get("cat", "")).lower()

        if (
            event.get("ph") != "X"
            or "kernel" not in category
            or "dur" not in event
        ):
            continue

        duration = event["dur"]

        if not isinstance(duration, (int, float)):
            continue

        kernel_events.append({
            "case": case_name,
            "kernel_name": event.get("name", "unknown"),
            "duration_us": duration,
            "timestamp_us": event.get("ts", ""),
            "pid": event.get("pid", ""),
            "tid": event.get("tid", ""),
        })

    return kernel_events


def save_kernel_summaries(all_kernel_events):

    grouped = defaultdict(list)

    for event in all_kernel_events:
        grouped[
            (event["case"], event["kernel_name"])
        ].append(event["duration_us"])

    summary_rows = []

    for (case, kernel_name), durations in grouped.items():

        summary_rows.append({
            "case": case,
            "kernel_name": kernel_name,
            "calls": len(durations),
            "total_duration_ms": sum(durations) / 1000,
            "mean_duration_us": sum(durations) / len(durations),
            "max_duration_us": max(durations),
        })

    path = OUTPUT_DIR / "kernel_summary.csv"

    with path.open("w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "case",
                "kernel_name",
                "calls",
                "total_duration_ms",
                "mean_duration_us",
                "max_duration_us",
            ],
        )

        writer.writeheader()
        writer.writerows(summary_rows)

    return summary_rows


# --------------------------------------------------
# Single profile
# --------------------------------------------------

def profile_case(batch_size, mode, reference_state):

    case_name = f"{mode}_batch{batch_size}"

    print(f"\n{'=' * 60}")
    print(f"Profiling: {case_name}")
    print(f"{'=' * 60}")

    model = create_model(mode, reference_state)
    model.train()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
    )

    images = torch.randn(
        batch_size,
        3,
        MODEL_CFG["img_size"],
        MODEL_CFG["img_size"],
        device=DEVICE,
        dtype=torch.float32,
    )

    labels = torch.randint(
        0,
        365,
        (batch_size,),
        device=DEVICE,
    )

    def training_step():

        optimizer.zero_grad(set_to_none=True)

        with backend_context(mode):

            with torch.profiler.record_function("model_forward"):
                logits = model(images)

            with torch.profiler.record_function("loss_calculation"):
                loss = F.cross_entropy(logits, labels)

            with torch.profiler.record_function("backward"):
                loss.backward()

        with torch.profiler.record_function("optimizer_step"):
            optimizer.step()

    # Warmup before profiling
    print(f"Warmup: {WARMUP_STEPS} steps")

    for _ in range(WARMUP_STEPS):
        training_step()

    torch.cuda.synchronize()

    # Profile
    print(f"Profiling: {PROFILE_STEPS} steps")

    activities = [
        torch.profiler.ProfilerActivity.CPU,
        torch.profiler.ProfilerActivity.CUDA,
    ]

    with torch.profiler.profile(
        activities=activities,
        record_shapes=True,
        profile_memory=True,
        with_stack=False,
    ) as prof:

        for _ in range(PROFILE_STEPS):
            training_step()
            prof.step()

    torch.cuda.synchronize()

    # Export Chrome trace
    trace_path = OUTPUT_DIR / f"{case_name}.json"

    prof.export_chrome_trace(str(trace_path))

    # Export operator tables
    cuda_table = prof.key_averages().table(
        sort_by="self_cuda_time_total",
        row_limit=50,
    )

    cpu_table = prof.key_averages().table(
        sort_by="self_cpu_time_total",
        row_limit=50,
    )

    with open(
        OUTPUT_DIR / f"{case_name}_cuda_operators.txt",
        "w",
    ) as file:
        file.write(cuda_table)

    with open(
        OUTPUT_DIR / f"{case_name}_cpu_operators.txt",
        "w",
    ) as file:
        file.write(cpu_table)

    print("\nTop CUDA operators:")
    print(cuda_table)

    print(f"\nTrace saved: {trace_path}")

    # Extract CUDA kernel events
    kernel_events = extract_kernel_events(
        trace_path,
        case_name,
    )

    print(f"CUDA kernel events found: {len(kernel_events)}")

    del model, optimizer, images, labels
    torch.cuda.empty_cache()

    return kernel_events


# --------------------------------------------------
# Main
# --------------------------------------------------

def main():

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available.")

    print("Experiment 7: SDPA profiling")

    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"PyTorch: {torch.__version__}")
    print(f"CUDA: {torch.version.cuda}")
    print(f"Model config: {MODEL_CFG}")

    reference_state = create_reference_state()

    all_kernel_events = []

    for batch_size in BATCH_SIZES:

        for mode in MODES:

            events = profile_case(
                batch_size,
                mode,
                reference_state,
            )

            all_kernel_events.extend(events)

    # Save individual kernel events
    details_path = OUTPUT_DIR / "kernel_details.csv"

    with details_path.open("w", newline="") as file:

        fields = [
            "case",
            "kernel_name",
            "duration_us",
            "timestamp_us",
            "pid",
            "tid",
        ]

        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(all_kernel_events)

    # Save aggregated kernel information
    summary_rows = save_kernel_summaries(
        all_kernel_events
    )

    print("\nKernel summary:")
    for row in summary_rows:
        print(row)

    print("\nAll profiles completed.")
    print(f"Output directory: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
