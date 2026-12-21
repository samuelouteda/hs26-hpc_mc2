from pathlib import Path
import csv

import torch
import torch.nn.functional as F
from torch.profiler import profile, ProfilerActivity, record_function

from source.config import MODEL_CFG
from source.experiment1.vit import ViT


DEVICE = torch.device("cuda")
BATCH_SIZES = [1, 64]

WARMUP_STEPS = 5
PROFILED_STEPS = 5

LEARNING_RATE = 3e-4
SEED = 17

OUTPUT_DIR = Path("runs/experiment5")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def training_step(model, optimizer, images, labels):
    """The same training operations used in experiment1/train.py."""

    with record_function("training/zero_grad"):
        optimizer.zero_grad(set_to_none=True)

    with record_function("training/forward_and_loss"):
        logits = model(images)
        loss = F.cross_entropy(logits, labels)

    with record_function("training/backward"):
        loss.backward()

    with record_function("training/optimizer_step"):
        optimizer.step()


def write_operator_summary(prof, batch_size):
    """Export operator-level timing, shape, and memory information."""

    events = prof.key_averages(group_by_input_shape=True)
    rows = []

    for event in events:
        rows.append({
            "operator": event.key,
            "input_shapes": str(event.input_shapes),
            "calls": event.count,
            "self_cpu_time_us": event.self_cpu_time_total,
            "total_cpu_time_us": event.cpu_time_total,
            "self_cuda_time_us": getattr(
                event, "self_cuda_time_total", 0
            ),
            "total_cuda_time_us": getattr(
                event, "cuda_time_total", 0
            ),
            "self_cpu_memory_bytes": event.self_cpu_memory_usage,
            "self_cuda_memory_bytes": getattr(
                event, "self_cuda_memory_usage", 0
            ),
        })

    output_path = OUTPUT_DIR / f"trace_operators_bs{batch_size}.csv"

    if rows:
        with output_path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)

    print(f"\nOperator summary for batch size {batch_size}")
    print(
        events.table(
            sort_by="self_cuda_time_total",
            row_limit=25,
            max_name_column_width=50,
        )
    )
    print("Operator CSV saved to:", output_path)


def capture_trace(batch_size, initial_state):
    print(f"\n{'=' * 60}")
    print(f"Capturing trace for batch size {batch_size}")
    print(f"{'=' * 60}")

    model = ViT(**MODEL_CFG).to(DEVICE)
    model.load_state_dict(initial_state)
    model.train()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
    )

    # Generate and transfer the inputs before profiling.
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

    print("Input shape:", tuple(images.shape))
    print("Labels shape:", tuple(labels.shape))

    # Warm up CUDA kernels and initialize optimizer state.
    for _ in range(WARMUP_STEPS):
        training_step(model, optimizer, images, labels)

    torch.cuda.synchronize(DEVICE)
    optimizer.zero_grad(set_to_none=True)
    torch.cuda.synchronize(DEVICE)

    # Capture only the selected training steps.
    activities = [
        ProfilerActivity.CPU,
        ProfilerActivity.CUDA,
    ]

    with profile(
        activities=activities,
        record_shapes=True,
        profile_memory=True,
        with_stack=False,
    ) as prof:

        for step in range(PROFILED_STEPS):
            with record_function(f"profiled_training_step_{step + 1}"):
                training_step(model, optimizer, images, labels)

            prof.step()

    torch.cuda.synchronize(DEVICE)

    # Export the Chrome trace for inspection in Perfetto.
    trace_path = OUTPUT_DIR / f"trace_bs{batch_size}.json"
    prof.export_chrome_trace(str(trace_path))

    print("Chrome trace saved to:", trace_path)

    write_operator_summary(prof, batch_size)

    del prof, model, optimizer, images, labels
    torch.cuda.empty_cache()


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available.")

    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.set_float32_matmul_precision("highest")

    print("Experiment 5: representative GPU traces")
    print("GPU:", torch.cuda.get_device_name(DEVICE))
    print("PyTorch:", torch.__version__)
    print("CUDA:", torch.version.cuda)
    print("Model config:", MODEL_CFG)
    print("Warm-up steps:", WARMUP_STEPS)
    print("Profiled steps:", PROFILED_STEPS)

    # One common initial state for both trace captures.
    reference_model = ViT(**MODEL_CFG)
    initial_state = {
        key: value.detach().cpu().clone()
        for key, value in reference_model.state_dict().items()
    }
    del reference_model

    for batch_size in BATCH_SIZES:
        capture_trace(batch_size, initial_state)

    print("\nTrace capture completed.")


if __name__ == "__main__":
    main()