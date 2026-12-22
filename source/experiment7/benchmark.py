
from contextlib import nullcontext
from pathlib import Path
import csv
import statistics
import time

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from source.config import MODEL_CFG
from source.experiment1.vit import ManualMultiHeadAttention, ViT as ManualViT
from source.experiment7.vit_sdpa import (
    SDPA_MultiHeadAttention,
    ViT as SDPAViT,
)


# --------------------------------------------------
# Configuration
# --------------------------------------------------

DEVICE = torch.device("cuda")
BATCH_SIZES = [4, 64]

WARMUP_STEPS = 10
MEASURED_STEPS = 30
REPEATS = 3

SEED = 17
LEARNING_RATE = 3e-4

OUTPUT_DIR = Path("runs/experiment7")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODES = {
    "manual_eager": None,
    "sdpa_auto": None,
    "sdpa_math": SDPBackend.MATH,
    "sdpa_memory_efficient": SDPBackend.EFFICIENT_ATTENTION,
}


# --------------------------------------------------
# Backend context
# --------------------------------------------------

def backend_context(mode):
    backend = MODES[mode]

    if mode == "manual_eager" or mode == "sdpa_auto":
        return nullcontext()

    return sdpa_kernel(backends=[backend])


# --------------------------------------------------
# Model helpers
# --------------------------------------------------

def find_attention_module(model):
    """Find the first multi-head attention module in a ViT."""

    for module in model.modules():
        if (
            hasattr(module, "qkv")
            and hasattr(module, "proj")
            and hasattr(module, "h")
            and hasattr(module, "dh")
        ):
            return module

    raise RuntimeError("Could not find an attention module in the model.")


def create_reference_state():
    """Create one common initialization for all benchmark modes."""

    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

    model = ManualViT(**MODEL_CFG)

    state = {
        key: value.detach().clone()
        for key, value in model.state_dict().items()
    }

    return state


def create_model(mode, reference_state):
    if mode == "manual_eager":
        model = ManualViT(**MODEL_CFG)
    else:
        model = SDPAViT(**MODEL_CFG)

    model.load_state_dict(reference_state, strict=True)
    return model.to(DEVICE)


def create_attention_module(mode, reference_state):
    dim = MODEL_CFG["dim"]
    heads = MODEL_CFG["heads"]

    if mode == "manual_eager":
        module = ManualMultiHeadAttention(dim, heads)
    else:
        module = SDPA_MultiHeadAttention(dim, heads)

    module.load_state_dict(reference_state, strict=True)
    return module.to(DEVICE)


# --------------------------------------------------
# Measurement helpers
# --------------------------------------------------

def measure_repeated_steps(step_fn):
    """Measure average step time and peak memory across repetitions."""

    times_ms = []
    peak_allocated = []
    peak_reserved = []

    for repeat in range(REPEATS):

        # Warmup
        for _ in range(WARMUP_STEPS):
            step_fn()

        torch.cuda.synchronize()

        # Reset peak counters after warmup
        torch.cuda.reset_peak_memory_stats(DEVICE)

        start = time.perf_counter()

        for _ in range(MEASURED_STEPS):
            step_fn()

        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start

        times_ms.append(
            elapsed * 1000 / MEASURED_STEPS
        )

        peak_allocated.append(
            torch.cuda.max_memory_allocated(DEVICE) / (1024 ** 2)
        )

        peak_reserved.append(
            torch.cuda.max_memory_reserved(DEVICE) / (1024 ** 2)
        )

        print(
            f"  Repeat {repeat + 1}/{REPEATS}: "
            f"{times_ms[-1]:.3f} ms/step"
        )

    return {
        "mean_step_time_ms": statistics.mean(times_ms),
        "std_step_time_ms": (
            statistics.stdev(times_ms) if len(times_ms) > 1 else 0.0
        ),
        "peak_allocated_mib": max(peak_allocated),
        "peak_reserved_mib": max(peak_reserved),
    }


# --------------------------------------------------
# Attention-only benchmark
# --------------------------------------------------

def benchmark_attention(batch_size, mode, reference_attention_state):

    print(f"\nAttention benchmark: batch={batch_size}, mode={mode}")

    module = create_attention_module(mode, reference_attention_state)
    module.eval()

    sequence_length = (
        MODEL_CFG["img_size"] // MODEL_CFG["patch"]
    ) ** 2

    tokens = torch.randn(
        batch_size,
        sequence_length,
        MODEL_CFG["dim"],
        device=DEVICE,
        dtype=torch.float32,
    )

    def forward_step():
        with backend_context(mode):
            with torch.no_grad():
                module(tokens)

    def forward_backward_step():
        module.zero_grad(set_to_none=True)

        with backend_context(mode):
            x = tokens.detach().requires_grad_(True)
            output = module(x)
            loss = output.square().mean()
            loss.backward()

    results = []

    for task, step_fn in [
        ("forward", forward_step),
        ("forward_backward", forward_backward_step),
    ]:
        print(f"  Measuring {task}...")

        measurements = measure_repeated_steps(step_fn)

        results.append({
            "task": task,
            "batch_size": batch_size,
            "mode": mode,
            "requested_backend": mode,
            "observed_backend": "pending_trace_verification",
            **measurements,
        })

    del module, tokens
    torch.cuda.empty_cache()

    return results


# --------------------------------------------------
# Full-model training benchmark
# --------------------------------------------------

def benchmark_training(batch_size, mode, reference_state):

    print(f"\nTraining benchmark: batch={batch_size}, mode={mode}")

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
            logits = model(images)
            loss = F.cross_entropy(logits, labels)
            loss.backward()

        optimizer.step()

    measurements = measure_repeated_steps(training_step)

    mean_time = measurements["mean_step_time_ms"]

    result = {
        "task": "full_training_step",
        "batch_size": batch_size,
        "mode": mode,
        "requested_backend": mode,
        "observed_backend": "pending_trace_verification",
        **measurements,
        "mean_throughput_images_per_second": (
            batch_size * 1000 / mean_time
        ),
    }

    del model, optimizer, images, labels
    torch.cuda.empty_cache()

    return result


# --------------------------------------------------
# CSV output
# --------------------------------------------------

def save_csv(filename, rows):

    if not rows:
        return

    path = OUTPUT_DIR / filename

    with path.open("w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys()),
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nSaved: {path}")


# --------------------------------------------------
# Main
# --------------------------------------------------

def main():

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available.")

    print("Experiment 7: SDPA benchmark")
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"PyTorch: {torch.__version__}")
    print(f"CUDA: {torch.version.cuda}")
    print(f"Model config: {MODEL_CFG}")
    print(f"Batch sizes: {BATCH_SIZES}")
    print(f"Modes: {list(MODES.keys())}")

    # One common initialization for every mode
    reference_state = create_reference_state()

    # Extract common attention weights
    reference_model = ManualViT(**MODEL_CFG)
    reference_model.load_state_dict(reference_state)

    reference_attention = find_attention_module(reference_model)

    reference_attention_state = {
        key: value.detach().clone()
        for key, value in reference_attention.state_dict().items()
    }

    # Check that the attention implementations have matching parameters
    manual_attention = ManualMultiHeadAttention(
        MODEL_CFG["dim"],
        MODEL_CFG["heads"],
    )
    sdpa_attention = SDPA_MultiHeadAttention(
        MODEL_CFG["dim"],
        MODEL_CFG["heads"],
    )

    manual_attention.load_state_dict(reference_attention_state)
    sdpa_attention.load_state_dict(reference_attention_state, strict=True)

    del reference_model, reference_attention
    del manual_attention, sdpa_attention

    attention_results = []
    training_results = []

    for batch_size in BATCH_SIZES:

        for mode in MODES:

            attention_results.extend(
                benchmark_attention(
                    batch_size,
                    mode,
                    reference_attention_state,
                )
            )

            training_results.append(
                benchmark_training(
                    batch_size,
                    mode,
                    reference_state,
                )
            )

    save_csv("attention_benchmark.csv", attention_results)
    save_csv("training_benchmark.csv", training_results)

    print("\nExperiment 7 benchmark completed.")


if __name__ == "__main__":
    main()
