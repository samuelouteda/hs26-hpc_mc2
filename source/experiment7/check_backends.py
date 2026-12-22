
from pathlib import Path
import csv
import warnings

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from source.config import MODEL_CFG


DEVICE = torch.device("cuda")
BATCH_SIZES = [4, 64]

OUTPUT_DIR = Path("runs/experiment7")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


BACKENDS = {
    "math": SDPBackend.MATH,
    "flash_attention": SDPBackend.FLASH_ATTENTION,
    "memory_efficient": SDPBackend.EFFICIENT_ATTENTION,
    "cudnn": SDPBackend.CUDNN_ATTENTION,
}


def test_backend(batch_size, backend_name, backend):
    dim = MODEL_CFG["dim"]
    heads = MODEL_CFG["heads"]
    head_dim = dim // heads

    sequence_length = (
        MODEL_CFG["img_size"] // MODEL_CFG["patch"]
    ) ** 2

    q = torch.randn(
        batch_size, heads, sequence_length, head_dim,
        device=DEVICE,
        dtype=torch.float32,
        requires_grad=True,
    )

    k = torch.randn_like(q, requires_grad=True)
    v = torch.randn_like(q, requires_grad=True)

    status = "success"
    diagnostic = ""

    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")

            with sdpa_kernel(backends=[backend]):
                output = F.scaled_dot_product_attention(
                    q, k, v,
                    dropout_p=0.0,
                    is_causal=False,
                )

                loss = output.square().mean()
                loss.backward()

            diagnostic = " | ".join(
                str(w.message) for w in caught
            )

    except Exception as exc:
        status = "unsupported"
        diagnostic = str(exc)

    result = {
        "batch_size": batch_size,
        "requested_backend": backend_name,
        "dtype": "float32",
        "sequence_length": sequence_length,
        "head_dim": head_dim,
        "status": status,
        "diagnostic": diagnostic,
    }

    print(result, flush=True)

    del q, k, v
    if "output" in locals():
        del output
    if "loss" in locals():
        del loss

    torch.cuda.empty_cache()

    return result


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable.")

    print("Experiment 7: SDPA backend compatibility")
    print("GPU:", torch.cuda.get_device_name(DEVICE))
    print("PyTorch:", torch.__version__)
    print("CUDA:", torch.version.cuda)
    print("Model config:", MODEL_CFG)

    results = []

    for batch_size in BATCH_SIZES:
        print(f"\n=== Batch size {batch_size} ===")

        for backend_name, backend in BACKENDS.items():
            results.append(
                test_backend(batch_size, backend_name, backend)
            )

    output_path = OUTPUT_DIR / "backend_compatibility.csv"

    with output_path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(results[0].keys()),
        )
        writer.writeheader()
        writer.writerows(results)

    print("\nResults saved to:", output_path)


if __name__ == "__main__":
    main()
