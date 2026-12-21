
from pathlib import Path
import argparse
import importlib.metadata

import torch
import torchlens as tl
from torchlens.options import CaptureOptions

from source.config import MODEL_CFG
from source.experiment1.vit import ViT


BATCH_SIZE = 16
SEED = 42

OUTPUT_DIR = Path("runs/experiment4")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default="cuda",
        help="Device used for the model forward pass",
    )
    args = parser.parse_args()

    device = torch.device(args.device)

    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")

    suffix = "_cpu" if device.type == "cpu" else ""

    torch.manual_seed(SEED)

    if device.type == "cuda":
        torch.cuda.manual_seed_all(SEED)

    torch.set_float32_matmul_precision("highest")

    # Model and input
    model = ViT(**MODEL_CFG).to(device)
    model.eval()

    x = torch.randn(
        BATCH_SIZE,
        3,
        MODEL_CFG["img_size"],
        MODEL_CFG["img_size"],
        device=device,
        dtype=torch.float32,
    )

    parameter_count = sum(p.numel() for p in model.parameters())

    print("=== Workload ===")
    print("Execution device:", device)
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))
    print("PyTorch:", torch.__version__)
    print("TorchLens:", importlib.metadata.version("torchlens"))
    print("Model configuration:", MODEL_CFG)
    print("Parameters:", parameter_count)
    print("Input shape:", tuple(x.shape))
    print("Input dtype:", x.dtype)
    print("Batch size:", BATCH_SIZE)

    # TorchLens capture
    capture_options = CaptureOptions(
        inference_only=True,
        detach_saved_activations=True,
        output_device="cpu",
        unwrap_when_done=True,
    )

    print("\n=== TorchLens capture ===")

    if device.type == "cuda":
        torch.cuda.synchronize()

    trace = tl.trace(
        model,
        inputs=x,
        capture=capture_options,
        save="all",
    )

    if device.type == "cuda":
        torch.cuda.synchronize()

    print("Capture completed.")

    # Capture metadata
    print("\n=== Capture options ===")
    print(trace.options)

    print("\n=== Provenance ===")
    print(trace.provenance.summary())

    print("\n=== Trace cost ===")
    print(trace.cost)

    # Operation metadata
    df = trace.to_pandas()

    print("\n=== First 15 operations ===")
    print(df.head(15).to_string(index=False))

    csv_path = OUTPUT_DIR / f"torchlens_operations{suffix}.csv"
    df.to_csv(csv_path, index=False)

    # Graph exports
    svg_path = OUTPUT_DIR / f"vit_torchlens{suffix}.svg"
    html_path = OUTPUT_DIR / f"vit_torchlens{suffix}.html"

    tl.export.svg(trace, svg_path)
    tl.export.html(trace, html_path)

    print("\nOperation table saved:", csv_path)
    print("SVG graph saved:", svg_path)
    print("HTML graph saved:", html_path)

    trace.cleanup()
    del trace

    print("\nTorchLens capture completed successfully.")


if __name__ == "__main__":
    main()
