from pathlib import Path
import json

import torch
import torch.nn.functional as F

from source.config import MODEL_CFG
from source.experiment1.vit import ViT


DEVICE = torch.device("cuda")
BATCH_SIZES = [4, 64]
LEARNING_RATE = 3e-4
SEED = 17

RTOL = 1e-4
ATOL = 1e-5

OUTPUT_DIR = Path("runs/experiment6")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def make_inputs(batch_size):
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
        0, 365, (batch_size,),
        device=DEVICE,
        generator=generator,
    )

    return images, labels


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available.")

    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.set_float32_matmul_precision("highest")

    print("Experiment 6: eager vs compiled correctness")
    print("GPU:", torch.cuda.get_device_name(DEVICE))
    print("PyTorch:", torch.__version__)
    print("CUDA:", torch.version.cuda)
    print("Tolerances:", f"rtol={RTOL}, atol={ATOL}")

    results = []

    for batch_size in BATCH_SIZES:
        print(f"\n--- Batch size {batch_size} ---")

        # Generate exactly the same initial weights.
        torch.manual_seed(SEED)
        reference_model = ViT(**MODEL_CFG).to(DEVICE)
        initial_state = {
            key: value.detach().clone()
            for key, value in reference_model.state_dict().items()
        }
        del reference_model

        images, labels = make_inputs(batch_size)

        # Independent eager model.
        eager_model = ViT(**MODEL_CFG).to(DEVICE)
        eager_model.load_state_dict(initial_state)
        eager_model.train()

        eager_logits = eager_model(images)
        eager_loss = F.cross_entropy(eager_logits, labels)
        eager_loss.backward()

        eager_gradients = {
            name: parameter.grad.detach().clone()
            for name, parameter in eager_model.named_parameters()
        }

        # Independent compiled model with identical weights.
        compiled_model = ViT(**MODEL_CFG).to(DEVICE)
        compiled_model.load_state_dict(initial_state)
        compiled_model.train()

        compiled_model = torch.compile(compiled_model)

        compiled_logits = compiled_model(images)
        compiled_loss = F.cross_entropy(compiled_logits, labels)
        compiled_loss.backward()

        torch.cuda.synchronize(DEVICE)

        # Compare outputs and loss.
        output_difference = (
            eager_logits - compiled_logits
        ).abs().max().item()

        loss_difference = abs(
            eager_loss.item() - compiled_loss.item()
        )

        outputs_match = torch.allclose(
            eager_logits,
            compiled_logits,
            rtol=RTOL,
            atol=ATOL,
        )

        loss_matches = torch.allclose(
            eager_loss,
            compiled_loss,
            rtol=RTOL,
            atol=ATOL,
        )

        # Compare gradients.
        max_gradient_difference = 0.0
        gradients_match = True

        for name, parameter in compiled_model._orig_mod.named_parameters():
            eager_gradient = eager_gradients[name]
            compiled_gradient = parameter.grad

            difference = (
                eager_gradient - compiled_gradient
            ).abs().max().item()

            max_gradient_difference = max(
                max_gradient_difference, difference
            )

            if not torch.allclose(
                eager_gradient,
                compiled_gradient,
                rtol=RTOL,
                atol=ATOL,
            ):
                gradients_match = False
                print(f"Gradient mismatch: {name}")

        result = {
            "batch_size": batch_size,
            "outputs_match": outputs_match,
            "loss_matches": loss_matches,
            "gradients_match": gradients_match,
            "max_output_difference": output_difference,
            "loss_difference": loss_difference,
            "max_gradient_difference": max_gradient_difference,
            "rtol": RTOL,
            "atol": ATOL,
        }

        results.append(result)

        print("Outputs match:", outputs_match)
        print("Loss matches:", loss_matches)
        print("Gradients match:", gradients_match)
        print(f"Maximum output difference: {output_difference:.8e}")
        print(f"Loss difference: {loss_difference:.8e}")
        print(
            "Maximum gradient difference: "
            f"{max_gradient_difference:.8e}"
        )

        del (
            eager_model,
            compiled_model,
            eager_logits,
            compiled_logits,
            eager_loss,
            compiled_loss,
            eager_gradients,
            images,
            labels,
        )
        torch.cuda.empty_cache()

    output_path = OUTPUT_DIR / "correctness_results.json"

    with output_path.open("w") as f:
        json.dump(results, f, indent=4)

    print("\nResults saved to:", output_path)

    if not all(
        r["outputs_match"]
        and r["loss_matches"]
        and r["gradients_match"]
        for r in results
    ):
        raise RuntimeError("Eager and compiled results did not match.")


if __name__ == "__main__":
    main()