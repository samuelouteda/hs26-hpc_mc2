from pathlib import Path
import json

import torch
import torch.nn.functional as F

from source.config import MODEL_CFG
from source.experiment1.vit import ViT as ManualViT
from source.experiment7.vit_sdpa import ViT as SDPAViT


DEVICE = torch.device("cuda")
BATCH_SIZES = [4, 64]
SEED = 17

RTOL = 1e-4
ATOL = 1e-5

OUTPUT_DIR = Path("runs/experiment7")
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
        0,
        365,
        (batch_size,),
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

    print("Experiment 7: manual vs SDPA correctness")
    print("GPU:", torch.cuda.get_device_name(DEVICE))
    print("PyTorch:", torch.__version__)
    print("CUDA:", torch.version.cuda)
    print("Model config:", MODEL_CFG)
    print(f"Tolerances: rtol={RTOL}, atol={ATOL}")

    results = []

    for batch_size in BATCH_SIZES:
        print(f"\n--- Batch size {batch_size} ---")

        # Generate identical initial weights.
        torch.manual_seed(SEED)
        reference_model = ManualViT(**MODEL_CFG)
        initial_state = {
            key: value.detach().cpu().clone()
            for key, value in reference_model.state_dict().items()
        }
        del reference_model

        images, labels = make_inputs(batch_size)

        # Independent inputs with gradients enabled.
        manual_images = images.detach().clone().requires_grad_(True)
        sdpa_images = images.detach().clone().requires_grad_(True)

        # Manual implementation.
        manual_model = ManualViT(**MODEL_CFG).to(DEVICE)
        manual_model.load_state_dict(initial_state)
        manual_model.train()

        manual_logits = manual_model(manual_images)
        manual_loss = F.cross_entropy(manual_logits, labels)
        manual_loss.backward()

        # SDPA implementation.
        sdpa_model = SDPAViT(**MODEL_CFG).to(DEVICE)
        sdpa_model.load_state_dict(initial_state)
        sdpa_model.train()

        sdpa_logits = sdpa_model(sdpa_images)
        sdpa_loss = F.cross_entropy(sdpa_logits, labels)
        sdpa_loss.backward()

        torch.cuda.synchronize(DEVICE)

        # Compare outputs and losses.
        output_difference = (
            manual_logits - sdpa_logits
        ).abs().max().item()

        loss_difference = abs(
            manual_loss.item() - sdpa_loss.item()
        )

        outputs_match = torch.allclose(
            manual_logits,
            sdpa_logits,
            rtol=RTOL,
            atol=ATOL,
        )

        loss_matches = torch.allclose(
            manual_loss,
            sdpa_loss,
            rtol=RTOL,
            atol=ATOL,
        )

        # Compare input gradients.
        input_gradient_difference = (
            manual_images.grad - sdpa_images.grad
        ).abs().max().item()

        input_gradients_match = torch.allclose(
            manual_images.grad,
            sdpa_images.grad,
            rtol=RTOL,
            atol=ATOL,
        )

        # Compare parameter gradients.
        max_parameter_gradient_difference = 0.0
        parameter_gradients_match = True

        for (manual_name, manual_parameter), (
            sdpa_name, sdpa_parameter
        ) in zip(
            manual_model.named_parameters(),
            sdpa_model.named_parameters(),
        ):
            assert manual_name == sdpa_name

            difference = (
                manual_parameter.grad - sdpa_parameter.grad
            ).abs().max().item()

            max_parameter_gradient_difference = max(
                max_parameter_gradient_difference,
                difference,
            )

            if not torch.allclose(
                manual_parameter.grad,
                sdpa_parameter.grad,
                rtol=RTOL,
                atol=ATOL,
            ):
                parameter_gradients_match = False
                print(f"Parameter gradient mismatch: {manual_name}")

        result = {
            "batch_size": batch_size,
            "outputs_match": outputs_match,
            "loss_matches": loss_matches,
            "input_gradients_match": input_gradients_match,
            "parameter_gradients_match": parameter_gradients_match,
            "max_output_difference": output_difference,
            "loss_difference": loss_difference,
            "max_input_gradient_difference": input_gradient_difference,
            "max_parameter_gradient_difference":
                max_parameter_gradient_difference,
            "rtol": RTOL,
            "atol": ATOL,
        }

        results.append(result)

        print("Outputs match:", outputs_match)
        print("Loss matches:", loss_matches)
        print("Input gradients match:", input_gradients_match)
        print("Parameter gradients match:", parameter_gradients_match)
        print(f"Maximum output difference: {output_difference:.8e}")
        print(f"Loss difference: {loss_difference:.8e}")
        print(
            "Maximum input gradient difference: "
            f"{input_gradient_difference:.8e}"
        )
        print(
            "Maximum parameter gradient difference: "
            f"{max_parameter_gradient_difference:.8e}"
        )

        del (
            manual_model,
            sdpa_model,
            manual_images,
            sdpa_images,
            manual_logits,
            sdpa_logits,
            manual_loss,
            sdpa_loss,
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
        and r["input_gradients_match"]
        and r["parameter_gradients_match"]
        for r in results
    ):
        raise RuntimeError("Manual and SDPA results did not match.")


if __name__ == "__main__":
    main()