from pathlib import Path

import torch
from torchview import draw_graph

from source.config import MODEL_CFG
from source.experiment1.vit import ViT


def main():
    # Use a representative CPU input.
    batch_size = 2
    x = torch.randn(batch_size, 3, MODEL_CFG["img_size"], MODEL_CFG["img_size"])

    # Initialize the model.
    model = ViT(**MODEL_CFG)
    model.eval()

    # Generate the computation graph.
    graph = draw_graph(
        model,
        input_data=x,
        graph_name="vit_experiment2",
        device="cpu",
        show_shapes=True,
        expand_nested=True,
    )

    # Save the graph.
    output_dir = Path("runs/experiment2")
    output_dir.mkdir(parents=True, exist_ok=True)

    graph.visual_graph.render(
        filename=str(output_dir / "model_graph"),
        format="png",
        cleanup=True,
    )

    print(f"Graph saved to {output_dir / 'model_graph.png'}")
    print(f"Input shape: {tuple(x.shape)}")
    print(f"Output shape: {tuple(model(x).shape)}")
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")


if __name__ == "__main__":
    main()
