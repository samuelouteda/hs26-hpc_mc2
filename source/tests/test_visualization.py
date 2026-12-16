import torch
import torch.nn as nn
from torchview import draw_graph

class SimpleModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 10)
        )

    def forward(self, x):
        return self.layers(x)


model = SimpleModel()
x = torch.randn(4, 128)

# Torchview
graph = draw_graph(
    model,
    input_data=x,
    graph_name="test_model",
    show_shapes=True
)

graph.visual_graph.render(
    filename="tests/test_model_graph",
    format="png",
    cleanup=True
)

print("Torchview graph generated successfully!")

# TorchLens
# Testing lateeeer

print("Model output:", model(x).shape)
