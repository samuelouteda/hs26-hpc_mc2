import torch
import torch.nn as nn
import torchlens as tl

model = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 10)).eval()
x = torch.randn(4, 128)

trace = tl.trace(model, x, save="all")
print(trace.layer_labels)
print(trace[trace.layer_labels[1]].out.shape)   # first real op's output
print(tl.summary(model, x))
tl.draw(model, x, path="tl_graph.svg", file_format="svg")

# Discover where timing metadata lives (Experiment 4 needs this)
print([n for n in dir(trace) if not n.startswith("_")])