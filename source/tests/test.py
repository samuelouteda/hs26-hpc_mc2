import torch

x = torch.randn(100, 100)
y = x @ x.T

print(y.shape)
print(torch.isfinite(y).all())
