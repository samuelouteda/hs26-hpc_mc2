import torch
import torch.nn.functional as F
from source.experiment1.vit import ViT, ManualMultiHeadAttention
from source.config import MODEL_CFG as CFG

torch.set_float32_matmul_precision("highest")
torch.manual_seed(0)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

S, P = CFG["img_size"], CFG["patch"]
G = S // P
print("device:", device, "| threads:", torch.get_num_threads())

model = ViT(**CFG).to(device)
print("params:", sum(p.numel() for p in model.parameters()))

# 1. Patch ordering: each pixel encodes its own (channel, row, col)
img = (torch.arange(3)[:, None, None] * S * S
       + torch.arange(S)[:, None] * S + torch.arange(S)[None, :]).float()[None]
patches = model.patchify(img.to(device)).cpu()
i, j, c, u, v = 2, 5, 1, 3, 7
got = patches[0, i * G + j, (c * P + u) * P + v].item()
expected = c * S * S + (i * P + u) * S + (j * P + v)
assert got == expected, (got, expected)
print("patch ordering OK")

# 2. Attention sanity checks
D, h = 64, 4
attn = ManualMultiHeadAttention(D, h).eval()
x1 = torch.randn(2, 1, D)                      # N=1 -> output = proj(V)
v1 = (x1 @ attn.qkv.weight.T + attn.qkv.bias)[..., 2 * D:]
torch.testing.assert_close(attn(x1), attn.proj(v1), rtol=1e-4, atol=1e-5)

x = torch.randn(2, 5, D)                       # zero scores -> mean of V rows
with torch.no_grad():
    attn.qkv.weight[:2 * D] = 0
    attn.qkv.bias[:2 * D] = 0
vv = (x @ attn.qkv.weight.T + attn.qkv.bias)[..., 2 * D:]
exp = attn.proj(vv.mean(dim=1, keepdim=True).expand(-1, x.shape[1], -1))
torch.testing.assert_close(attn(x), exp, rtol=1e-4, atol=1e-5)
print("attention sanity OK")

# 3. One training step: shapes, finite loss/grads, parameters update
model.train()
opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
xb = torch.randn(4, 3, S, S, device=device)
yb = torch.randint(0, 365, (4,), device=device)
before = [p.detach().clone() for p in model.parameters()]
opt.zero_grad(set_to_none=True)
logits = model(xb)
assert logits.shape == (4, 365)
loss = F.cross_entropy(logits, yb)
loss.backward()
assert torch.isfinite(loss)
assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
opt.step()
assert any((a != b).any() for a, b in zip(before, model.parameters()))
print(f"step OK | loss {loss.item():.3f} (expect near ln(365) = 5.90)")

# 4. Execution check only (random data proves nothing about learning)
xs = torch.randn(16, 3, S, S, device=device)
ys = torch.randint(0, 365, (16,), device=device)
for step in range(1, 101):
    opt.zero_grad(set_to_none=True)
    loss = F.cross_entropy(model(xs), ys)
    loss.backward()
    opt.step()
    if step % 10 == 0:
        print(f"step {step:3d}  loss {loss.item():.4f}")