import argparse, csv, json, math, os, platform, time
from pathlib import Path

import torch
import torch.nn.functional as F
import torchvision
from torch.utils.data import Subset

from source.config import MODEL_CFG
from source.experiment1.data import build_datasets, make_loader
from source.experiment1.vit import ViT


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="auto")
    p.add_argument("--data-root", default=os.environ.get("PLACES365_ROOT"))
    p.add_argument("--synthetic", action="store_true", help="random data, execution test only")
    p.add_argument("--overfit", type=int, default=0,
                   help="train AND evaluate on the first N training images (optimization check)")
    p.add_argument("--val-only-local", action="store_true",
                   help="only the val split is available locally (use with --overfit)")
    p.add_argument("--n-train", type=int, default=512)
    p.add_argument("--n-val", type=int, default=256)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--cpu-threads", type=int, default=0, help="0 = PyTorch default")
    p.add_argument("--log-interval", type=int, default=10, help="must be >= 10")
    p.add_argument("--eval-interval", type=int, default=50, help="steps between validations")
    p.add_argument("--output", default="runs/dev")
    return p.parse_args()


@torch.no_grad()
def validate(model, loader, device):
    model.eval()
    totals = torch.zeros(2, device=device)   # loss sum, correct count
    count = 0
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        logits = model(images)
        totals[0] += F.cross_entropy(logits, labels, reduction="sum")
        totals[1] += (logits.argmax(dim=1) == labels).sum()
        count += labels.numel()
    loss, acc = (totals / count).cpu().tolist()   # one host read
    return loss, acc


def main():
    args = parse_args()
    if args.val_only_local and not args.overfit:
        raise SystemExit("--val-only-local is only valid with --overfit (optimization check).")
    assert args.log_interval >= 10, "loss.item() every <10 steps can distort timing"
    if not args.synthetic and not args.data_root:
        raise SystemExit("Set PLACES365_ROOT / --data-root, or use --synthetic.")

    torch.set_float32_matmul_precision("highest")
    if args.cpu_threads > 0:
        torch.set_num_threads(args.cpu_threads)
    torch.manual_seed(args.seed)

    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu")
                          if args.device == "auto" else args.device)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    train_ds, val_ds = build_datasets(args.data_root, args.n_train, args.n_val,
                                      args.seed, out, synthetic=args.synthetic, 
                                      val_only=args.val_only_local)
    if args.overfit > 0:
        train_ds = Subset(train_ds, range(min(args.overfit, len(train_ds))))
        val_ds = train_ds   # same images: measures optimization, NOT generalization
    train_loader = make_loader(train_ds, args.batch_size, True, args.workers, device, args.seed)
    val_loader = make_loader(val_ds, args.batch_size, False, args.workers, device, args.seed)

    model = ViT(**MODEL_CFG).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    torch.save({"model": model.state_dict(), "config": MODEL_CFG}, out / "init.pt")

    info = dict(
        args=vars(args), model_cfg=MODEL_CFG, params=n_params,
        run_type="overfit" if args.overfit else ("synthetic" if args.synthetic else "real"),
        device=str(device),
        device_name=torch.cuda.get_device_name(device) if device.type == "cuda" else platform.processor(),
        cpu_threads=torch.get_num_threads(),
        matmul_precision=torch.get_float32_matmul_precision(),
        torch=torch.__version__, torchvision=torchvision.__version__,
        python=platform.python_version(), train_images=len(train_ds), val_images=len(val_ds),
    )
    (out / "run_info.json").write_text(json.dumps(info, indent=2))
    print(f"device={device} params={n_params} train={len(train_ds)} val={len(val_ds)} "
          f"threads={torch.get_num_threads()}")

    rows = []

    def save_rows():
        with open(out / "metrics.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["kind", "step", "examples", "elapsed_s", "loss", "accuracy"])
            w.writerows(rows)

    running = torch.zeros(2, device=device)   # loss sum, image count since last log
    step, examples = 0, 0
    t0 = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        for images, labels in train_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(images), labels)
            loss.backward()
            opt.step()

            n = labels.numel()
            running[0] += loss.detach() * n
            running[1] += n
            step += 1
            examples += n

            if step % args.log_interval == 0:
                avg = (running[0] / running[1]).item()      # the only sync point
                running.zero_()
                if not math.isfinite(avg):
                    raise RuntimeError(f"non-finite loss at step {step}")
                rows.append(["train", step, examples, time.perf_counter() - t0, avg, ""])
                print(f"epoch {epoch} step {step} train_loss {avg:.4f}")

            if step % args.eval_interval == 0:
                vl, va = validate(model, val_loader, device)
                model.train()
                rows.append(["val", step, examples, time.perf_counter() - t0, vl, va])
                print(f"  val_loss {vl:.4f} val_acc {va:.4f}")
                save_rows()

        torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(),
                    "epoch": epoch, "step": step, "config": MODEL_CFG,
                    "torch_rng": torch.get_rng_state()}, out / "checkpoint.pt")

    vl, va = validate(model, val_loader, device)
    rows.append(["val", step, examples, time.perf_counter() - t0, vl, va])
    print(f"final val_loss {vl:.4f} val_acc {va:.4f}")
    save_rows()


if __name__ == "__main__":
    main()