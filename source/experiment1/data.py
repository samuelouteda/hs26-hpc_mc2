import torch
from pathlib import Path
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

IMG_SIZE = 128  # must match MODEL_CFG["img_size"]


def make_transform():
    # Deterministic: no random augmentation, so equivalence checks are not obscured.
    # Normalization constants are fixed choices (ImageNet values), not estimated from Places365.
    return transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])


def _subset(ds, n, seed, save_path):
    n = min(n, len(ds))
    g = torch.Generator().manual_seed(seed)
    idx = torch.randperm(len(ds), generator=g)[:n]   # nested: smaller n is a prefix of larger n
    torch.save(idx, save_path)                       # reproducibility: record exact indices
    return Subset(ds, idx.tolist())


def build_datasets(root, n_train, n_val, seed, out_dir, synthetic=False, val_only=False):
    tf = make_transform()
    out_dir = Path(out_dir)
    if synthetic:
        # Random images/labels with the real shapes (256x256, 365 classes): execution tests only
        train = datasets.FakeData(n_train, (3, 256, 256), 365, transform=tf, random_offset=0)
        val = datasets.FakeData(n_val, (3, 256, 256), 365, transform=tf, random_offset=10_000_000)
        return train, val
    val_full = datasets.Places365(root, split="val", small=True,
                                  download=False, transform=tf)
    if val_only:
        # Local dev without the train split. Pools may overlap: overfit check ONLY
        train = _subset(val_full, n_train, seed, out_dir / "train_indices.pt")
        val = _subset(val_full, n_val, seed + 1, out_dir / "val_indices.pt")
        return train, val
    
    train_full = datasets.Places365(root, split="train-standard", small=True,
                                    download=False, transform=tf)
    train = _subset(train_full, n_train, seed, out_dir / "train_indices.pt")
    val = _subset(val_full, n_val, seed + 1, out_dir / "val_indices.pt")
    return train, val


def make_loader(ds, batch_size, shuffle, workers, device, seed):
    opts = dict(prefetch_factor=2, persistent_workers=True) if workers > 0 else {}
    return DataLoader(
        ds, batch_size=batch_size, shuffle=shuffle, num_workers=workers,
        pin_memory=(device.type == "cuda"),
        generator=torch.Generator().manual_seed(seed) if shuffle else None,
        **opts,
    )