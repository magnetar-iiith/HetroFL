"""Datasets as tensors (optionally resident on the GPU), non-IID partitions, the
reference set A, and deterministic minibatch sampling.

Determinism. Every minibatch of client i in round t is drawn from a generator seeded
by (seed, i, t), and the augmentation (random crop + flip) uses the same generator.
Consequences:
  * all methods see exactly the same minibatch sequence (common random numbers), which
    lowers the variance of PG comparisons;
  * a run resumed from a checkpoint continues with exactly the batches it would have
    seen (up to cuDNN non-determinism);
  * minibatches are i.i.d. draws, as in Assumption 4.
"""
from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import torch

_NORM = {
    "CIFAR10": ((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
    "CIFAR100": ((0.5071, 0.4865, 0.4409), (0.2673, 0.2564, 0.2762)),
    "FAKE": ((0.5, 0.5, 0.5), (0.25, 0.25, 0.25)),
}


def _seed(*parts):
    h = 1469598103934665603
    for p in parts:
        h = ((h ^ int(p)) * 1099511628211) % (2 ** 61 - 1)
    return h


def _fake(n, seed, C=10):
    g = torch.Generator().manual_seed(1234)
    templates = (torch.rand(C, 3, 32, 32, generator=g) * 255)
    g2 = torch.Generator().manual_seed(seed)
    y = torch.randint(0, C, (n,), generator=g2)
    x = (templates[y] + torch.randn(n, 3, 32, 32, generator=g2) * 60).clamp(0, 255)
    return x.to(torch.uint8), y


def _load_raw(name, root, train):
    """uint8 images [N,3,32,32] and int64 labels."""
    if name == "FAKE":
        return _fake(6000 if train else 2000, 1 if train else 2)
    import torchvision
    cls = {"CIFAR10": torchvision.datasets.CIFAR10,
           "CIFAR100": torchvision.datasets.CIFAR100}[name]
    ds = cls(root, train=train, download=True)
    x = torch.from_numpy(np.asarray(ds.data)).permute(0, 3, 1, 2).contiguous()
    return x, torch.as_tensor(ds.targets, dtype=torch.long)


@dataclass
class FederatedData:
    train_x: torch.Tensor            # uint8 [N,3,32,32]
    train_y: torch.Tensor            # long  [N]  (labels of Byzantine 'flip' clients are remapped)
    client_idx: List[torch.Tensor]   # indices into train_x
    client_eval_idx: List[torch.Tensor]
    client_class_props: np.ndarray   # [K, C]
    test_x: torch.Tensor
    test_y: torch.Tensor
    ref_x: torch.Tensor              # normalised float [m,3,32,32]; labels never used
    num_classes: int
    mean: torch.Tensor
    std: torch.Tensor
    augment: bool = True
    label_map: Optional[List[Optional[torch.Tensor]]] = None   # per-client label flip

    # ------------------------------------------------------------------ helpers
    def norm(self, x_u8):
        return (x_u8.float() / 255.0 - self.mean) / self.std

    def n(self, i):
        return len(self.client_idx[i])

    def batch(self, i, gen, B):
        """One i.i.d. minibatch of client i (with augmentation) from generator `gen`."""
        idx_all = self.client_idx[i]
        n = len(idx_all)
        sel = idx_all[torch.randperm(n, generator=gen)[: min(B, n)]]
        x = self.train_x[sel.to(self.train_x.device)]
        y = self.train_y[sel.to(self.train_y.device)]
        if self.label_map is not None and self.label_map[i] is not None:
            y = self.label_map[i].to(y.device)[y]
        if self.augment:
            x = _augment(x, gen)
        return self.norm(x), y

    def eval_batches(self, i, bs=512):
        idx = self.client_eval_idx[i]
        for s in range(0, len(idx), bs):
            sel = idx[s:s + bs].to(self.train_x.device)
            y = self.train_y[sel]
            if self.label_map is not None and self.label_map[i] is not None:
                y = self.label_map[i].to(y.device)[y]
            yield self.norm(self.train_x[sel]), y

    def test_batches(self, bs=1000):
        for s in range(0, len(self.test_y), bs):
            yield self.norm(self.test_x[s:s + bs]), self.test_y[s:s + bs]

    def to(self, device):
        for k in ["train_x", "train_y", "test_x", "test_y", "ref_x", "mean", "std"]:
            setattr(self, k, getattr(self, k).to(device))
        return self


def _augment(x, gen, pad=4):
    """Random crop with zero padding + horizontal flip, batched, driven by `gen`."""
    B, C, H, W = x.shape
    dev = x.device
    ox = torch.randint(0, 2 * pad + 1, (B,), generator=gen).to(dev)
    oy = torch.randint(0, 2 * pad + 1, (B,), generator=gen).to(dev)
    flip = (torch.rand(B, generator=gen) < 0.5).to(dev)
    xp = torch.nn.functional.pad(x, (pad, pad, pad, pad))
    ar = torch.arange(H, device=dev)
    rows = (oy[:, None] + ar[None, :])                    # [B,H]
    cols = (ox[:, None] + ar[None, :])                    # [B,W]
    cols = torch.where(flip[:, None], cols.flip(1), cols)
    b = torch.arange(B, device=dev)[:, None, None]
    out = xp.permute(0, 2, 3, 1)[b, rows[:, :, None], cols[:, None, :]]   # [B,H,W,C]
    return out.permute(0, 3, 1, 2).contiguous()


# ---------------------------------------------------------------------------- partitions
def dirichlet_partition(targets, K, alpha, rng, min_samples=20, max_tries=100):
    targets = np.asarray(targets)
    C, n = int(targets.max()) + 1, len(targets)
    for _ in range(max_tries):
        idx = [[] for _ in range(K)]
        for k in range(C):
            idx_k = np.where(targets == k)[0]
            rng.shuffle(idx_k)
            p = rng.dirichlet(np.full(K, alpha))
            p = np.array([pj * (len(ij) < n / K) for pj, ij in zip(p, idx)])
            p = p / p.sum()
            cuts = (np.cumsum(p) * len(idx_k)).astype(int)[:-1]
            for j, part in enumerate(np.split(idx_k, cuts)):
                idx[j].extend(part.tolist())
        if min(len(i) for i in idx) >= min_samples:
            break
    return [np.array(i) for i in idx]


def shard_partition(targets, K, shards_per_client, rng):
    """Pathological split (McMahan et al., 2017): sort by label, cut into K*s shards."""
    order = np.argsort(np.asarray(targets), kind="stable")
    shards = np.array_split(order, K * shards_per_client)
    perm = rng.permutation(len(shards))
    return [np.concatenate([shards[s] for s in perm[i::K]]) for i in range(K)]


# ---------------------------------------------------------------------------------- build
def build_federated_data(cfg, device="cpu") -> FederatedData:
    name, K = cfg["dataset"], cfg["num_clients"]
    root = cfg.get("data_root", "./data_cache")
    rng = np.random.default_rng(cfg["seed"])
    tx, ty = _load_raw(name, root, True)
    sx, sy = _load_raw(name, root, False)
    C = int(ty.max()) + 1
    mean = torch.tensor(_NORM[name][0]).view(1, 3, 1, 1)
    std = torch.tensor(_NORM[name][1]).view(1, 3, 1, 1)
    norm = lambda u8: (u8.float() / 255.0 - mean) / std  # noqa: E731

    # ---- reference set A -----------------------------------------------------------
    m, src = cfg["m"], cfg.get("ref_source", "train_holdout")
    perm = rng.permutation(len(ty))
    pool = perm
    if src == "train_holdout":                 # unlabeled in-distribution public pool
        ref_x, pool = norm(tx[perm[:m]]), perm[m:]
    elif src == "test":                        # legacy; removed from the test set
        tp = rng.permutation(len(sy))
        ref_x = norm(sx[tp[:m]])
        sx, sy = sx[tp[m:]], sy[tp[m:]]
    elif src in ("CIFAR10", "CIFAR100"):       # out-of-distribution public data
        ox, _ = _load_raw(src, root, True)
        ref_x = norm(ox[rng.permutation(len(ox))[:m]])
    elif src == "noise":                       # data-free: Gaussian images in input space
        g = torch.Generator().manual_seed(cfg["seed"])
        ref_x = torch.randn(m, 3, 32, 32, generator=g)
    else:
        raise ValueError(f"unknown ref_source {src}")

    # ---- partition ------------------------------------------------------------------
    pt = ty[torch.as_tensor(pool)].numpy()
    part = cfg.get("partition", "dirichlet")
    if part == "dirichlet":
        parts = dirichlet_partition(pt, K, cfg["alpha"], rng, cfg.get("min_samples", 20))
    elif part == "shards":
        parts = shard_partition(pt, K, cfg.get("shards_per_client", 2), rng)
    elif part == "iid":
        parts = np.array_split(rng.permutation(len(pt)), K)
    else:
        raise ValueError(part)
    n_eval = cfg.get("n_eval_local", 512)
    cidx, eidx, props = [], [], np.zeros((K, C))
    for j, p in enumerate(parts):
        idx = pool[p]
        cidx.append(torch.as_tensor(idx, dtype=torch.long))
        ev = idx if len(idx) <= n_eval else rng.choice(idx, n_eval, replace=False)
        eidx.append(torch.as_tensor(ev, dtype=torch.long))
        props[j] = np.bincount(ty[torch.as_tensor(idx)].numpy(), minlength=C) / len(idx)

    fd = FederatedData(tx, ty, cidx, eidx, props, sx, sy, ref_x, C, mean, std,
                       augment=cfg.get("augment", True))
    return fd.to(device) if cfg.get("data_on_device", True) else fd
