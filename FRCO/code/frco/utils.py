"""Shared utilities: seeding, flat-gradient helpers, reference-set forward mode."""
import contextlib
import random

import numpy as np
import torch
import torch.nn as nn


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(name: str = "auto") -> torch.device:
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(name)


# ----------------------------------------------------------------------------
# Flat parameter / gradient vectors
# ----------------------------------------------------------------------------
def trainable_params(model: nn.Module):
    return [p for p in model.parameters() if p.requires_grad]


def num_params(model: nn.Module) -> int:
    return sum(p.numel() for p in trainable_params(model))


def flat_params(params) -> torch.Tensor:
    return torch.cat([p.detach().reshape(-1) for p in params])


def flat_grad(loss: torch.Tensor, params) -> torch.Tensor:
    """Gradient of `loss` w.r.t. `params` as one flat vector (zeros for unused params)."""
    grads = torch.autograd.grad(loss, params, allow_unused=True)
    return torch.cat([
        (g if g is not None else torch.zeros_like(p)).reshape(-1)
        for g, p in zip(grads, params)
    ])


@torch.no_grad()
def add_flat_(params, vec: torch.Tensor, alpha: float):
    """params <- params + alpha * vec   (in place, vec is flat)."""
    offset = 0
    for p in params:
        n = p.numel()
        p.add_(vec[offset:offset + n].view_as(p), alpha=alpha)
        offset += n


# ----------------------------------------------------------------------------
# Prediction map phi_i(theta) on the reference set A
# ----------------------------------------------------------------------------
_BN_TYPES = (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.SyncBatchNorm)


@contextlib.contextmanager
def ref_mode(model: nn.Module, bn_mode: str = "batch"):
    """Context in which the model computes its prediction map phi_i(theta) on A.

    The theory treats phi_i as a deterministic function of theta. We therefore
      * always disable dropout,
      * bn_mode="batch": BatchNorm uses the batch statistics of A itself (A is a
        fixed set, so phi is deterministic given theta) while running statistics
        are NOT updated (momentum temporarily set to 0);
      * bn_mode="eval": BatchNorm uses its running statistics.
    The server and the clients use the same mode, so at the start of every round
    the consensus penalty and its gradient are exactly those of Lemma 4 (v5).
    """
    was_training = model.training
    model.eval()
    saved = []
    if bn_mode == "batch":
        for m in model.modules():
            if isinstance(m, _BN_TYPES):
                saved.append((m, m.momentum))
                m.train()
                m.momentum = 0.0
    try:
        yield model
    finally:
        for m, mom in saved:
            m.momentum = mom
        model.train(was_training)


def infinite_loader(loader):
    while True:
        for batch in loader:
            yield batch
