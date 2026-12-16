"""Unit tests:  python -m pytest -q tests/"""
import copy
import os
import sys

import pytest
import torch
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from frco.algorithms.frco import zeta_project  # noqa: E402


@pytest.mark.parametrize("zeta", [0.0, 0.3, 0.7, 0.99])
def test_lemma5_gradient_related(zeta):
    """Lemma 5 (v5): with h = u + (1-zeta) w and d = d_zeta(u, w):
    (i) <d,h> >= ||h||^2, (ii) <d,h> >= (1-zeta)||d||^2,
    (iii) <d,u> = ||u||^2 + [<w,u>]_+ + (1-zeta)[<w,u>]_-."""
    g = torch.Generator().manual_seed(0)
    for _ in range(500):
        u = torch.randn(20, generator=g, dtype=torch.float64)
        w = torch.randn(20, generator=g, dtype=torch.float64) * 3
        w2, a = zeta_project(u, w, zeta)
        d, h = u + w2, u + (1 - zeta) * w
        uw = float(u @ w)
        assert float(d @ h) >= float(h @ h) - 1e-9
        assert float(d @ h) >= (1 - zeta) * float(d @ d) - 1e-9
        rhs = float(u @ u) + max(uw, 0) + (1 - zeta) * min(uw, 0)
        assert abs(float(d @ u) - rhs) < 1e-9
        assert abs(a - float(u @ w2)) < 1e-9


def test_full_projection_is_orthogonal_and_one_sided():
    u = torch.tensor([1.0, 0.0], dtype=torch.float64)
    w_conf = torch.tensor([-2.0, 1.0], dtype=torch.float64)
    w2, a = zeta_project(u, w_conf, 1.0)
    assert torch.allclose(w2, torch.tensor([0.0, 1.0], dtype=torch.float64)) and a == 0.0
    w_al = torch.tensor([2.0, 1.0], dtype=torch.float64)
    w3, a3 = zeta_project(u, w_al, 1.0)
    assert torch.equal(w3, w_al) and a3 == 2.0


def _tiny_cfg(algo, **kw):
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(here, "configs", "default.yaml")) as f:
        cfg = yaml.safe_load(f)
    cfg.update(dict(algo=algo, dataset="FAKE", tiers="small", num_rounds=2, m=32,
                    n_eval_local=32, num_workers=0, batch_size=16, E=2, test_every=2,
                    track_grad_norm=False, save_every=1000, device="cpu"))
    cfg.update(kw)
    return cfg


def _final_params(cfg, tmp_path):
    from frco.algorithms import get_algorithm
    from frco.data import build_federated_data
    from frco.logger import RunLogger
    from frco.models import assign_tiers, get_model
    from frco.utils import flat_params, set_seed
    set_seed(cfg["seed"])
    fed = build_federated_data(cfg, "cpu")
    tiers = assign_tiers(cfg["num_clients"], cfg["tiers"])
    set_seed(cfg["seed"])
    models = [get_model(t, fed.num_classes, feature_dim=cfg.get("feature_dim", 0)) for t in tiers]
    set_seed(cfg["seed"] + 1)
    rd = str(tmp_path / (cfg["algo"] + str(cfg.get("lambda")) + str(cfg.get("zeta"))))
    algo = get_algorithm(cfg["algo"], models, fed, cfg, tiers, torch.device("cpu"), rd,
                         RunLogger(rd, cfg, fsync=False))
    algo.run()
    return [flat_params(p) for p in algo.params]


def test_frco_pc_zeta0_equals_frco(tmp_path):
    a = _final_params(_tiny_cfg("frco"), tmp_path)
    b = _final_params(_tiny_cfg("frco_pc", zeta=0.0, safeguard="none"), tmp_path)
    for x, y in zip(a, b):
        assert torch.allclose(x, y, atol=1e-6)


def test_lambda0_equals_local_only(tmp_path):
    a = _final_params(_tiny_cfg("local_only"), tmp_path)
    b = _final_params(_tiny_cfg("frco", **{"lambda": 0.0}), tmp_path)
    for x, y in zip(a, b):
        assert torch.allclose(x, y, atol=1e-6)


def test_augmentation_is_deterministic():
    from frco.data import _augment
    x = torch.randint(0, 255, (8, 3, 32, 32), dtype=torch.uint8)
    a = _augment(x, torch.Generator().manual_seed(3))
    b = _augment(x, torch.Generator().manual_seed(3))
    assert torch.equal(a, b) and a.shape == x.shape


@pytest.mark.parametrize("algo", ["tier_fedavg", "fml", "feddf", "fedmd", "dsfl", "ktpfl",
                                  "fedhenn", "fd", "fedproto", "fedgh", "fedtgp"])
def test_baselines_run(algo, tmp_path):
    cfg = _tiny_cfg(algo, num_rounds=1, feature_dim=16, distill_steps=2, henn_samples=16,
                    gh_steps=2, tgp_steps=2, ktpfl_steps=2)
    ps = _final_params(cfg, tmp_path)
    assert all(torch.isfinite(p).all() for p in ps)
