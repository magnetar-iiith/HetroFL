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


# ------------------------------------------------------------------ safeguard (Alg. 2, line 8)
class _Stub:
    """Minimal object exposing what FRCO._alpha needs."""
    def __init__(self, K, lr, L_R, safeguard="certified"):
        import numpy as np
        self.K, self.lr, self.safeguard = K, lr, safeguard
        self.lr_i = np.full(1, lr)
        self.L_R_i = np.full(1, L_R)

    def stat(self, i, **kw):
        pass


def test_certified_alpha_is_min_one_alpha_star():
    """alpha = min{1, alpha*}, alpha* = (K - L_R eta) <u, Pi(w)> / (L_R eta ||Pi(w)||^2)."""
    from frco.algorithms.frco import FRCO, zeta_project
    g = torch.Generator().manual_seed(1)
    K, lr, L_R = 10, 0.3, 4.0
    st = _Stub(K, lr, L_R)
    seen_lt1 = seen_one = seen_zero = False
    for _ in range(300):
        u = torch.randn(15, generator=g, dtype=torch.float64)
        w = torch.randn(15, generator=g, dtype=torch.float64) * float(torch.rand(1, generator=g) * 3)
        w2, a = zeta_project(u, w, 1.0)
        al = FRCO._alpha(st, 0, None, None, u, w2, a)
        if float(w2 @ w2) == 0:
            assert al == 1.0
            continue
        a_star = (K - L_R * lr) * float(u @ w2) / (L_R * lr * float(w2 @ w2))
        assert abs(al - min(1.0, max(0.0, a_star))) < 1e-9
        seen_lt1 |= 0 < al < 1; seen_one |= al == 1.0; seen_zero |= al == 0.0
    assert seen_lt1 and seen_one and seen_zero      # all three regimes exercised


def test_certified_alpha_gives_no_harm_step():
    """Thm 9(a): with alpha in [0, alpha_bar] the step decreases a quadratic risk at least
    as much as the certified solo step (exact gradients)."""
    from frco.algorithms.frco import FRCO, zeta_project
    g = torch.Generator().manual_seed(2)
    K, lr = 5, 0.5
    for _ in range(200):
        Q = torch.randn(8, 8, generator=g, dtype=torch.float64)
        H = Q @ Q.T + 0.1 * torch.eye(8, dtype=torch.float64)
        L = float(torch.linalg.eigvalsh(H)[-1])
        theta = torch.randn(8, generator=g, dtype=torch.float64)
        R = lambda th: 0.5 * th @ H @ th                     # noqa: E731
        u = (H @ theta) / K
        w = torch.randn(8, generator=g, dtype=torch.float64) * 5
        w2, a = zeta_project(u, w, 1.0)
        eta = min(lr, K / L)
        st = _Stub(K, eta, L)
        al = FRCO._alpha(st, 0, None, None, u, w2, a)
        eta_s = eta / K
        solo_cert = R(theta) - eta_s * (1 - L * eta_s / 2) * float((H @ theta) @ (H @ theta))
        assert float(R(theta - eta * (u + al * w2))) <= float(solo_cert) + 1e-9


def test_safeguard_requires_zeta_one(tmp_path):
    with pytest.raises(ValueError):
        _final_params(_tiny_cfg("frco_pc", zeta=0.5, safeguard="certified"), tmp_path)


def test_power_iteration_matches_exact_hessian():
    """estimate_L_R's power iteration returns the top |eigenvalue| of the minibatch Hessian."""
    import torch.nn as nn
    import torch.nn.functional as F
    from frco.utils import flat_grad
    torch.manual_seed(0)
    net = nn.Sequential(nn.Linear(4, 3), nn.Tanh(), nn.Linear(3, 3))
    x, y = torch.randn(32, 4), torch.randint(0, 3, (32,))
    params = list(net.parameters())
    shapes = [p.shape for p in params]
    n = sum(p.numel() for p in params)

    def loss_of(vec):
        out, o, ps = x, 0, []
        for s in shapes:
            k = int(torch.tensor(s).prod())
            ps.append(vec[o:o + k].view(s)); o += k
        h = torch.tanh(x @ ps[0].T + ps[1])
        return F.cross_entropy(h @ ps[2].T + ps[3], y)
    flat = torch.cat([p.detach().reshape(-1) for p in params])
    Hm = torch.autograd.functional.hessian(loss_of, flat)
    exact = float(torch.linalg.eigvalsh(Hm).abs().max())
    g = torch.autograd.grad(F.cross_entropy(net(x), y), params, create_graph=True)
    gf = torch.cat([q.reshape(-1) for q in g])
    v = torch.randn(n); v = v / v.norm()
    for _ in range(200):
        hv = torch.cat([q.reshape(-1) for q in torch.autograd.grad(gf @ v, params, retain_graph=True)])
        ev = float(v @ hv); v = hv / hv.norm()
    assert abs(abs(ev) - exact) / exact < 1e-3


def test_certified_run_logs_L_R(tmp_path):
    cfg = _tiny_cfg("frco_pc", zeta=1.0, safeguard="certified", num_rounds=2)
    _final_params(cfg, tmp_path)
    import glob, json
    rows = [json.loads(l) for f in glob.glob(str(tmp_path / "*" / "steps.jsonl")) for l in open(f)]
    assert rows and all(r["L_R"] > 0 for r in rows)
    assert any("L_R_estimate" in r for r in rows)


def test_auto_step_rule_caps_eta(tmp_path):
    """lr_rule auto_client: eta_i = min(lr, lr_safety/beta_i) and is logged per client."""
    import glob, json
    cfg = _tiny_cfg("frco", num_rounds=2, lr=5.0, beta_every=1, **{"lambda": 0.05})
    _final_params(cfg, tmp_path)
    rows = [json.loads(l) for f in glob.glob(str(tmp_path / "*" / "steps.jsonl")) for l in open(f)]
    assert rows
    for r in rows:
        assert r["beta_i"] > 0
        assert abs(r["lr_i"] - min(5.0, 0.5 / r["beta_i"])) < 1e-9 * max(1.0, r["lr_i"])
