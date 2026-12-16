"""Baselines for model-heterogeneous federated learning.

Family                     | method      | what is shared                      | reference
---------------------------|-------------|-------------------------------------|---------------------------------
none                       | local_only  | nothing (solo baseline for PG)      |
parameter averaging        | tier_fedavg | params within an architecture group | McMahan et al. 2017 (per group)
                           | fml         | a small shared "meme" model + DML   | Shen et al. 2020
public-data logits         | feddf       | params (group FedAvg) + ensemble KD | Lin et al., NeurIPS 2020
                           | fedmd       | logits on public data (digest/revisit) | Li & Wang 2019
                           | dsfl        | soft labels + entropy-reduction agg.| Itahara et al., IEEE TMC 2021
                           | ktpfl       | personalised soft labels (coeff. matrix) | Zhang et al., NeurIPS 2021
public-data representations| fedhenn     | representation kernels (CKA-type)   | Makhija et al., ICML 2022
class statistics (no public data) | fd   | per-class mean logits               | Jeong et al. 2018
                           | fedproto    | per-class feature prototypes        | Tan et al., AAAI 2022
                           | fedgh       | prototypes -> shared global header  | Yi et al., ACM MM 2023
                           | fedtgp      | trainable global prototypes         | Zhang et al., AAAI 2024

Simplifications are stated in each docstring. Every method uses the matched local step of
base.py (risk direction (1/K)(grad + wd theta), step eta); public-data distillation uses a
separate Adam optimiser (`distill_*`).
"""
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..data import _seed
from ..models import count_macs, get_model
from ..utils import flat_grad, flat_params, trainable_params, add_flat_
from .base import FLAlgorithm


def _groups(tiers, clients):
    g = defaultdict(list)
    for i in clients:
        g[tiers[i]].append(i)
    return g


def _avg_states(states, weights):
    w = np.asarray(weights, float) / np.sum(weights)
    out = {}
    for k, v in states[0].items():
        out[k] = sum(float(wj) * s[k].float() for wj, s in zip(w, states)).to(v.dtype) \
            if v.dtype.is_floating_point else v.clone()
    return out


class _PublicMixin:
    """Helpers for methods that use the public/reference set A."""

    def public_subset(self, t):
        n = int(self.cfg.get("public_per_round", 0) or 0)
        if n <= 0 or n >= self.m:
            return None
        g = torch.Generator().manual_seed(_seed(self.cfg["seed"], t, 31))
        return torch.randperm(self.m, generator=g)[:n].to(self.device)

    def dcfg(self):
        c = self.cfg
        return dict(steps=int(c.get("distill_steps", 20)), lr=float(c.get("distill_lr", 1e-3)),
                    bs=int(c.get("distill_batch_size", 128)))


# =============================================================================== solo
class LocalOnly(FLAlgorithm):
    """Solo baseline: no communication. The reference point of every PG."""
    name = "local_only"

    def round(self, t):
        for i in self.active:
            self.local_train(i, t)


# ======================================================================== tier FedAvg
class TierFedAvg(FLAlgorithm):
    """FedAvg inside each architecture group (clients of a group share one model)."""
    name = "tier_fedavg"

    def round(self, t):
        for i in self.active:
            self.local_train(i, t)
        for tier, idx in _groups(self.tiers, self.active).items():
            st = _avg_states([self.upload_state(j, self.models[j].state_dict()) for j in idx],
                             self.n_i[idx])
            for j in idx:
                self.models[j].load_state_dict(st)
                self.mom_buf[j] = None
            self.comm(up_floats=sum(self.d[j] for j in idx), down_floats=sum(self.d[j] for j in idx))


# =============================================================================== FML
class FML(FLAlgorithm):
    """Federated Mutual Learning (Shen et al., 2020).

    Each client keeps its private heterogeneous model and a copy of a small shared "meme"
    model (`fml_meme_arch`, identical initialisation). Local steps use deep mutual learning:
      private: CE + alpha * KL(meme || private),   meme: CE + beta * KL(private || meme).
    The meme models are FedAvg'ed every round. The private models are evaluated."""
    name = "fml"

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        c = self.cfg
        self.alpha_ml = float(c.get("fml_alpha", 0.5))
        self.beta_ml = float(c.get("fml_beta", 0.5))
        torch.manual_seed(_seed(c["seed"], 999))
        meme = get_model(c.get("fml_meme_arch", "cnn_s"), self.C, c.get("cifar_stem", True),
                         c.get("feature_dim", 0)).to(self.device)
        self.memes = [meme]
        for _ in range(self.K - 1):
            m2 = get_model(c.get("fml_meme_arch", "cnn_s"), self.C, c.get("cifar_stem", True),
                           c.get("feature_dim", 0)).to(self.device)
            m2.load_state_dict(meme.state_dict())
            self.memes.append(m2)
        self.meme_params = [trainable_params(m) for m in self.memes]
        self.meme_d = sum(p.numel() for p in self.meme_params[0])
        self.meme_macs = count_macs(meme)

    def round(self, t):
        T = 1.0
        for i in self.active:
            gen = self.client_gen(i, t)
            meme = self.memes[i]
            for _ in range(self.E):
                x, y = self.batch(i, gen)
                meme.train()
                mo = meme(x)
                with torch.no_grad():
                    mt = F.softmax(mo.detach() / T, 1)
                pri_logits = {}

                def extra(logits, feats, yy):
                    pri_logits["v"] = logits.detach()
                    return self.alpha_ml * F.kl_div(F.log_softmax(logits / T, 1), mt, reduction="batchmean")
                u, ce, reg = self.risk_direction(i, x, y, extra)
                self.step(i, u)
                pt = F.softmax(pri_logits["v"] / T, 1)
                ml = F.cross_entropy(mo, y) + self.beta_ml * F.kl_div(F.log_softmax(mo / T, 1), pt,
                                                                      reduction="batchmean")
                g = flat_grad(ml, self.meme_params[i])
                if self.wd > 0:
                    g = g + self.wd * flat_params(self.meme_params[i])
                add_flat_(self.meme_params[i], g / self.K, -self.lr)
                self.extra_gflops[i] += 2 * self.meme_macs * 3 * len(x) / 1e9
                self.stat(i, ce=ce, reg=reg, meme_loss=ml.item())
        st = _avg_states([self.upload_state(j, self.memes[j].state_dict()) for j in self.active],
                         self.n_i[self.active])
        for j in self.active:
            self.memes[j].load_state_dict(st)
        self.comm(up_floats=len(self.active) * self.meme_d, down_floats=len(self.active) * self.meme_d)

    def extra_state(self):
        return dict(memes=[m.state_dict() for m in self.memes])

    def load_extra_state(self, s):
        for m, st in zip(self.memes, s["memes"]):
            m.load_state_dict(st)


# ============================================================================== FedDF
class FedDF(_PublicMixin, FLAlgorithm):
    """FedDF (Lin et al., 2020). group_avg: FedAvg per architecture group, then ensemble
    distillation of each fused model on A towards the average of all clients' logits.
    client_kd: no averaging; every client distils itself (previous codebase)."""
    name = "feddf"

    def round(self, t):
        A = self.active
        for i in A:
            self.local_train(i, t)
        T = float(self.cfg.get("temperature", 3.0))
        idx = self.public_subset(t)
        n = self.m if idx is None else len(idx)
        logits = torch.stack([self.upload(i, self.ref_outputs(i, idx)) for i in A]).mean(0)
        teacher = F.softmax(logits / T, 1)
        lut = torch.full((self.m,), -1, dtype=torch.long, device=self.device)
        lut[idx if idx is not None else torch.arange(self.m, device=self.device)] = torch.arange(n, device=self.device)
        tf = lambda q: teacher[lut[q]]   # noqa: E731
        d = self.dcfg()
        if self.cfg.get("feddf_mode", "group_avg") == "client_kd":
            for i in A:
                self.distill(i, t, tf, d["steps"], d["lr"], d["bs"], "kl", T, idx)
            self.comm(up_floats=len(A) * n * self.C, down_floats=len(A) * n * self.C)
            return
        for tier, g in _groups(self.tiers, A).items():
            st = _avg_states([self.upload_state(j, self.models[j].state_dict()) for j in g], self.n_i[g])
            self.models[g[0]].load_state_dict(st)
            self.distill(g[0], t, tf, d["steps"], d["lr"], d["bs"], "kl", T, idx, server=True)
            fs = self.models[g[0]].state_dict()
            for j in g[1:]:
                self.models[j].load_state_dict(fs)
            for j in g:
                self.mom_buf[j] = None
            self.comm(up_floats=sum(self.d[j] for j in g), down_floats=sum(self.d[j] for j in g))


# ============================================================================== FedMD
class FedMD(_PublicMixin, FLAlgorithm):
    """FedMD (Li & Wang, 2019): communicate: logits on a public subset; aggregate: mean;
    digest: fit the consensus logits on the public subset (L1 loss, as in the paper);
    revisit: local training. The labelled public pre-training stage is omitted because A is
    unlabelled here (the same for every method)."""
    name = "fedmd"

    def round(self, t):
        A = self.active
        idx = self.public_subset(t)
        n = self.m if idx is None else len(idx)
        cons = torch.stack([self.upload(i, self.ref_outputs(i, idx)) for i in A]).mean(0)
        lut = torch.full((self.m,), -1, dtype=torch.long, device=self.device)
        lut[idx if idx is not None else torch.arange(self.m, device=self.device)] = torch.arange(n, device=self.device)
        d = self.dcfg()
        for i in A:
            self.distill(i, t, lambda q: cons[lut[q]], d["steps"], d["lr"], d["bs"],
                         self.cfg.get("fedmd_loss", "l1"), 1.0, idx)
            self.local_train(i, t)
        self.comm(up_floats=len(A) * n * self.C, down_floats=len(A) * n * self.C)


# =============================================================================== DS-FL
class DSFL(_PublicMixin, FLAlgorithm):
    """DS-FL (Itahara et al., 2021): local training; soft labels on open data; entropy-
    reduction aggregation (ERA: mean softmax sharpened with temperature `era_temperature`);
    distillation on open data with soft cross-entropy."""
    name = "dsfl"

    def round(self, t):
        A = self.active
        for i in A:
            self.local_train(i, t)
        idx = self.public_subset(t)
        n = self.m if idx is None else len(idx)
        probs = torch.stack([self.upload(i, F.softmax(self.ref_outputs(i, idx), 1)) for i in A]).mean(0)
        Te = float(self.cfg.get("era_temperature", 0.1))
        target = F.softmax(torch.log(probs.clamp_min(1e-8)) / Te, 1)
        lut = torch.full((self.m,), -1, dtype=torch.long, device=self.device)
        lut[idx if idx is not None else torch.arange(self.m, device=self.device)] = torch.arange(n, device=self.device)
        d = self.dcfg()
        for i in A:
            self.distill(i, t, lambda q: target[lut[q]], d["steps"], d["lr"], d["bs"], "ce_soft", 1.0, idx)
        self.comm(up_floats=len(A) * n * self.C, down_floats=len(A) * n * self.C)


# ============================================================================== KT-pFL
class KTpFL(_PublicMixin, FLAlgorithm):
    """KT-pFL (Zhang et al., 2021), simplified coefficient update.

    Personalised soft targets s_i = sum_j c_ij p_j on public data, with a knowledge
    coefficient matrix c (rows on the simplex, c_i = softmax(beta_i)). The original updates c
    with the gradient of the clients' post-distillation losses; here the server updates c by
    `ktpfl_steps` Adam steps on  sum_i KL(p_i || s_i) + rho ||c_i - 1/K||^2  (teachers whose
    predictions are close to client i's get more weight), which keeps the personalised-
    consensus structure at a fraction of the cost."""
    name = "ktpfl"

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.beta = torch.zeros(self.K, self.K, device=self.device)

    def round(self, t):
        A = self.active
        for i in A:
            self.local_train(i, t)
        T = float(self.cfg.get("temperature", 3.0))
        idx = self.public_subset(t)
        n = self.m if idx is None else len(idx)
        P = torch.stack([F.softmax(self.upload(i, self.ref_outputs(i, idx)) / T, 1) for i in A])
        Ai = torch.tensor(A, device=self.device)
        beta = self.beta[Ai][:, Ai].clone().requires_grad_(True)
        opt = torch.optim.Adam([beta], lr=float(self.cfg.get("ktpfl_lr", 0.05)))
        rho = float(self.cfg.get("ktpfl_rho", 0.1))
        for _ in range(int(self.cfg.get("ktpfl_steps", 50))):
            c = F.softmax(beta, 1)
            S = torch.einsum("ij,jnc->inc", c, P)
            loss = (P * (torch.log(P.clamp_min(1e-8)) - torch.log(S.clamp_min(1e-8)))).sum(2).mean() \
                + rho * ((c - 1.0 / len(A)) ** 2).sum()
            opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            self.beta[Ai[:, None], Ai[None, :]] = beta.detach()
            c = F.softmax(beta.detach(), 1)
            S = torch.einsum("ij,jnc->inc", c, P)
        lut = torch.full((self.m,), -1, dtype=torch.long, device=self.device)
        lut[idx if idx is not None else torch.arange(self.m, device=self.device)] = torch.arange(n, device=self.device)
        d = self.dcfg()
        for a_, i in enumerate(A):
            self.distill(i, t, lambda q, a_=a_: S[a_][lut[q]], d["steps"], d["lr"], d["bs"], "kl", T, idx)
            self.stat(i, self_weight=float(c[a_, a_]))
        self.comm(up_floats=len(A) * n * self.C, down_floats=len(A) * n * self.C)

    def extra_state(self):
        return dict(beta=self.beta)

    def load_extra_state(self, s):
        self.beta = s["beta"]


# ============================================================================= FedHeNN
def _norm_kernel(f):
    """Centered, Frobenius-normalised linear kernel (the matrix whose inner products give
    linear CKA)."""
    Kx = f @ f.T
    n = Kx.shape[0]
    H = torch.eye(n, device=f.device) - 1.0 / n
    Kc = H @ Kx @ H
    return Kc / (Kc.norm() + 1e-8)


class FedHeNN(_PublicMixin, FLAlgorithm):
    """FedHeNN (Makhija et al., 2022): CE + henn_weight * ||K_i(X_t) - Kbar||_F^2, where K_i
    is the normalised centred kernel of client i's representations on a random public batch
    X_t (`henn_samples`) chosen each round, and Kbar the average over clients (so the
    regulariser is 2 - 2 * mean CKA). The paper's increasing weight schedule is replaced by
    a constant weight."""
    name = "fedhenn"

    def round(self, t):
        A = self.active
        ns = int(self.cfg.get("henn_samples", 256))
        g = torch.Generator().manual_seed(_seed(self.cfg["seed"], t, 41))
        idx = torch.randperm(self.m, generator=g)[:ns].to(self.device)
        X = self.ref[idx]
        Ks = []
        for i in A:
            _, f = self.ref_outputs(i, idx, features=True)
            Ks.append(self.upload(i, _norm_kernel(f)))
        Kbar = torch.stack(Ks).mean(0)
        wgt = float(self.cfg.get("henn_weight", 1.0))
        for i in A:
            model = self.models[i]

            def extra(logits, feats, y, model=model, i=i):
                fX = model.features(X)
                self.count(i, len(X), len(X))
                return wgt * ((_norm_kernel(fX) - Kbar) ** 2).sum()
            self.local_train(i, t, extra=extra)
        self.comm(up_floats=len(A) * ns * ns, down_floats=len(A) * ns * ns)


# ================================================================================== FD
class FD(FLAlgorithm):
    """Federated Distillation (Jeong et al., 2018): clients share per-class mean logits;
    each client regularises its logits towards the global per-class logits of the *other*
    clients:  CE + fd_weight * MSE(logits, G_{-i}[y])."""
    name = "fd"

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.sum = torch.zeros(self.K, self.C, self.C, device=self.device)
        self.cnt = torch.zeros(self.K, self.C, device=self.device)

    @torch.no_grad()
    def _local_class_logits(self, i):
        m = self.models[i]
        m.eval()
        s = torch.zeros(self.C, self.C, device=self.device)
        n = torch.zeros(self.C, device=self.device)
        for x, y in self.fed.eval_batches(i):
            x, y = x.to(self.device), y.to(self.device)
            s.index_add_(0, y, m(x))
            n += torch.bincount(y, minlength=self.C).float()
            self.count(i, len(x), 0)
        return s, n

    def round(self, t):
        A = self.active
        wgt = float(self.cfg.get("fd_weight", 1.0))
        tot_s, tot_n = self.sum.sum(0), self.cnt.sum(0)
        for i in A:
            os_, on = tot_s - self.sum[i], tot_n - self.cnt[i]
            G = os_ / on.clamp_min(1)[:, None]
            have = on > 0
            extra = None
            if have.any():
                def extra(logits, feats, y, G=G, have=have):
                    sel = have[y]
                    return wgt * F.mse_loss(logits[sel], G[y[sel]]) if sel.any() else None
            self.local_train(i, t, extra=extra)
        for i in A:
            s, n = self._local_class_logits(i)
            self.sum[i], self.cnt[i] = self.upload(i, s), n
        self.comm(up_floats=len(A) * self.C * (self.C + 1), down_floats=len(A) * self.C * (self.C + 1))

    def extra_state(self):
        return dict(sum=self.sum, cnt=self.cnt)

    def load_extra_state(self, s):
        self.sum, self.cnt = s["sum"], s["cnt"]


# ============================================================================ prototypes
class _ProtoMixin:
    @torch.no_grad()
    def local_protos(self, i):
        m = self.models[i]
        m.eval()
        s = torch.zeros(self.C, m.feat_dim, device=self.device)
        n = torch.zeros(self.C, device=self.device)
        for x, y in self.fed.eval_batches(i):
            x, y = x.to(self.device), y.to(self.device)
            s.index_add_(0, y, m.features(x))
            n += torch.bincount(y, minlength=self.C).float()
            self.count(i, len(x), 0)
        return s / n.clamp_min(1)[:, None], n

    def proto_key(self, i):
        return "all" if len({m.feat_dim for m in self.models}) == 1 else self.tiers[i]


class FedProto(_ProtoMixin, FLAlgorithm):
    """FedProto (Tan et al., 2022): CE + proto_weight * MSE(feature, global_proto[y]).
    Global prototypes are count-weighted class means over all clients when the feature width
    is common (`feature_dim > 0`, faithful), and per architecture tier otherwise."""
    name = "fedproto"

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.gp = {}

    def round(self, t):
        A = self.active
        pw = float(self.cfg.get("proto_weight", 1.0))
        for i in A:
            gp = self.gp.get(self.proto_key(i))
            extra = None
            if gp is not None:
                protos, mask = gp

                def extra(logits, feats, y, protos=protos, mask=mask):
                    sel = mask[y]
                    return pw * F.mse_loss(feats[sel], protos[y[sel]]) if sel.any() else None
            self.local_train(i, t, extra=extra)
        acc = {}
        for i in A:
            p, n = self.local_protos(i)
            p = self.upload(i, p)
            k = self.proto_key(i)
            s, c = acc.get(k, (0, 0))
            acc[k] = (s + p * n[:, None], c + n)
            self.comm(up_floats=int((n > 0).sum()) * p.shape[1], down_floats=self.C * p.shape[1])
        for k, (s, c) in acc.items():
            self.gp[k] = (s / c.clamp_min(1)[:, None], c > 0)

    def extra_state(self):
        return dict(gp=self.gp)

    def load_extra_state(self, s):
        self.gp = s["gp"]


class FedGH(_ProtoMixin, FLAlgorithm):
    """FedGH (Yi et al., 2023): heterogeneous extractors + a homogeneous global header. After
    local training clients upload class prototypes; the server trains the global header
    (Linear(feature_dim, C)) on (prototype, class) pairs with CE and sends it back, replacing
    the clients' heads. Requires `feature_dim > 0`."""
    name = "fedgh"
    needs_common_features = True

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        torch.manual_seed(_seed(self.cfg["seed"], 55))
        self.header = nn.Linear(self.models[0].feat_dim, self.C).to(self.device)

    def round(self, t):
        A = self.active
        for i in A:
            self.local_train(i, t)
        X, Y = [], []
        for i in A:
            p, n = self.local_protos(i)
            p = self.upload(i, p)
            have = n > 0
            X.append(p[have]); Y.append(torch.arange(self.C, device=self.device)[have])
            self.comm(up_floats=int(have.sum()) * p.shape[1])
        X, Y = torch.cat(X), torch.cat(Y)
        opt = torch.optim.SGD(self.header.parameters(), lr=float(self.cfg.get("gh_lr", 0.01)))
        for _ in range(int(self.cfg.get("gh_steps", 50))):
            loss = F.cross_entropy(self.header(X), Y)
            opt.zero_grad(); loss.backward(); opt.step()
        for i in A:
            self.models[i].head.load_state_dict(self.header.state_dict())
            self.mom_buf[i] = None
            self.comm(down_floats=sum(p.numel() for p in self.header.parameters()))

    def extra_state(self):
        return dict(header=self.header.state_dict())

    def load_extra_state(self, s):
        self.header.load_state_dict(s["header"])


class FedTGP(_ProtoMixin, FLAlgorithm):
    """FedTGP (Zhang et al., 2024): trainable global prototypes P = MLP(Embedding(C)) on the
    server, trained on the clients' prototypes with an adaptive-margin contrastive loss
    (logits -||p - P_k||^2, margin added to the true-class distance; margin = min distance
    between class centres, capped at `tgp_margin_cap`). Clients: CE + tgp_weight *
    MSE(feature, P_y). Requires `feature_dim > 0`."""
    name = "fedtgp"
    needs_common_features = True

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        fd = self.models[0].feat_dim
        torch.manual_seed(_seed(self.cfg["seed"], 66))
        self.emb = nn.Embedding(self.C, fd).to(self.device)
        self.mlp = nn.Sequential(nn.Linear(fd, fd), nn.ReLU(), nn.Linear(fd, fd)).to(self.device)
        self.P = None

    def _protos(self):
        return self.mlp(self.emb.weight)

    def round(self, t):
        A = self.active
        w = float(self.cfg.get("tgp_weight", 1.0))
        for i in A:
            extra = None
            if self.P is not None:
                P = self.P

                def extra(logits, feats, y, P=P):
                    return w * F.mse_loss(feats, P[y])
            self.local_train(i, t, extra=extra)
        X, Y = [], []
        for i in A:
            p, n = self.local_protos(i)
            p = self.upload(i, p)
            have = n > 0
            X.append(p[have]); Y.append(torch.arange(self.C, device=self.device)[have])
            self.comm(up_floats=int(have.sum()) * p.shape[1], down_floats=self.C * p.shape[1])
        X, Y = torch.cat(X), torch.cat(Y)
        with torch.no_grad():
            cen = torch.stack([X[Y == c].mean(0) if (Y == c).any() else torch.full_like(X[0], float("nan"))
                               for c in range(self.C)])
            ok = ~torch.isnan(cen[:, 0])
            dc = torch.cdist(cen[ok], cen[ok])
            dc = dc + torch.eye(len(dc), device=self.device) * 1e9
            margin = min(float(dc.min()) if len(dc) > 1 else 0.0, float(self.cfg.get("tgp_margin_cap", 100.0)))
        params = list(self.emb.parameters()) + list(self.mlp.parameters())
        opt = torch.optim.SGD(params, lr=float(self.cfg.get("tgp_lr", 0.1)))
        for _ in range(int(self.cfg.get("tgp_steps", 100))):
            P = self._protos()
            dist = torch.cdist(X, P) ** 2
            dist = dist + margin * F.one_hot(Y, self.C)
            loss = F.cross_entropy(-dist, Y)
            opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            self.P = self._protos().detach()

    def extra_state(self):
        return dict(emb=self.emb.state_dict(), mlp=self.mlp.state_dict(), P=self.P)

    def load_extra_state(self, s):
        self.emb.load_state_dict(s["emb"]); self.mlp.load_state_dict(s["mlp"]); self.P = s["P"]
