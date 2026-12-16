"""FRCO (Algorithm 1, v5) and FRCO-PC(zeta) (Algorithm 2, v5).

One engine implements both, because FRCO-PC(0) *is* FRCO: d_0(u, w) = u + w.

Round t
  upload   : client i sends theta_i^t (v5); the server evaluates phi_i(theta_i^t) on A.
             (`upload: predictions` gives the FRCO-P accounting; iterates are identical.)
  server   : psi^t = (1/K) sum_i phi_i(theta_i^t)          (exact minimiser, Lemma 1)
  client i : E steps  theta <- theta - eta * d,  with
               u = (1/K) grad_theta CE(minibatch)            (risk part)
               w = lambda J_i(theta)^T (phi_i(theta) - psi^t) (consensus part, on A)
               FRCO    : d = u + w
               FRCO-PC : if <w,u> < 0:  w <- w - zeta <w,u>/||u||^2 u   (one-sided surgery)
                         if safeguard:  w <- alpha w                   (eq. alphabar)
                         d = u + w
Safeguard modes (only used if `safeguard != none`; the paper defines it for zeta=1):
  lipschitz : alpha = min{1, alpha*},  alpha* = (K - L_R eta) <u,w> / (L_R eta ||w||^2)
              -- the certified rule of Theorem 9; needs `L_R`.
  gate      : alpha = 1 if <u,w> > 0 else 0   (limit L_R -> 0 of the rule above;
              Remark 6(ii): "the certified algorithm gates the consensus").
  backtrack : largest alpha in {1,1/2,1/4,1/8,0} whose step does not increase the
              minibatch risk beyond that of the solo step (Remark 6(iii)).
"""
import torch
import torch.nn.functional as F

from ..utils import add_flat_, flat_grad, ref_mode
from .base import FLAlgorithm


def zeta_project(u, w, zeta, pu=None):
    """One-sided zeta-projection of the consensus part (eq. dzeta, v5).

    Returns (w', a) with d_zeta(u, w) = u + w' and a = <u, w'>. `pu` is the vector
    defining the projection (defaults to u; an EMA of u for proj_source=ema).
    With pu = u, a is computed analytically: a = <u,w> if <u,w> >= 0 else
    (1 - zeta) <u,w>   (Lemma 5(iii)), so that a = 0 exactly in conflict at zeta=1.
    """
    uw = float(u @ w)
    if zeta <= 0:
        return w, uw
    pu = u if pu is None else pu
    wpu, pu2 = float(w @ pu), float(pu @ pu)
    if pu2 > 0 and wpu < 0:
        w = w - (zeta * wpu / pu2) * pu
        a = (1 - zeta) * uw if pu is u else float(u @ w)
        return w, a
    return w, uw


class FRCO(FLAlgorithm):
    name = "frco"
    uses_consensus = True

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        c = self.cfg
        self.safeguard = c.get("safeguard", "none") if self.name == "frco_pc" else "none"
        if self.name == "frco":
            self.zeta = 0.0
        self.L_R = float(c.get("L_R", 0.0) or 0.0)
        self.ref_bs = int(c.get("ref_batch_size", 0) or 0)       # 0 = full A
        self.proj_source = c.get("proj_source", "minibatch")     # or "ema"
        self.ema_beta = float(c.get("proj_ema_beta", 0.9))
        self.ema_u = [None] * self.K
        self.comm_pred_alt = 0.0
        if self.safeguard == "lipschitz" and self.L_R <= 0:
            raise ValueError("safeguard=lipschitz needs L_R > 0")

    # ---------------------------------------------------------- checkpoint state
    def extra_state(self):
        return dict(ema_u=self.ema_u, comm_pred_alt=self.comm_pred_alt)

    def load_extra_state(self, st):
        self.ema_u = st.get("ema_u", self.ema_u)
        self.comm_pred_alt = st.get("comm_pred_alt", 0.0)

    # ------------------------------------------------------- consensus w
    def consensus_direction(self, i, psi, gen):
        if self.ref_bs and self.ref_bs < self.m:
            idx = torch.randperm(self.m, generator=gen)[: self.ref_bs].to(self.device)
            phi = self.phi(i, self.ref[idx])
            diff = phi - psi[idx]
            scale = self.m / self.ref_bs   # unbiased for the full-A penalty
            self.count(i, len(idx), len(idx))
        else:
            diff = self.phi(i) - psi
            scale = 1.0
            self.count(i, self.m, self.m)
        pen = 0.5 * self.lam * self.penalty_scale() * scale * (diff ** 2).sum()
        return flat_grad(pen, self.params[i])

    # --------------------------------------------------------- safeguard
    @torch.no_grad()
    def _trial_risk(self, i, x, y, direction):
        add_flat_(self.params[i], direction, -self.lr)
        with ref_mode(self.models[i], "batch"):   # no running-stat updates
            val = F.cross_entropy(self.models[i](x), y).item()
        self.count(i, len(x), 0)
        add_flat_(self.params[i], direction, self.lr)
        return val

    def _alpha(self, i, x, y, u, w, a):
        # a = <u, w> after surgery, computed analytically by the caller so that the
        # exact zero <u, Pi_u(w)> = [<u,w>]_+ = 0 in conflict is not lost to round-off
        w2 = (w @ w).item()
        if w2 == 0.0:
            return 1.0
        if self.safeguard == "gate":
            return 1.0 if a > 0 else 0.0
        if self.safeguard == "lipschitz":
            Le = self.L_R * self.lr
            a_star = (self.K - Le) * a / (Le * w2)
            return float(min(1.0, max(0.0, a_star)))
        if self.safeguard == "backtrack":
            ref = self._trial_risk(i, x, y, u)
            for al in (1.0, 0.5, 0.25, 0.125):
                if self._trial_risk(i, x, y, u + al * w) <= ref + 1e-12:
                    return al
            return 0.0
        return 1.0

    # ------------------------------------------------------------- round
    def round(self, t):
        A = self.active
        with torch.no_grad():                                # server step (exact minimiser)
            psi = torch.stack([self.upload(i, self.phi(i)) for i in A]).mean(0)
        if self.cfg.get("upload", "params") == "params":     # server evaluates phi_i on A
            self.server_gflops += sum(2 * self.macs[i] * self.m for i in A) / 1e9
        else:
            for i in A:
                self.count(i, self.m, 0)
        mC = self.m * self.C
        if self.cfg.get("upload", "params") == "params":     # Alg. 1 (v5): theta_i up
            self.comm(up_floats=sum(self.d[i] for i in A), down_floats=len(A) * mC)
        else:                                                # FRCO-P: predictions up
            self.comm(up_floats=len(A) * mC, down_floats=len(A) * mC)
        self.comm_pred_alt += 4.0 * 2 * len(A) * mC          # FRCO-P accounting (same iterates)
        gen_ref = torch.Generator().manual_seed(self.cfg["seed"] * 7919 + t)
        for i in A:
            gen = self.client_gen(i, t)
            for _ in range(self.E):
                x, y = self.batch(i, gen)
                u, ce, _ = self.risk_direction(i, x, y)
                w = self.consensus_direction(i, psi, gen_ref)
                un, wn = u.norm().item(), w.norm().item()
                uw = (u @ w).item()
                # ----- one-sided conflict surgery (FRCO-PC; identity for zeta = 0) -----
                pu = None
                if self.zeta > 0 and self.proj_source == "ema":
                    if self.ema_u[i] is None:
                        self.ema_u[i] = u.clone()
                    else:
                        self.ema_u[i].mul_(self.ema_beta).add_(u, alpha=1 - self.ema_beta)
                    pu = self.ema_u[i]
                w_new, a = zeta_project(u, w, self.zeta, pu)
                removed = (w - w_new).norm().item()
                w = w_new
                alpha = 1.0
                if self.safeguard != "none":
                    alpha = self._alpha(i, x, y, u, w, a)
                    w = alpha * w
                d = u + w
                self.step(i, d)
                self.stat(i, ce=ce, cos=uw / (un * wn + 1e-12), conflict=float(uw < 0),
                          u_norm=un, w_norm=wn, d_norm=d.norm().item(), alpha=alpha,
                          removed=removed, w_over_u=wn / (un + 1e-12))


class FRCOPC(FRCO):
    name = "frco_pc"
