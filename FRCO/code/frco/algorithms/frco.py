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
Safeguard (Algorithm 2, line 8; applied only when zeta = 1, as in the paper):
  certified : THE PAPER'S RULE.  alpha = min{1, alpha*} with
              alpha* = (K - L_R eta) <u, Pi_u(w)> / (L_R eta ||Pi_u(w)||^2)
              (alpha* = inf if Pi_u(w) = 0). Certified by Theorem 9 / Corollary 2 when L_R
              is the true smoothness constant and gradients are exact.
              `L_R: <number>` uses a given constant; `L_R: auto` estimates it per client by
              Hessian power iteration on a minibatch (largest |eigenvalue| of the minibatch
              risk Hessian, times `L_R_safety`, running max over the run). With an estimated
              L_R the rule is the paper's, but the certificate is not guaranteed.
              `lipschitz` is accepted as an alias.
Ablations (NOT the paper's rule):
  gate      : alpha = 1 if <u, Pi_u(w)> > 0 else 0, i.e. the limit L_R -> 0 of the rule
              above. Keeps the on/off pattern but not the scaling; not certified (in the
              quadratic suite it increases client risk under adversarial targets).
  backtrack : largest alpha in {1,1/2,1/4,1/8,0} whose step does not increase the
              minibatch risk beyond that of the solo step (Remark 6(iii)).
"""
import numpy as np
import torch
import torch.nn.functional as F

from ..data import _seed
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
        if self.safeguard == "lipschitz":
            self.safeguard = "certified"
        if self.safeguard not in ("none", "certified", "gate", "backtrack"):
            raise ValueError(f"unknown safeguard {self.safeguard}")
        if self.safeguard != "none" and self.zeta != 1.0:
            raise ValueError("Algorithm 2 applies the safeguard only with zeta = 1 "
                             f"(got zeta={self.zeta}, safeguard={self.safeguard})")
        lr_cfg = c.get("L_R", "auto")
        self.L_R_auto = str(lr_cfg).lower() == "auto"
        self.L_R_i = np.full(self.K, 0.0 if self.L_R_auto else float(lr_cfg))
        self.L_R_every = int(c.get("L_R_every", 1))
        self.L_R_iters = int(c.get("L_R_iters", 5))
        self.L_R_safety = float(c.get("L_R_safety", 2.0))
        self.L_R_track = c.get("L_R_track", "max")        # max (conservative) | last
        self.hv = [None] * self.K
        # ---- step-size rule: the analysis needs eta <= 1/beta, beta = L_R/K + lam L_phi^2
        # (Lemma 3). The risk part is handled like every other method (same nominal lr); the
        # rule bounds the consensus part: eta_i = min(lr, lr_safety / (lam L_phi,i^2)).
        # auto_client: per client (v5, "Fair step sizes"); auto_common: one eta = min_i.
        self.lr_rule = c.get("lr_rule", "auto_client")
        if self.lr_rule not in ("fixed", "auto_client", "auto_common"):
            raise ValueError(f"unknown lr_rule {self.lr_rule}")
        self.lr_safety = float(c.get("lr_safety", 0.5))
        self.beta_every = int(c.get("beta_every", 5))
        self.beta_iters = int(c.get("beta_iters", 5))
        self.beta_ref = int(c.get("beta_ref_samples", 128))
        self.beta_i = np.zeros(self.K)
        self.bv = [None] * self.K
        self.ref_bs = int(c.get("ref_batch_size", 0) or 0)       # 0 = full A
        self.proj_source = c.get("proj_source", "minibatch")     # or "ema"
        self.ema_beta = float(c.get("proj_ema_beta", 0.9))
        self.ema_u = [None] * self.K
        self.comm_pred_alt = 0.0
        if self.safeguard == "certified" and not self.L_R_auto and self.L_R_i[0] <= 0:
            raise ValueError("safeguard=certified needs L_R > 0 or L_R: auto")

    # ---------------------------------------------------------- checkpoint state
    def extra_state(self):
        return dict(ema_u=self.ema_u, comm_pred_alt=self.comm_pred_alt, L_R_i=self.L_R_i, hv=self.hv,
                    beta_i=self.beta_i, bv=self.bv)

    def load_extra_state(self, st):
        self.ema_u = st.get("ema_u", self.ema_u)
        self.comm_pred_alt = st.get("comm_pred_alt", 0.0)
        self.L_R_i = st.get("L_R_i", self.L_R_i)
        self.hv = st.get("hv", self.hv)
        self.beta_i = st.get("beta_i", self.beta_i)
        self.bv = st.get("bv", self.bv)

    # ------------------------------------------------------ beta estimation
    def estimate_beta(self, i, t, psi):
        """Top |eigenvalue| of the Hessian of the consensus term (lam/2)||phi_i - psi||^2, i.e.
        the curvature lam * L_phi^2 that the coupling adds to client i's objective, by
        warm-started power iteration. The penalty is evaluated on `beta_ref_samples` points
        of A and rescaled by m/|S|. The risk curvature is not included: every method,
        including Solo, takes the same nominal step on the risk."""
        model, params = self.models[i], self.params[i]
        gen = torch.Generator().manual_seed(_seed(self.cfg["seed"], i, t, 88))
        n = min(self.beta_ref, self.m)
        idx = torch.randperm(self.m, generator=gen)[:n].to(self.device)
        with ref_mode(model, "batch"):
            diff = model(self.ref[idx]) - psi[idx]
            obj = 0.5 * self.lam * self.penalty_scale() * (self.m / n) * (diff ** 2).sum()
            g = torch.autograd.grad(obj, params, create_graph=True)
            gf = torch.cat([q.reshape(-1) for q in g])
            v = self.bv[i]
            if v is None:
                v = torch.randn(gf.shape, generator=gen).to(gf.device)
            v = v / (v.norm() + 1e-12)
            ev = 0.0
            for k in range(self.beta_iters):
                last = k == self.beta_iters - 1
                hv = torch.cat([q.reshape(-1) for q in
                                torch.autograd.grad(gf @ v, params, retain_graph=not last)])
                ev = float(v @ hv)
                v = hv / (hv.norm() + 1e-12)
        self.bv[i] = v.detach()
        self.count(i, n * (self.beta_iters + 1), 2 * n * self.beta_iters)
        self.beta_i[i] = max(self.beta_i[i], abs(ev))                     # running max
        return abs(ev)

    def update_steps(self, t, psi, clients):
        if self.lr_rule == "fixed" or self.lam <= 0:
            return
        if not (t == 1 or t % self.beta_every == 0 or (self.beta_i[clients] == 0).any()):
            return
        with torch.enable_grad():
            for i in clients:
                est = self.estimate_beta(i, t, psi)
                self.stat(i, beta_estimate=est)
        # eta <= lr_safety / (lam L_phi^2). For zeta in (0,1) Thm 7's (1-zeta)/beta_zeta has the
        # same consensus part, (1-zeta)/((1-zeta) lam L_phi^2), so no zeta factor is needed.
        ok = self.beta_i > 0
        bound = np.where(ok, self.lr_safety / np.maximum(self.beta_i, 1e-12), self.lr)
        if self.lr_rule == "auto_common":
            bound[:] = bound[ok].min() if ok.any() else self.lr
        self.lr_i = np.minimum(self.lr, bound)

    # ------------------------------------------------------ L_R estimation
    def estimate_L_R(self, i, t):
        """Largest |eigenvalue| of the minibatch Hessian of R_i (CE + wd/2 ||theta||^2) by
        power iteration with Hessian-vector products, warm-started across rounds."""
        model, params = self.models[i], self.params[i]
        gen = torch.Generator().manual_seed(_seed(self.cfg["seed"], i, t, 77))
        x, y = self.batch(i, gen)
        with ref_mode(model, "batch"):                 # no dropout, no BN running-stat update
            loss = F.cross_entropy(model(x), y)
            g = torch.autograd.grad(loss, params, create_graph=True)
            gflat = torch.cat([q.reshape(-1) for q in g])
            v = self.hv[i]
            if v is None:
                v = torch.randn(gflat.shape, generator=gen).to(gflat.device)
            v = v / (v.norm() + 1e-12)
            ev = 0.0
            for k in range(self.L_R_iters):
                hv = flat_grad(gflat @ v, params) if k == self.L_R_iters - 1 else \
                    torch.cat([q.reshape(-1) for q in torch.autograd.grad(gflat @ v, params,
                                                                         retain_graph=True)])
                ev = float(v @ hv)
                v = hv / (hv.norm() + 1e-12)
        self.hv[i] = v.detach()
        self.count(i, len(x) * (self.L_R_iters + 1), 2 * len(x) * self.L_R_iters)
        est = self.L_R_safety * (abs(ev) + self.wd)
        self.L_R_i[i] = max(self.L_R_i[i], est) if self.L_R_track == "max" else est
        return est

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
        add_flat_(self.params[i], direction, -self.lr_i[i])
        with ref_mode(self.models[i], "batch"):   # no running-stat updates
            val = F.cross_entropy(self.models[i](x), y).item()
        self.count(i, len(x), 0)
        add_flat_(self.params[i], direction, self.lr_i[i])
        return val

    def _alpha(self, i, x, y, u, w, a):
        # a = <u, w> after surgery, computed analytically by the caller so that the
        # exact zero <u, Pi_u(w)> = [<u,w>]_+ = 0 in conflict is not lost to round-off
        w2 = (w @ w).item()
        if w2 == 0.0:
            return 1.0
        if self.safeguard == "certified":              # Algorithm 2, line 8
            Le = self.L_R_i[i] * self.lr_i[i]
            if Le <= 0:
                return 1.0
            if self.K - Le <= 0:                        # eta > K / L_R: no certified bonus
                self.stat(i, safeguard_infeasible=1.0)
                return 0.0
            a_star = (self.K - Le) * a / (Le * w2)
            return float(min(1.0, max(0.0, a_star)))
        if self.safeguard == "gate":                   # ablation: L_R -> 0 limit
            return 1.0 if a > 0 else 0.0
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
        self.update_steps(t, psi, A)
        for i in A:
            if self.safeguard == "certified" and self.L_R_auto and \
                    (self.L_R_i[i] == 0 or t % self.L_R_every == 0):
                with torch.enable_grad():
                    est = self.estimate_L_R(i, t)
                self.stat(i, L_R_estimate=est)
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
                          removed=removed, w_over_u=wn / (un + 1e-12),
                          alpha_lt1=float(alpha < 1.0), L_R=float(self.L_R_i[i]),
                          lr_i=float(self.lr_i[i]), beta_i=float(self.beta_i[i]))


class FRCOPC(FRCO):
    name = "frco_pc"
