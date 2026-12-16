"""Exact quadratic / affine setting of Section 5 (Assumption 11, v5).

    R_i(theta) = 1/2 (theta - a_i)^T H_i (theta - a_i)        (R_i^* = 0)
    phi_i(theta) = A_i theta + b_i  in R^p   (p = mC, vectorised predictions)

Everything here is exact linear algebra or exact (optionally noisy) gradient
iterations, so the PG theory of Sections 5-6 can be checked number by number.
"""
from dataclasses import dataclass, field
from typing import List

import numpy as np


@dataclass
class Population:
    H: List[np.ndarray]
    a: List[np.ndarray]
    A: List[np.ndarray]
    b: List[np.ndarray]
    soft: List[np.ndarray] = field(default_factory=list)   # orthonormal bases of S_i
    tau: float = 1.0

    @property
    def K(self):
        return len(self.H)

    @property
    def p(self):
        return self.A[0].shape[0]

    @property
    def dims(self):
        return [h.shape[0] for h in self.H]

    def L(self):
        return np.array([np.linalg.eigvalsh(h)[-1] for h in self.H])

    def mu(self):
        return np.array([np.linalg.eigvalsh(h)[0] for h in self.H])

    def s(self):
        return float(np.min(self.mu() / self.L()))

    # ---- block matrices -------------------------------------------------------
    def blocks(self):
        K, p = self.K, self.p
        H0 = _blockdiag(self.H)
        A = _blockdiag(self.A)
        P = np.kron(np.eye(K) - np.ones((K, K)) / K, np.eye(p))
        return H0, A, P

    def H_F(self, lam):
        """Hessian of F = K * Lt:  H0 + K lam A^T P A  (eq. pg-H)."""
        H0, A, P = self.blocks()
        return H0 + self.K * lam * A.T @ P @ A

    def r_F(self, lam, D=None):
        """lambda_min / lambda_max of D^1/2 H_F D^1/2; D=None -> D* = diag(1/L_i)."""
        if D is None:
            D = np.concatenate([np.full(d, 1.0 / L) for d, L in zip(self.dims, self.L())])
        Dh = np.sqrt(D)
        M = Dh[:, None] * self.H_F(lam) * Dh[None, :]
        ev = np.linalg.eigvalsh(M)
        return ev[0] / ev[-1], ev[-1]

    def pg_exact(self, lam, D=None):
        """Exact PG of Theorem 5 (preconditioned full-gradient FRCO vs per-client solo GD)."""
        r, _ = self.r_F(lam, D)
        s = self.s()
        if s >= 1 - 1e-12:      # solo converges in one step: PG = 0 by convention (Sec. 5.5)
            return 0.0
        return np.log(1 - r) / np.log(1 - s) if r < 1 else np.inf

    # ---- optima -------------------------------------------------------------------
    def theta_F(self, lam):
        """Minimiser of F_lam (unique): H_F Theta = H0 a - K lam A^T P b."""
        H0, A, P = self.blocks()
        a = np.concatenate(self.a)
        bb = np.concatenate(self.b)
        rhs = H0 @ a - self.K * lam * A.T @ P @ bb
        return self.split(np.linalg.solve(self.H_F(lam), rhs))

    def split(self, v):
        out, o = [], 0
        for d in self.dims:
            out.append(v[o:o + d]); o += d
        return out

    def delta_pred2(self):
        c = [A @ a + b for A, a, b in zip(self.A, self.a, self.b)]
        cb = np.mean(c, 0)
        return float(sum(((ci - cb) ** 2).sum() for ci in c))

    # ---- objective pieces -------------------------------------------------------
    def risks(self, Th):
        return np.array([0.5 * (t - a) @ H @ (t - a) for t, a, H in zip(Th, self.a, self.H)])

    def phis(self, Th):
        return [A @ t + b for A, t, b in zip(self.A, Th, self.b)]

    def Lt(self, Th, lam):
        ph = self.phis(Th)
        pb = np.mean(ph, 0)
        return self.risks(Th).mean() + 0.5 * lam * sum(((x - pb) ** 2).sum() for x in ph)

    def grad_Lt(self, Th, lam):
        ph = self.phis(Th)
        pb = np.mean(ph, 0)
        return [H @ (t - a) / self.K + lam * A.T @ (x - pb)
                for H, t, a, A, x in zip(self.H, Th, self.a, self.A, ph)]

    # ---- complementary-uncertainty constants (Definition 3) ------------------------
    def compl_constants(self):
        L = self.L()
        ups, imgs = [], []
        for i in range(self.K):
            U = self.soft[i]
            if U.shape[1] == 0:
                imgs.append(None); continue
            AU = self.A[i] @ U
            ups.append(np.linalg.eigvalsh(AU.T @ AU)[0] / L[i])
            q, _ = np.linalg.qr(AU)
            imgs.append(q if np.linalg.matrix_rank(AU) > 0 else None)
        chi = 0.0
        for i in range(self.K):
            for j in range(self.K):
                if i != j and imgs[i] is not None and imgs[j] is not None:
                    chi = max(chi, np.linalg.svd(imgs[i].T @ imgs[j], compute_uv=False)[0])
        Lam = max(np.linalg.norm(A, 2) ** 2 / Li for A, Li in zip(self.A, L))
        ups = min(ups) if ups else 0.0
        rho = (1 - chi) * (1 - 1 / self.K) * ups
        return dict(upsilon=ups, chi=chi, Lambda=Lam, rho_S=rho, s=self.s(), tau=self.tau)


def _blockdiag(Ms):
    n = sum(M.shape[0] for M in Ms)
    m = sum(M.shape[1] for M in Ms)
    out = np.zeros((n, m))
    r = c = 0
    for M in Ms:
        out[r:r + M.shape[0], c:c + M.shape[1]] = M
        r += M.shape[0]; c += M.shape[1]
    return out


# ----------------------------------------------------------------------- populations
def example_two(s):
    """Example 1 (v5): K=2, H1=diag(1,s), H2=diag(s,1), A_i=I."""
    H = [np.diag([1.0, s]), np.diag([s, 1.0])]
    A = [np.eye(2), np.eye(2)]
    a = [np.array([1.0, -1.0]), np.array([-0.5, 2.0])]
    b = [np.zeros(2), np.zeros(2)]
    soft = [np.array([[0.0], [1.0]]), np.array([[1.0], [0.0]])]
    return Population(H, a, A, b, soft, tau=1.0)


def random_population(K=6, p=12, dims=None, s=1e-2, tau=0.5, n_soft=1,
                      structure="complementary", delta=1.0, L_range=(1.0, 1.0), visibility=1.0,
                      seed=0):
    """Random population with controlled soft-direction structure.

    structure: complementary (images of soft directions on A are orthogonal, chi=0)
               random        (generic soft directions)
               overlapping   (all soft directions map to the same prediction change, chi=1)
               invisible     (soft directions in ker A_i: Prop 3, no gain possible)
               none          (H_i = L_i I: no soft directions; the failure mode of Sec. 5.5)
    delta    : scale of the disagreement of the individually optimal predictions.
    visibility: ||A_i v||^2 / L_i = visibility^2 for soft directions v (upsilon in Def. 3).
    """
    rng = np.random.default_rng(seed)
    dims = dims or [8 + (i % 3) * 2 for i in range(K)]
    c_star = rng.normal(size=p)
    H, A, a, b, soft = [], [], [], [], []
    for i in range(K):
        d = dims[i]
        Li = rng.uniform(*L_range)
        Ai = rng.normal(size=(p, d)) / np.sqrt(p)
        if structure == "none":
            Hi, U = Li * np.eye(d), np.zeros((d, 0))
        else:
            V, _ = np.linalg.qr(rng.normal(size=(d, n_soft)))
            # prescribe the image of the soft directions on A:  A_i V = vis * targets
            if structure == "complementary":       # orthogonal images -> chi = 0
                k0 = (i * n_soft) % p
                targets = np.eye(p)[:, k0:k0 + n_soft]
            elif structure == "overlapping":       # identical images -> chi = 1
                targets = np.eye(p)[:, :n_soft]
            elif structure == "invisible":         # soft directions in ker A_i (Prop 3)
                targets = np.zeros((p, n_soft))
            else:                                  # random: leave A_i untouched
                targets = None
            if targets is not None:
                Ai = Ai @ (np.eye(d) - V @ V.T) + visibility * np.sqrt(Li) * targets @ V.T
            Q, _ = np.linalg.qr(np.concatenate([V, rng.normal(size=(d, d - n_soft))], 1))
            # worst client has exactly s; the others between s and 3s
            si = s if i == 0 else s * rng.uniform(1, 3)
            eig = np.concatenate([np.full(n_soft, si * Li), rng.uniform(tau * Li, Li, d - n_soft)])
            eig[-1] = Li
            Hi, U = Q @ np.diag(eig) @ Q.T, Q[:, :n_soft]
        ai = rng.normal(size=d)
        bi = c_star + delta * rng.normal(size=p) / np.sqrt(p) - Ai @ ai
        H.append(0.5 * (Hi + Hi.T)); A.append(Ai); a.append(ai); b.append(bi); soft.append(U)
    return Population(H, a, A, b, soft, tau=tau)


# ---------------------------------------------------------------------------- bounds
def compl_bounds(c, Gamma, eps_grid=np.linspace(0.02, 0.98, 49)):
    """Theorem 6(a) lower bound on r_F(D*) (maximised over epsilon) and the window
    upper end Gamma_bar_eps of Theorem 6(b) (maximised over admissible epsilon)."""
    s, tau, rho, Lam = c["s"], c["tau"], c["rho_S"], c["Lambda"]
    lb = max(min(s + (1 - e) * Gamma * rho, tau - (1 / e - 1) * Gamma * Lam) / (1 + Gamma * Lam)
             for e in eps_grid)
    adm = [e for e in eps_grid if (1 - e) * rho > s * Lam]
    gbar = max(((tau - s) / (Lam * (1 / e - 1 + s)) for e in adm), default=0.0)
    return lb, gbar


def pg_from_r(r, s):
    return np.log(1 - r) / np.log(1 - s) if 0 < r < 1 else (np.inf if r >= 1 else 0.0)


# ------------------------------------------------------------------------ iterations
def run_precond_gd(pop, lam, T, Th0=None):
    """Theorem 5 iteration Theta <- Theta - omega D* grad F with omega = 1/lambda_max."""
    K = pop.K
    L = pop.L()
    _, lmax = pop.r_F(lam)
    Th = [x.copy() for x in (Th0 or [np.zeros(d) for d in pop.dims])]
    star = pop.theta_F(lam)
    Fs = K * pop.Lt(star, lam)
    errs = [K * pop.Lt(Th, lam) - Fs]
    for _ in range(T):
        g = pop.grad_Lt(Th, lam)                 # grad Lt = grad F / K
        Th = [t - (1 / lmax) * (1 / Li) * K * gi for t, gi, Li in zip(Th, g, L)]
        errs.append(K * pop.Lt(Th, lam) - Fs)
    return np.array(errs)


def run_solo_gd(pop, T, step="1/L", Th0=None):
    """Per-client GD on R_i. step='1/L' (tuned) or a float eta_s (matched)."""
    L = pop.L()
    Th = [x.copy() for x in (Th0 or [np.zeros(d) for d in pop.dims])]
    errs = [pop.risks(Th)]
    for _ in range(T):
        Th = [t - (1 / Li if step == "1/L" else step) * H @ (t - a)
              for t, H, a, Li in zip(Th, pop.H, pop.a, L)]
        errs.append(pop.risks(Th))
    return np.array(errs)


def contraction(errs, tail=0.5, rel_floor=1e-12):
    """Asymptotic per-iteration contraction from the tail of an error sequence
    (points below rel_floor * e_0 are dropped to stay clear of round-off).
    Note: for GD on a quadratic the objective error contracts asymptotically by
    (1 - r)^2, the square of the paper's bound q = 1 - r; the PG ratio
    log q_alg / log q_solo is unaffected because both sides are squared."""
    e = np.asarray(errs, float)
    e = e[: np.argmax(e <= rel_floor * e[0])] if np.any(e <= rel_floor * e[0]) else e
    if len(e) < 4:
        return np.nan
    t0 = int(len(e) * (1 - tail))
    x = np.arange(len(e))[t0:]
    return float(np.exp(np.polyfit(x, np.log(e[t0:]), 1)[0]))


def run_frco_pc(pop, lam, eta, E, T, zeta=0.0, safeguard="none", sigma=0.0, seed=0,
                Th0=None, target="consensus", proj="minibatch", ema_beta=0.9,
                record_steps=False):
    """Algorithms 1 (zeta=0) and 2 in the exact quadratic setting.

    sigma > 0 adds N(0, sigma^2 I / d_i) noise to the risk part u (Assumption 4).
    target = 'consensus' (psi^t = mean phi_i) or 'adversarial' (random psi^t each round,
    Corollary 2).  Returns per-round history.
    """
    rng = np.random.default_rng(seed)
    K, L_R = pop.K, float(pop.L().max())
    Th = [x.copy() for x in (Th0 or [np.zeros(d) for d in pop.dims])]
    ema = [None] * K
    hist = dict(R=[pop.risks(Th)], Lt=[pop.Lt(Th, lam)], Lt_z=[pop.Lt(Th, (1 - zeta) * lam)],
                g2=[], gz2=[], cos=[], step_R=[])
    def boundary_grads():
        gl = pop.grad_Lt(Th, lam)
        gz = pop.grad_Lt(Th, (1 - zeta) * lam)
        hist["g2"].append(sum((g ** 2).sum() for g in gl))
        hist["gz2"].append(sum((g ** 2).sum() for g in gz))
    boundary_grads()
    for t in range(T):
        ph = pop.phis(Th)
        if target == "consensus":
            psi = np.mean(ph, 0)
        else:
            psi = 5 * rng.normal(size=pop.p)
        cs = []
        for i in range(K):
            th = Th[i]
            for e in range(E):
                u = pop.H[i] @ (th - pop.a[i]) / K
                if sigma > 0:
                    u = u + sigma * rng.normal(size=u.shape) / np.sqrt(len(u))
                w = lam * pop.A[i].T @ (pop.A[i] @ th + pop.b[i] - psi)
                uw = u @ w
                cs.append(uw / (np.linalg.norm(u) * np.linalg.norm(w) + 1e-300))
                pu = u
                if proj == "ema" and zeta > 0:
                    ema[i] = u.copy() if ema[i] is None else ema_beta * ema[i] + (1 - ema_beta) * u
                    pu = ema[i]
                a_ = uw
                if zeta > 0 and pu @ pu > 0 and w @ pu < 0:
                    w = w - zeta * (w @ pu) / (pu @ pu) * pu
                    a_ = (1 - zeta) * uw if pu is u else u @ w
                if safeguard != "none":
                    w2 = w @ w
                    if w2 > 0:
                        if safeguard == "gate":
                            al = 1.0 if a_ > 0 else 0.0
                        else:   # lipschitz, the certified rule (eq. alphabar)
                            Le = L_R * eta
                            al = min(1.0, max(0.0, (K - Le) * a_ / (Le * w2)))
                        w = al * w
                th = th - eta * (u + w)
                if record_steps:
                    hist["step_R"].append(0.5 * (th - pop.a[i]) @ pop.H[i] @ (th - pop.a[i]))
            Th[i] = th
        hist["R"].append(pop.risks(Th))
        hist["Lt"].append(pop.Lt(Th, lam))
        hist["Lt_z"].append(pop.Lt(Th, (1 - zeta) * lam))
        hist["cos"].append(np.mean(cs))
        boundary_grads()
    hist["Theta"] = Th
    return {k: np.array(v) if k != "Theta" else v for k, v in hist.items()}


def beta(pop, lam):
    L_R = float(pop.L().max())
    Lphi = max(np.linalg.norm(A, 2) for A in pop.A)
    return L_R / pop.K + lam * Lphi ** 2
