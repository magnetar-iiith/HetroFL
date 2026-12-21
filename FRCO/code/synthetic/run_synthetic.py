"""Exact checks of the PG theory and of the zeta trade-off in the quadratic setting.

    python -m synthetic.run_synthetic            # ~2-4 min on a laptop CPU
    python -m synthetic.run_synthetic --quick

Outputs synthetic/out/{results.json, summary.md, fig_*.png}.

  E1  Example 1: exact / closed-form / measured PG and the Thm 6(c) lower bound
  E2  PG as a function of the total coupling Gamma = K lambda for five soft-direction
      structures (complementary, random, overlapping, invisible, none) + Thm 6 bounds
  E3  dependence on K at fixed lambda vs fixed Gamma (Sec. 5.5 (ii))
  E4  zeta sweep for Algorithm 2: endpoints (Thm 7c), rate vs FRCO at lambda(1-zeta),
      joint and client-wise PG vs solo at the matched step, price of consensus
  E5  certified no-harm under adversarial targets (Thm 9, Cor 2) and Prop 5(a)
  E6  stochastic gradients: projection-bias floor (Prop 4) vs step size
"""
import argparse
import json
import os

import numpy as np

from synthetic.quadratic import (beta, compl_bounds, contraction, example_two, pg_from_r,
                                 random_population, run_frco_pc, run_precond_gd, run_solo_gd)

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (
    "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
GRAY = "#8a8a8a"


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
                         "axes.edgecolor": "#999999", "xtick.color": "#666666",
                         "ytick.color": "#666666", "font.size": 9, "legend.frameon": False,
                         "lines.linewidth": 1.8})
    return plt


# ============================================================================ E1
def e1_example():
    rows = []
    for s in [1e-1, 3e-2, 1e-2, 3e-3, 1e-3]:
        pop = example_two(s)
        r, _ = pop.r_F(1.0)
        closed = (3 + s - np.sqrt(5 - 2 * s + s * s)) / (3 + s + np.sqrt(5 - 2 * s + s * s))
        q = contraction(run_precond_gd(pop, 1.0, 400))
        qs = contraction(run_solo_gd(pop, int(40 / s)).sum(1))
        G0 = (1 - s) / 2                                   # Gamma_0 = (tau - s)/(2 Lambda)
        pg_g0 = pop.pg_exact(G0 / 2)
        lb = 2 / 3 * (1 + (1 - s) / (8 * s))
        rows.append(dict(s=s, r_F=r, r_F_closed_form=closed, PG_exact=pop.pg_exact(1.0),
                         PG_measured=np.log(q) / np.log(qs), PG_exact_at_Gamma0=pg_g0,
                         PG_lower_bound_Thm6c=lb if lb >= 1 else None,
                         bound_holds=bool(lb < 1 or pg_g0 >= lb - 1e-9)))
    return rows


# ============================================================================ E2
STRUCTS = [("complementary", BLUE), ("random", AQUA), ("overlapping", ORANGE),
           ("invisible", RED), ("none", GRAY)]


def e2_gamma(seeds, quick):
    Gammas = np.logspace(-3, 2, 16 if quick else 31)
    res = {}
    for st, _ in STRUCTS:
        pgs, lbs, gbars, consts = [], [], [], []
        for sd in seeds:
            pop = random_population(K=6, p=12, s=1e-2, tau=0.5, structure=st, seed=sd,
                                    L_range=(1.0, 4.0))
            c = pop.compl_constants()
            consts.append(c)
            row, lrow = [], []
            for G in Gammas:
                row.append(pop.pg_exact(G / pop.K))
                if st != "none":
                    lb, gbar = compl_bounds(c, G)
                    lrow.append(pg_from_r(lb, c["s"]) if lb > 0 else 0.0)
            pgs.append(row)
            if st != "none":
                lbs.append(lrow)
                gbars.append(compl_bounds(c, 1.0)[1])
        res[st] = dict(PG=np.array(pgs), LB=np.array(lbs) if lbs else None,
                       Gamma_bar=gbars, consts=consts)
    # measured check at three Gammas (complementary, seed 0)
    pop = random_population(K=6, p=12, s=1e-2, tau=0.5, structure="complementary", seed=seeds[0],
                            L_range=(1.0, 4.0))
    meas = []
    for G in [0.01, 0.1, 1.0]:
        r, _ = pop.r_F(G / pop.K)
        q = contraction(run_precond_gd(pop, G / pop.K, int(min(20000, 40 / r))))
        # worst solo client contraction (step 1/L_i): per-client tails
        es = run_solo_gd(pop, 6000)
        qsw = max(contraction(es[:, i]) for i in range(pop.K))
        meas.append(dict(Gamma=G, PG_exact=pop.pg_exact(G / pop.K),
                         PG_measured=np.log(q) / np.log(qsw)))
    return Gammas, res, meas


def plot_e2(Gammas, res, path):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for st, col in STRUCTS:
        P = res[st]["PG"]
        if st == "none":       # s = 1: solo converges in one step, PG = 0 for every Gamma
            ax.plot([], [], color=col, label="none (PG = 0, off-scale)")
            continue
        m = np.exp(np.log(np.maximum(P, 1e-6)).mean(0))
        ax.plot(Gammas, m, color=col, label=st)
        ax.fill_between(Gammas, P.min(0), P.max(0), color=col, alpha=0.12, lw=0)
    LB = res["complementary"]["LB"]
    ax.plot(Gammas, np.median(LB, 0), color=BLUE, ls=":", lw=1.4,
            label="Thm 6(a) lower bound (complementary)")
    gb = np.median(res["complementary"]["Gamma_bar"])
    if gb > 0:
        ax.axvline(gb, color=BLUE, ls="--", lw=0.9)
        ax.text(gb * 1.08, 0.13, "certified window\nends (Thm 6b)", color="#333333", fontsize=8)
    ax.axhline(1, color="#333333", ls=":", lw=0.8)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_ylim(0.1, None)
    ax.set_xlabel("total coupling Γ = Kλ")
    ax.set_ylabel("exact PG (Thm 5, D = D*)")
    ax.set_title("Exact PG vs coupling for five soft-direction structures\n"
                 "(K=6, s=0.01; geometric mean and range over seeds)", fontsize=9, loc="left")
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


# ============================================================================ E3
def e3_K(seeds):
    Ks = [2, 4, 8, 16, 24]
    lam_fixed, Gamma_fixed = 0.5, 0.5
    out = {"K": Ks, "fixed_lambda": [], "fixed_Gamma": []}
    for K in Ks:
        a, b = [], []
        for sd in seeds:
            pop = random_population(K=K, p=max(12, K), s=1e-2, tau=0.5,
                                    structure="complementary", seed=sd)
            a.append(pop.pg_exact(lam_fixed)); b.append(pop.pg_exact(Gamma_fixed / K))
        out["fixed_lambda"].append(a); out["fixed_Gamma"].append(b)
    out["lam_fixed"], out["Gamma_fixed"] = lam_fixed, Gamma_fixed
    return out


def plot_e3(r, path):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(5.8, 3.6))
    for key, col, lab in [("fixed_Gamma", BLUE, f"fixed Γ = Kλ = {r['Gamma_fixed']}"),
                          ("fixed_lambda", ORANGE, f"fixed λ = {r['lam_fixed']}")]:
        P = np.array(r[key])
        ax.plot(r["K"], np.median(P, 1), "o-", color=col, label=lab)
        ax.fill_between(r["K"], P.min(1), P.max(1), color=col, alpha=0.12, lw=0)
    ax.axhline(1, color="#333333", ls=":", lw=0.8)
    ax.set_yscale("log"); ax.set_xlabel("number of clients K"); ax.set_ylabel("exact PG")
    ax.set_title("Scaling λ ∝ 1/K keeps the gain (Sec. 5.5)", fontsize=9, loc="left")
    ax.legend(fontsize=8, loc="center right")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


# ============================================================================ E4
ZETAS = [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]


def _rounds_to(err, target):
    hit = np.where(err <= target)[0]
    return hit[0] if len(hit) else np.inf


def e4_zeta(seeds, E, T):
    out = []
    for sd in seeds:
        pop = random_population(K=6, p=12, s=1e-2, tau=0.5, structure="complementary",
                                seed=sd, delta=1.0)
        K = pop.K
        lam = 0.1 / K                                     # Gamma = 0.1, inside the window
        eta = 0.5 / beta(pop, lam)
        Th0 = [np.zeros(d) for d in pop.dims]
        # solo at the matched effective step eta/K, E steps per round
        solo = run_solo_gd(pop, T * E, step=eta / K, Th0=Th0)[::E]
        q_solo_worst = max(contraction(solo[:, i]) for i in range(K))
        solo_t = run_solo_gd(pop, T * E, step="1/L", Th0=Th0)[::E]       # tuned: 1/L_i
        q_solo_tuned = max(contraction(solo_t[:, i]) for i in range(K))
        d2 = pop.delta_pred2()
        variants = [("PC", z, "none") for z in ZETAS] + [("PC", 1.0, "gate"), ("PC", 1.0, "certified")] \
            + [("PC_thm_step", z, "none") for z in ZETAS[1:-1]] \
            + [("FRCO_matched", z, "none") for z in ZETAS[:-1]] \
            + [("FRCO_matched_own_step", z, "none") for z in ZETAS[1:-1]]
        for kind, z, sg in variants:
            if kind.startswith("PC"):
                # PC_thm_step: eta <= (1-zeta)/beta_zeta, the condition of Theorem 7
                et = eta if kind == "PC" else min(eta, 0.5 * (1 - z) / beta(pop, (1 - z) * lam))
                h = run_frco_pc(pop, lam, et, E, T, zeta=z, safeguard=sg, Th0=Th0)
                lam_end = (1 - z) * lam if sg == "none" else 0.0
            else:
                et = eta if kind == "FRCO_matched" else 0.5 / beta(pop, (1 - z) * lam)
                h = run_frco_pc(pop, (1 - z) * lam, et, E, T, zeta=0.0, Th0=Th0)
                lam_end = (1 - z) * lam
            star = pop.theta_F(lam_end) if lam_end > 0 else [a.copy() for a in pop.a]
            dist = np.sqrt(sum(((x - y) ** 2).sum() for x, y in zip(h["Theta"], star)))
            Lz_star = pop.Lt(star, lam_end)
            # joint objective of the endpoint (Lt with lambda_end) along the run
            Lz = h["Lt_z"] if kind.startswith("PC") else h["Lt"]
            if kind == "PC" and sg != "none":
                Lz = h["R"].mean(1)                     # endpoint objective = solo risks
            err = np.maximum(Lz - Lz_star, 1e-300)
            q = contraction(err)
            R = h["R"]
            pgis = {}
            for rho in (0.25, 0.05):
                Ta = [_rounds_to(R[:, i], rho * R[0, i]) for i in range(K)]
                Ts = [_rounds_to(solo[:, i], rho * solo[0, i]) for i in range(K)]
                pgis[rho] = [ts / ta if np.isfinite(ta) and ta > 0 and np.isfinite(ts) else
                             (np.inf if np.isfinite(ta) else 0.0) for ts, ta in zip(Ts, Ta)]
            pgi = pgis[0.05]
            out.append(dict(seed=sd, E=E, kind=kind, zeta=z, safeguard=sg, lam=lam,
                            dist_to_predicted_endpoint=dist,
                            q_round=q, PG_joint=np.log(q) / np.log(q_solo_worst),
                            PG_joint_vs_tuned_solo=np.log(q) / np.log(q_solo_tuned),
                            eta_over_beta=et * beta(pop, lam),
                            PGi_median=float(np.median(pgi)), PGi_min=float(np.min(pgi)),
                            PGi_rho0p25_median=float(np.median(pgis[0.25])),
                            price_sum_excess_risk=float(R[-1].sum()),
                            price_bound=0.0 if sg != "none" else (1 - z) * K * lam * d2 / 2,
                            final_mean_risk=float(R[-1].mean()),
                            cos_final=float(h["cos"][-1]),
                            grad_Lt_final=float(h["g2"][-1]),
                            grad_Ltz_final=float(h["gz2"][-1]),
                            curve=(err[:: max(1, T // 200)] / err[0]).tolist()))
    return out


def plot_e4(rows, path, E):
    plt = _plt()
    import pandas as pd
    df = pd.DataFrame([r for r in rows if r["E"] == E])
    pc = df[(df.kind == "PC") & (df.safeguard == "none")]
    pct = pd.concat([df[df.kind == "PC_thm_step"], pc[pc.zeta == 0]])
    mt = pd.concat([df[df.kind == "FRCO_matched"], pc[pc.zeta == 0]])
    mto = pd.concat([df[df.kind == "FRCO_matched_own_step"], pc[pc.zeta == 0]])
    sg = df[(df.kind == "PC") & (df.safeguard != "none")]
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.8))
    panels = [("PG_joint", "joint PG vs worst solo client\n(rate to own endpoint, matched step; 0 = no convergence)", False),
              ("PGi_median", "median client-wise PG_i\n(rounds to 5% of R_i(0), matched step)", False),
              ("price_sum_excess_risk", "price: Σ_i R_i(θ_i^T) − R_i*\n(dashed: Prop 2 bound)", True),
              ("cos_final", "cos(u_i, w_i) at the end\n(Lemma 6: FRCO → −1)", False)]
    for ax, (key, title, logy) in zip(axes, panels):
        for d, lab, col, ls, mk in [(pc, "FRCO-PC(ζ), η=0.5/β", ORANGE, "-", "o"),
                                    (pct, "FRCO-PC(ζ), η ≤ (1−ζ)/β_ζ (Thm 7)", ORANGE, ":", "o"),
                                    (mt, "FRCO with λ(1−ζ), same η", BLUE, "--", "s"),
                                    (mto, "FRCO with λ(1−ζ), η=0.5/β_ζ", BLUE, ":", "s")]:
            g = d.groupby("zeta")[key]
            ax.errorbar(g.mean().index, g.mean().values, yerr=g.std().fillna(0).values, color=col,
                        ls=ls, marker=mk, ms=5, capsize=2, label=lab)
        for (lab, gg), col, mk in zip(sg.groupby("safeguard"), [VIOLET, AQUA], ["D", "^"]):
            ax.plot([1.02], [gg[key].mean()], mk, color=col, ms=7, label=f"FRCO-PC(1) [{lab}]")
        if key == "price_sum_excess_risk":
            g = pc[pc.zeta < 1].groupby("zeta")["price_bound"].mean()
            ax.plot(g.index, g.values, color="#333333", ls=":", lw=1.2,
                    label="Prop 2 bound")
        if key.startswith("PG"):
            ax.axhline(1, color="#333333", ls=":", lw=0.8)
            ax.set_ylim(bottom=0)
        if logy:
            ax.set_yscale("log")
        ax.set_xlabel("ζ"); ax.set_title(title, fontsize=9, loc="left")
    h, l = [], []
    for ax in axes:
        for hh, ll in zip(*ax.get_legend_handles_labels()):
            if ll not in l:
                h.append(hh); l.append(ll)
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=8)
    fig.suptitle(f"Effect of ζ in the quadratic setting (K=6, Γ=0.1, E={E}, exact gradients; "
                 "mean ± std over seeds)", x=0.01, ha="left", fontsize=10)
    fig.tight_layout(rect=(0, 0.12, 1, 1)); fig.savefig(path, dpi=150); plt.close(fig)


def plot_e4_curves(rows, path, E):
    plt = _plt()
    sel = [r for r in rows if r["E"] == E and r["seed"] == rows[0]["seed"]]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    ramp = ["#9fc5f0", "#6fa8e8", "#3f8be0", "#1f6cc0", "#11508f", "#08335c"]
    for ax, kind, title in [(axes[0], "PC", "FRCO-PC(ζ):  L̃_{(1−ζ)λ} − min"),
                            (axes[1], "FRCO_matched", "FRCO with λ(1−ζ):  same objective")]:
        zs = [z for z in ZETAS if z < 1]
        for z, col in zip(zs, ramp):
            r = [x for x in sel if x["kind"] == ("PC" if kind == "PC" else "FRCO_matched")
                 and x["zeta"] == z and x["safeguard"] == "none"]
            if kind != "PC" and z == 0:
                r = [x for x in sel if x["kind"] == "PC" and x["zeta"] == 0]
            if r:
                c = np.array(r[0]["curve"])
                ax.plot(np.arange(len(c)), np.maximum(c, 1e-16), color=col, label=f"ζ={z}")
        ax.set_yscale("log"); ax.set_title(title, fontsize=9, loc="left")
        ax.set_xlabel("round (subsampled)")
    axes[0].set_ylabel("relative objective gap")
    axes[1].legend(fontsize=8, loc="upper right")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


# ============================================================================ E5
def e5_noharm(seed, T):
    pop = random_population(K=6, p=12, s=1e-2, tau=0.5, structure="complementary", seed=seed)
    K = pop.K
    lam = 0.5 / K
    eta = 1.0 / beta(pop, lam)
    E = 3
    Th0 = [np.zeros(d) for d in pop.dims]
    solo = run_solo_gd(pop, T * E, step=eta / K, Th0=Th0)
    res = {"solo": dict(curve=(solo[::E].sum(1) / solo[0].sum()).tolist(),
                        max_step_increase=float(np.max(np.diff(solo, axis=0))))}
    for name, z, sg in [("FRCO", 0.0, "none"), ("FRCO-PC(1)", 1.0, "none"),
                        ("FRCO-PC(1) [gate]", 1.0, "gate"),
                        ("FRCO-PC(1) [certified]", 1.0, "certified")]:
        for tgt in ["consensus", "adversarial"]:
            h = run_frco_pc(pop, lam, eta, E, T, zeta=z, safeguard=sg, Th0=Th0, target=tgt,
                            seed=seed, record_steps=True)
            # per-client step-level monotonicity
            steps = np.array(h["step_R"]).reshape(T, K, E)
            prev = np.concatenate([h["R"][:-1, :, None], steps[:, :, :-1]], axis=2)
            inc = float(np.max(steps - prev))
            res[f"{name} | {tgt}"] = dict(curve=(h["R"].sum(1) / h["R"][0].sum()).tolist(),
                                          max_step_increase=inc,
                                          final_vs_solo=float(h["R"][-1].sum() / solo[T * E].sum()))
    # Prop 5(a): identical clients -> every variant reproduces solo GD exactly (E=1)
    base = random_population(K=1, p=12, s=1e-2, structure="random", seed=seed)
    from synthetic.quadratic import Population
    same = Population([base.H[0]] * 4, [base.a[0]] * 4, [base.A[0]] * 4, [base.b[0]] * 4,
                      [base.soft[0]] * 4, base.tau)
    Th0s = [np.zeros(base.dims[0])] * 4
    ref = run_solo_gd(same, 50, step=eta / 4, Th0=Th0s)
    dev = 0.0
    for z, sg in [(0.0, "none"), (0.5, "none"), (1.0, "none"), (1.0, "gate"), (1.0, "certified")]:
        h = run_frco_pc(same, 0.3, eta, 1, 50, zeta=z, safeguard=sg, Th0=Th0s)
        dev = max(dev, float(np.max(np.abs(h["R"] - ref))))
    res["prop5a_max_deviation_from_solo"] = dev
    return res


def plot_e5(res, path):
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    cols = {"FRCO": BLUE, "FRCO-PC(1)": ORANGE, "FRCO-PC(1) [gate]": VIOLET,
            "FRCO-PC(1) [certified]": AQUA}
    for ax, tgt in zip(axes, ["consensus", "adversarial"]):
        ax.plot(res["solo"]["curve"], color=GRAY, ls="--", label="solo (same step)")
        for name, c in cols.items():
            ax.plot(res[f"{name} | {tgt}"]["curve"], color=c, label=name)
        ax.set_yscale("log"); ax.set_xlabel("round")
        ax.set_title(f"Σ_i R_i / Σ_i R_i(0), {tgt} targets ψᵗ", fontsize=9, loc="left")
    axes[1].legend(fontsize=8, loc="center left", bbox_to_anchor=(1.02, 0.5))
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


# ============================================================================ E6
def e6_stochastic(seeds, T):
    pop = random_population(K=6, p=12, s=5e-2, tau=0.5, structure="complementary", seed=0)
    K = pop.K
    lam = 0.5 / K
    b = beta(pop, lam)
    etas = [x / b for x in (0.8, 0.4, 0.2, 0.1, 0.05)]
    rows = []
    for z, proj in [(0.0, "minibatch"), (0.5, "minibatch"), (0.5, "ema"), (0.9, "minibatch"), (0.9, "ema")]:
        for eta in etas:
            fl = []
            for sd in seeds:
                h = run_frco_pc(pop, lam, eta, 2, T, zeta=z, sigma=0.05, seed=sd, proj=proj,
                                ema_beta=0.95)
                fl.append(np.mean(h["gz2"][T // 2:]))
            rows.append(dict(zeta=z, proj=proj, eta_beta=eta * b, floor=float(np.mean(fl))))
    return rows


def plot_e6(rows, path):
    plt = _plt()
    import pandas as pd
    df = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    sty = {(0.0, "minibatch"): (BLUE, "-", "o"), (0.5, "minibatch"): (ORANGE, "-", "s"),
           (0.5, "ema"): (ORANGE, "--", "s"), (0.9, "minibatch"): (VIOLET, "-", "D"),
           (0.9, "ema"): (VIOLET, "--", "D")}
    for (z, pr), g in df.groupby(["zeta", "proj"]):
        c, ls, mk = sty[(z, pr)]
        ax.plot(g.eta_beta, g.floor, color=c, ls=ls, marker=mk, ms=5,
                label=f"ζ={z}" + ("" if z == 0 else f", {pr} projection"))
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("step size η·β"); ax.set_ylabel("stationary E‖∇L̃_ζ‖² (2nd half)")
    ax.set_title("Stochastic gradients: floor vs step (Prop 4)", fontsize=9, loc="left")
    ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


# ============================================================================ main
def _clean(o):
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.ndarray):
        return _clean(o.tolist())
    return o


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--quick", action="store_true")
    a = p.parse_args()
    os.makedirs(OUT, exist_ok=True)
    seeds = [0, 1, 2] if a.quick else [0, 1, 2, 3, 4]
    T4 = 600 if a.quick else 1500
    R = {}
    print("E1 example 1"); R["E1"] = e1_example()
    print("E2 PG vs Gamma"); G, e2, meas = e2_gamma(seeds, a.quick)
    plot_e2(G, e2, os.path.join(OUT, "fig_pg_vs_gamma.png"))
    R["E2"] = {st: dict(PG_geomean=np.exp(np.log(np.maximum(v["PG"], 1e-9)).mean(0)).tolist(),
                        PG_max_over_Gamma=v["PG"].max(1).tolist(),
                        Gamma_bar=v["Gamma_bar"],
                        consts=v["consts"]) for st, v in e2.items()}
    R["E2"]["Gammas"] = G.tolist(); R["E2"]["measured_check"] = meas
    print("E3 K dependence"); R["E3"] = e3_K(seeds); plot_e3(R["E3"], os.path.join(OUT, "fig_pg_vs_K.png"))
    print("E4 zeta sweep")
    rows = e4_zeta(seeds, 1, T4) + e4_zeta(seeds, 5, T4 // 2)
    for E in (1, 5):
        plot_e4(rows, os.path.join(OUT, f"fig_zeta_E{E}.png"), E)
    plot_e4_curves(rows, os.path.join(OUT, "fig_zeta_curves_E1.png"), 1)
    R["E4"] = [{k: v for k, v in r.items() if k != "curve"} for r in rows]
    print("E5 no-harm"); R["E5"] = e5_noharm(0, 300); plot_e5(R["E5"], os.path.join(OUT, "fig_noharm.png"))
    print("E6 stochastic"); R["E6"] = e6_stochastic(seeds[:3], 1500 if not a.quick else 600)
    plot_e6(R["E6"], os.path.join(OUT, "fig_stochastic_floor.png"))
    with open(os.path.join(OUT, "results.json"), "w") as f:
        json.dump(_clean(R), f, indent=1)
    write_summary(R)
    print(f"wrote {OUT}")


def write_summary(R):
    import pandas as pd
    L = ["# Quadratic-setting checks (auto-generated)\n", "## E1 — Example 1 (K=2, λ=1)\n",
         pd.DataFrame(R["E1"]).to_markdown(index=False, floatfmt=".4g"), "\n",
         "## E2 — measured vs exact PG (complementary, seed 0)\n",
         pd.DataFrame(R["E2"]["measured_check"]).to_markdown(index=False, floatfmt=".4g"), "\n",
         "Max PG over Γ (per seed): " + "; ".join(
             f"{st}: {np.round(R['E2'][st]['PG_max_over_Gamma'], 2).tolist()}"
             for st, _ in STRUCTS), "\n",
         "## E4 — ζ sweep (mean over seeds)\n"]
    df = pd.DataFrame(R["E4"])
    cols = ["eta_over_beta", "dist_to_predicted_endpoint", "PG_joint", "PG_joint_vs_tuned_solo",
            "PGi_median", "PGi_min",
            "price_sum_excess_risk", "price_bound", "cos_final", "grad_Ltz_final"]
    L.append(df.groupby(["E", "kind", "safeguard", "zeta"])[cols].mean().reset_index()
             .to_markdown(index=False, floatfmt=".3g"))
    L += ["\n## E5 — no-harm (max per-step increase of any R_i; final Σ R_i relative to solo)\n"]
    L.append(pd.DataFrame([dict(run=k, **v) for k, v in R["E5"].items() if isinstance(v, dict)])
             .drop(columns="curve").to_markdown(index=False, floatfmt=".3g"))
    L.append(f"\nProp 5(a) max |R_i − R_i^solo| over all variants with identical clients: "
             f"{R['E5']['prop5a_max_deviation_from_solo']:.2e}\n")
    L += ["\n## E6 — stochastic floor of E‖∇L̃_ζ‖²\n",
          pd.DataFrame(R["E6"]).pivot_table(index="eta_beta", columns=["zeta", "proj"], values="floor")
          .to_markdown(floatfmt=".3g")]
    with open(os.path.join(OUT, "summary.md"), "w") as f:
        f.write("\n".join(L))


if __name__ == "__main__":
    main()
