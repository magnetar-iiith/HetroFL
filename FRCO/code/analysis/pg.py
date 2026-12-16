"""Empirical participation-gain (PG) estimators.

The paper (v5, eq. pg-def) defines PG as a ratio of geometric convergence
exponents,  PG = log(1/q_alg) / log(1/q_solo).  For a run started from the same
Theta^0 as its solo baseline, a geometric error E_t = q^t E_0 reaches the level
rho*E_0 after T(rho) = log(1/rho)/log(1/q) rounds, so

        PG = T_solo(rho) / T_alg(rho)                      (rounds-to-target)

independently of rho. For non-geometric (deep-net) curves the ratio depends on
rho, so we report it for several rho. Two further estimators:

  * horizon exponent: gamma = log(E_0/E_T)/T, i.e. the average exponent over the
    run;  PG_hor = gamma_alg / gamma_solo.
  * log-linear fit: gamma = -slope of log E_t over the rounds where E_t is above a
    noise floor;  PG_fit = gamma_alg / gamma_solo.

Errors E_t are excess local risks  R_i(theta_i^t) - R_i^*  (client-wise PG_i,
Theorem 9) with R_i^* = 0 by default (cross-entropy >= 0), measured on a fixed
subset of client i's own data. The paper's worst-client PG compares the slowest
client of each method:  PG_worst = max_i T_solo,i / max_i T_alg,i.

Statistical gain (Remark 5): difference in personalised test accuracy and the
rounds needed to reach a fraction of the solo client's best accuracy.
"""
import numpy as np


def rounds_to_target(t, err, target):
    """First (linearly interpolated) round at which err <= target; inf if never."""
    t, err = np.asarray(t, float), np.asarray(err, float)
    hit = np.where(err <= target)[0]
    if len(hit) == 0:
        return np.inf
    j = hit[0]
    if j == 0:
        return t[0]
    t0, t1, e0, e1 = t[j - 1], t[j], err[j - 1], err[j]
    if e0 == e1:
        return t1
    return t0 + (t1 - t0) * (e0 - target) / (e0 - e1)


def rounds_to_reach_up(t, val, target):
    """Same for an increasing metric (accuracy)."""
    return rounds_to_target(t, -np.asarray(val, float), -target)


def ratio(T_solo, T_alg):
    """PG = T_solo / T_alg with censoring. Returns (value, flag) with flag in
    {'', '>', '<', 'na'}: '>' when solo never reached the target (lower bound,
    T_solo replaced by the horizon), '<' when the method never reached it."""
    if np.isinf(T_solo) and np.isinf(T_alg):
        return np.nan, "na"
    if np.isinf(T_alg):
        return 0.0, "<"
    if np.isinf(T_solo):
        return np.inf, ">"
    if T_alg <= 0:
        return np.inf if T_solo > 0 else 1.0, ""
    return T_solo / T_alg, ""


def horizon_exponent(err):
    err = np.maximum(np.asarray(err, float), 1e-12)
    T = len(err) - 1
    return np.log(err[0] / err[-1]) / T if T > 0 else np.nan


def fit_exponent(t, err, floor=1e-4, skip=0):
    t, err = np.asarray(t, float), np.asarray(err, float)
    keep = (t >= skip) & (err > floor)
    if keep.sum() < 3:
        return np.nan
    slope = np.polyfit(t[keep], np.log(err[keep]), 1)[0]
    return -slope


def client_pg(t, err_alg, err_solo, rhos=(0.5, 0.25, 0.1)):
    """All client-wise PG estimators for one client. err_* are excess-risk arrays on
    the common round grid t (t[0] = 0, identical start)."""
    out = {}
    E0 = err_solo[0]
    for rho in rhos:
        Ts = rounds_to_target(t, err_solo, rho * E0)
        Ta = rounds_to_target(t, err_alg, rho * E0)
        out[f"T_solo_rho{rho}"], out[f"T_alg_rho{rho}"] = Ts, Ta
        out[f"PG_rho{rho}"], out[f"PG_rho{rho}_flag"] = ratio(Ts, Ta)
    ga, gs = horizon_exponent(err_alg), horizon_exponent(err_solo)
    out["gamma_hor_alg"], out["gamma_hor_solo"] = ga, gs
    out["PG_hor"] = ga / gs if gs and gs > 0 else np.nan
    fa, fs = fit_exponent(t, err_alg), fit_exponent(t, err_solo)
    out["PG_fit"] = fa / fs if fs and fs > 0 else np.nan
    out["final_excess_alg"], out["final_excess_solo"] = err_alg[-1], err_solo[-1]
    out["no_worse_final"] = bool(err_alg[-1] <= err_solo[-1])
    return out


def worst_client_pg(T_solo_list, T_alg_list):
    """Paper definition: slowest solo client vs slowest client under the method."""
    return ratio(np.max(T_solo_list), np.max(T_alg_list))


def summarize(values):
    v = np.asarray([x for x in values if np.isfinite(x)], float)
    if len(v) == 0:
        return dict(median=np.nan, mean=np.nan, min=np.nan, q25=np.nan, q75=np.nan,
                    frac_ge1=np.nan)
    return dict(median=np.median(v), mean=v.mean(), min=v.min(),
                q25=np.quantile(v, 0.25), q75=np.quantile(v, 0.75),
                frac_ge1=float((v >= 1 - 1e-9).mean()))
