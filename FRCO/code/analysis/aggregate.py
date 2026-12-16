"""Aggregate runs into PG / accuracy / efficiency / fairness tables and figures.

    python -m analysis.aggregate results/main
    python -m analysis.aggregate results/byzantine --vs byzantine_frac
    python -m analysis.aggregate results/zeta --rho 0.25
    python -m analysis.aggregate results/main --include-partial      # also unfinished runs

Outputs in <root>/analysis/:
    runs.csv              one row per (run, solo reference): every summary metric
    per_client.csv        one row per (run, client, solo reference): PG estimators, accuracies
    table.md / table.tex  mean +- std over seeds per setting and method
    fig_convergence_*     risk, ||grad Lt||^2, consensus gap, accuracy vs round (one row per family)
    fig_efficiency_*      accuracy vs communicated bytes and vs client compute
    fig_pg_*              client-wise PG (median, IQR) and worst-client PG per method
    fig_fairness_*        distribution of per-client accuracy and gain over solo
    fig_vs_<param>_*      metrics against a swept parameter (byzantine_frac, participation, m, ...)
    fig_zeta_*            zeta effects with FRCO at lambda(1-zeta) as the matched reference
    fig_conflict_*        cos(u_i, w_i) at round boundaries (Lemma 6)
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
import yaml

from analysis import pg as PG
from frco.logger import read_jsonl

# config keys that must agree between a method run and its solo reference
PAIR_KEYS = ["dataset", "alpha", "partition", "shards_per_client", "num_clients", "tiers",
             "tier_layout", "seed", "E", "batch_size", "weight_decay", "momentum", "warmup_rounds",
             "m", "ref_source", "n_eval_local", "cifar_stem", "feature_dim", "participation",
             "byzantine_frac", "byzantine_mode"]
# keys that define a "setting" (table rows are grouped by the ones that vary)
SETTING_KEYS = ["dataset", "partition", "alpha", "num_clients", "E", "participation",
                "byzantine_frac", "byzantine_mode", "ref_source", "m", "feature_dim", "tiers"]

FAMILIES = {
    "ours": ["frco", "frco_pc"],
    "public-data (logits / representations)": ["feddf", "fedmd", "dsfl", "ktpfl", "fedhenn"],
    "class statistics (no public data)": ["fd", "fedproto", "fedgh", "fedtgp"],
    "parameter sharing": ["tier_fedavg", "fml"],
}
PRETTY = {"local_only": "Solo", "frco": "FRCO", "frco_pc": "FRCO-PC", "tier_fedavg": "FedAvg/arch",
          "fml": "FML", "feddf": "FedDF", "fedmd": "FedMD", "dsfl": "DS-FL", "ktpfl": "KT-pFL",
          "fedhenn": "FedHeNN", "fd": "FD", "fedproto": "FedProto", "fedgh": "FedGH", "fedtgp": "FedTGP"}


# =============================================================================== loading
def _df(path):
    rows = read_jsonl(path)
    return pd.DataFrame(rows) if rows else pd.DataFrame()


def load_runs(root, include_partial=False):
    runs = []
    for cpath in sorted(glob.glob(os.path.join(root, "**", "config.yaml"), recursive=True)):
        d = os.path.dirname(cpath)
        fin = os.path.join(d, "final.json")
        status = "partial"
        if os.path.exists(fin):
            with open(fin) as f:
                status = json.load(f).get("status", "done")
        elif not include_partial:
            continue
        with open(cpath) as f:
            cfg = yaml.safe_load(f)
        rounds = _df(os.path.join(d, "rounds.jsonl"))
        clients = _df(os.path.join(d, "clients.jsonl"))
        if rounds.empty or clients.empty:
            continue
        r = dict(cfg=cfg, dir=d, status=status, rounds=rounds, clients=clients,
                 steps=_df(os.path.join(d, "steps.jsonl")))
        r["label"] = method_label(cfg)
        r["family"] = cfg["algo"]
        r["pair"] = tuple(str(cfg.get(k)) for k in PAIR_KEYS)
        r["setting"] = {k: cfg.get(k) for k in SETTING_KEYS}
        runs.append(r)
    return runs


def method_label(cfg):
    a = cfg["algo"]
    if a == "local_only":
        return f"Solo (lr={cfg['lr']})"
    if a == "frco":
        if cfg.get("matched_zeta") is not None:
            return f"FRCO λ(1-ζ), ζ={cfg['matched_zeta']}"
        return "FRCO" + (f" λ={cfg['lambda']:g}" if cfg.get("_label_lambda") else "")
    if a == "frco_pc":
        s = f"FRCO-PC ζ={cfg['zeta']}"
        if cfg.get("safeguard", "none") != "none":
            s += f" [{cfg['safeguard']}]"
        if cfg.get("proj_source", "minibatch") != "minibatch":
            s += f" ({cfg['proj_source']})"
        return s
    if a == "feddf" and cfg.get("feddf_mode", "group_avg") != "group_avg":
        return "FedDF (client KD)"
    return PRETTY.get(a, a)


def family_of(label_or_algo):
    for fam, algos in FAMILIES.items():
        if label_or_algo in algos:
            return fam
    return "other"


# ===================================================================== per-run summary
def _curves(run, col="risk", honest_only=True):
    c = run["clients"]
    if col not in c:
        return pd.DataFrame()
    if honest_only and "byzantine" in c:
        c = c[~c["byzantine"].astype(bool)]
    return c.pivot_table(index="round", columns="client", values=col).sort_index()


def _first_reach(x, y, target):
    """First x at which y >= target (linear interpolation); inf if never."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(y)
    x, y = x[ok], y[ok]
    hit = np.where(y >= target)[0]
    if len(hit) == 0:
        return np.inf
    j = hit[0]
    if j == 0:
        return x[0]
    return x[j - 1] + (x[j] - x[j - 1]) * (target - y[j - 1]) / (y[j] - y[j - 1] + 1e-12)


def compute(runs, rhos=(0.5, 0.25, 0.1), rho_main=0.25, acc_frac=0.95, r_star=0.0):
    solos = [r for r in runs if r["family"] == "local_only"]
    crow_all, rrow_all = [], []
    for run in runs:
        cands = [s for s in solos if s["pair"] == run["pair"]]
        refs = {}
        matched = [s for s in cands if float(s["cfg"]["lr"]) == float(run["cfg"]["lr"])]
        if matched:
            refs["matched"] = [matched[0]]
        if cands:
            refs["tuned"] = cands
        if not refs:
            refs["none"] = []
        A = _curves(run)
        Aacc = _curves(run, "acc_pers").dropna(how="all")
        rd = run["rounds"]
        test = rd.dropna(subset=["mean_acc_pers"]) if "mean_acc_pers" in rd else pd.DataFrame()
        base = dict(run=run["dir"], label=run["label"], algo=run["family"], status=run["status"],
                    family=family_of(run["family"]), seed=run["cfg"]["seed"], lr=run["cfg"]["lr"],
                    lam=run["cfg"].get("lambda"), Gamma=run["cfg"].get("Gamma"),
                    zeta=(run["cfg"].get("zeta") if run["family"] == "frco_pc"
                          else (0.0 if run["family"] == "frco" else np.nan)),
                    safeguard=run["cfg"].get("safeguard") if run["family"] == "frco_pc" else "none",
                    matched_zeta=run["cfg"].get("matched_zeta"), **run["setting"])
        # -------- method-only summaries (no solo needed) -----------------------------
        last = rd.iloc[-1]
        summ = dict(rounds_done=int(last["round"]))
        for k in ["mean_risk", "honest_mean_risk", "Lt", "disagreement", "agreement_on_A",
                  "grad_Lt_sq", "grad_Lt_zeta_sq", "comm_bytes_cum", "comm_bytes_cum_if_predictions", "client_gflops_cum",
                  "client_gflops_max", "server_gflops_cum", "wall"]:
            if k in rd:
                v = rd[k].dropna()
                summ[f"final_{k}"] = v.iloc[-1] if len(v) else np.nan
        if len(test):
            lt = test.iloc[-1]
            for k in ["mean_acc_pers", "min_acc_pers", "p10_acc_pers", "std_acc_pers",
                      "fairness_jain", "mean_acc_global", "mean_acc_balanced",
                      "mean_acc_own_classes", "ens_acc", "ece_mean", "mean_loss_pers"]:
                if k in lt:
                    summ[f"final_{k}"] = lt[k]
            summ["best_mean_acc_pers"] = test["mean_acc_pers"].max()
            summ["mean_round_time"] = rd["round_time"].iloc[1:].mean() if len(rd) > 1 else np.nan
        if len(run["steps"]) and "conflict" in run["steps"]:
            st = run["steps"]
            tail = st[st["round"] > 0.8 * st["round"].max()]
            summ.update(conflict_frac_tail=tail["conflict"].mean(), cos_uw_tail=tail["cos"].mean(),
                        alpha_tail=tail["alpha"].mean())
        if "cos_uw_boundary" in run["clients"]:
            c = run["clients"].dropna(subset=["cos_uw_boundary"])
            if len(c):
                summ["cos_uw_boundary_final"] = c[c["round"] == c["round"].max()]["cos_uw_boundary"].mean()

        for ref_name, ref_runs in refs.items():
            row = dict(base, solo=ref_name, **summ)
            per_client = []
            if ref_runs and not A.empty:
                for i in A.columns:
                    best = None
                    for s in ref_runs:
                        S = _curves(s)
                        if i not in S:
                            continue
                        t = np.intersect1d(A.index.values, S.index.values)
                        out = PG.client_pg(t, A.loc[t, i].values - r_star, S.loc[t, i].values - r_star, rhos)
                        key = (out[f"T_solo_rho{rho_main}"], -(out["gamma_hor_solo"] or 0))
                        if best is None or key < best[0]:
                            best = (key, out, s)
                    if best is None:
                        continue
                    out, s = best[1], best[2]
                    Sacc = _curves(s, "acc_pers").dropna(how="all")
                    if not Aacc.empty and i in Sacc and i in Aacc:
                        ta = np.intersect1d(Aacc.index.values, Sacc.index.values)
                        a_i, s_i = Aacc.loc[ta, i].values, Sacc.loc[ta, i].values
                        tgt = acc_frac * np.nanmax(s_i)
                        Ts, Ta = PG.rounds_to_reach_up(ta, s_i, tgt), PG.rounds_to_reach_up(ta, a_i, tgt)
                        out["PG_acc"], out["PG_acc_flag"] = PG.ratio(Ts, Ta)
                        out.update(dacc_final=a_i[-1] - s_i[-1], dacc_best=np.nanmax(a_i) - np.nanmax(s_i),
                                   acc_final=a_i[-1], solo_acc_final=s_i[-1])
                    out.update(run=run["dir"], label=run["label"], solo=ref_name, solo_lr=s["cfg"]["lr"],
                               client=int(i), tier=run["cfg"]["tier_list"][int(i)],
                               n_i=run["cfg"]["client_sizes"][int(i)])
                    per_client.append(out)
            if per_client:
                df = pd.DataFrame(per_client)
                crow_all += per_client
                for rho in rhos:
                    v, f = PG.worst_client_pg(df[f"T_solo_rho{rho}"], df[f"T_alg_rho{rho}"])
                    row[f"PGworst_rho{rho}"], row[f"PGworst_rho{rho}_flag"] = v, f
                    row.update({f"PGi_rho{rho}_{k}": x for k, x in PG.summarize(df[f"PG_rho{rho}"]).items()})
                for est in ["PG_hor", "PG_fit", "PG_acc"]:
                    if est in df:
                        row.update({f"{est}_{k}": x for k, x in PG.summarize(df[est]).items()})
                row["frac_no_worse_final_risk"] = df["no_worse_final"].mean()
                if "dacc_final" in df:
                    row.update(dacc_final_mean=df["dacc_final"].mean(),
                               frac_clients_gain_acc=(df["dacc_final"] >= 0).mean(),
                               dacc_final_min=df["dacc_final"].min())
                # time / bytes / compute to reach 95% of the solo's best mean accuracy
                solo_best = max(s["rounds"]["mean_acc_pers"].max() for s in ref_runs)
                tgt = acc_frac * solo_best
                if len(test):
                    row["target_acc"] = tgt
                    row["rounds_to_target"] = _first_reach(test["round"], test["mean_acc_pers"], tgt)
                    for k, col in [("bytes_to_target", "comm_bytes_cum"), ("gflops_to_target", "client_gflops_cum"),
                                   ("wall_to_target", "wall")]:
                        row[k] = (_first_reach(test[col], test["mean_acc_pers"], tgt)
                                  if col in test else np.nan)
            rrow_all.append(row)
    return pd.DataFrame(crow_all), pd.DataFrame(rrow_all)


# ================================================================================ tables
TABLE_COLS = [("final_mean_acc_pers", "acc (pers.)", 100), ("best_mean_acc_pers", "best acc", 100),
              ("final_min_acc_pers", "worst-client acc", 100), ("final_fairness_jain", "Jain", 1),
              ("final_ece_mean", "ECE", 100), ("dacc_final_mean", "Δacc vs solo", 100),
              ("frac_clients_gain_acc", "% clients ≥ solo", 100),
              ("PGi_rho{rho}_median", "PG_i median", 1), ("PGworst_rho{rho}", "PG worst", 1),
              ("PGi_rho{rho}_frac_ge1", "% PG_i ≥ 1", 100), ("PG_acc_median", "PG (acc)", 1),
              ("final_comm_bytes_cum", "comm (GB)", 1e-9),
              ("final_comm_bytes_cum_if_predictions", "comm FRCO-P (GB)", 1e-9), ("final_client_gflops_cum", "client TFLOP", 1e-3),
              ("rounds_to_target", "rounds→95% solo", 1), ("final_disagreement", "consensus gap", 1)]


def make_table(rr, rho, solo="matched"):
    df = rr[rr["solo"].isin([solo, "none"])].replace([np.inf, -np.inf], np.nan)
    vary = [k for k in SETTING_KEYS if k in df and df[k].astype(str).nunique() > 1]
    cols = [(c.format(rho=rho), n, s) for c, n, s in TABLE_COLS if c.format(rho=rho) in df]
    g = df.groupby(vary + ["label"], dropna=False)
    rows = []
    for key, gg in g:
        key = key if isinstance(key, tuple) else (key,)
        row = dict(zip(vary + ["method"], key))
        row["n"] = len(gg)
        for c, n, s in cols:
            v = gg[c].astype(float) * s
            m, sd = v.mean(), v.std()
            row[n] = ("–" if not np.isfinite(m) else
                      f"{m:.3g}" + (f" ± {sd:.2g}" if np.isfinite(sd) and len(v.dropna()) > 1 else ""))
        rows.append(row)
    t = pd.DataFrame(rows)
    if "method" in t:
        order = {lab: k for k, lab in enumerate(_method_order(t["method"].unique()))}
        t = t.sort_values(vary + ["method"], key=lambda s: s.map(order) if s.name == "method" else s)
    return t


def _method_order(labels):
    def k(l):
        if l.startswith("Solo"):
            return (0, l)
        if l.startswith("FRCO"):
            return (1, l)
        for j, (_, algos) in enumerate(FAMILIES.items()):
            if any(PRETTY[a] == l.split(" ")[0] for a in algos):
                return (2 + j, l)
        return (9, l)
    return sorted(labels, key=k)


def to_latex(t):
    cols = list(t.columns)
    lines = ["\\begin{tabular}{" + "l" * len(cols) + "}", "\\toprule",
             " & ".join(c.replace("%", "\\%").replace("Δ", "$\\Delta$").replace("≥", "$\\ge$")
                        .replace("→", "$\\to$") for c in cols) + " \\\\", "\\midrule"]
    for _, r in t.iterrows():
        lines.append(" & ".join(str(r[c]).replace("±", "$\\pm$").replace("ζ", "$\\zeta$")
                                .replace("λ", "$\\lambda$") for c in cols) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines)


# =============================================================================== figures
SOLO_GRAY = "#8a8a8a"
CATEGORICAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.edgecolor": "#999999",
                         "xtick.color": "#666666", "ytick.color": "#666666", "font.size": 9,
                         "legend.frameon": False, "lines.linewidth": 1.6})
    return plt


def _palette(labels):
    """Fixed colour per label within a panel (entity order, never cycled past 8)."""
    out, k = {}, 0
    for lab in labels:
        if lab.startswith("Solo"):
            out[lab] = SOLO_GRAY
        else:
            out[lab] = CATEGORICAL[k % len(CATEGORICAL)]
            k += 1
    return out


def _setting_groups(runs, extra=()):
    keys = [k for k in SETTING_KEYS if len({str(r["setting"].get(k)) for r in runs}) > 1]
    keys = [k for k in keys if k not in extra]
    g = {}
    for r in runs:
        g.setdefault(tuple((k, r["setting"].get(k)) for k in keys), []).append(r)
    return g


def _tag(key):
    return "_".join(f"{k}{v}" for k, v in key) or "all"


def _matched_solo(rs):
    lrs = [r["cfg"]["lr"] for r in rs if r["family"] != "local_only"]
    main_lr = max(set(lrs), key=lrs.count) if lrs else None
    return [r for r in rs if r["family"] != "local_only" or main_lr is None
            or float(r["cfg"]["lr"]) == float(main_lr)]


def _mean_curve(rs, key, x="round"):
    cols = ["round", key] if x == "round" else ["round", x, key]
    curves = [r["rounds"][cols].dropna() for r in rs
              if all(c in r["rounds"] for c in cols) and r["status"] != "diverged"]
    if not curves:
        return None, None
    g = pd.concat(curves).groupby("round")
    if x == "round":
        return g[key].mean(), g[key].std().fillna(0)
    return pd.Series(g[key].mean().values, index=g[x].mean().values), None


def plot_convergence(runs, out):
    plt = _plt()
    panels = [("mean_risk", "mean local risk (1/K)ΣR_i", True), ("grad_Lt_sq", "‖∇L̃(Θᵗ)‖²", True),
              ("disagreement", "consensus gap Σ‖φ_i−ψ̄‖²", True), ("mean_acc_pers", "personalised test acc", False)]
    for key, rs in _setting_groups(runs).items():
        rs = _matched_solo(rs)
        fams = [f for f in FAMILIES if any(family_of(r["family"]) == f for r in rs)]
        if not fams:
            continue
        fig, axes = plt.subplots(len(fams), 4, figsize=(16, 3.1 * len(fams)), squeeze=False)
        for row, fam in zip(axes, fams):
            labs = _method_order({r["label"] for r in rs if family_of(r["family"]) == fam
                                  or r["family"] == "local_only"
                                  or (fam != "ours" and r["label"] == "FRCO")})
            col = _palette(labs)
            for ax, (k, title, logy) in zip(row, panels):
                for lab in labs:
                    m, s = _mean_curve([r for r in rs if r["label"] == lab], k)
                    if m is None:
                        continue
                    ls = "--" if lab.startswith("Solo") or (fam != "ours" and lab == "FRCO") else "-"
                    ax.plot(m.index, m.values, color=col[lab], ls=ls, label=lab)
                    if s is not None:
                        ax.fill_between(m.index, (m - s).values, (m + s).values, color=col[lab], alpha=0.1, lw=0)
                if logy:
                    ax.set_yscale("log")
                ax.set_title(title, fontsize=9, loc="left")
            row[0].set_ylabel(fam, fontsize=9)
            row[-1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=8)
        for ax in axes[-1]:
            ax.set_xlabel("round")
        fig.suptitle(f"Convergence — {_tag(key)} (mean ± std over seeds; dashed: solo / FRCO reference)",
                     x=0.01, ha="left", fontsize=10)
        fig.tight_layout()
        fig.savefig(os.path.join(out, f"fig_convergence_{_tag(key)}.png"), dpi=140)
        plt.close(fig)


def plot_efficiency(runs, out):
    """Accuracy vs rounds / communicated bytes / client compute, one row per family
    (Solo and FRCO dashed as references), so no panel carries more than 8 colours."""
    plt = _plt()
    xs = [("round", "round", 1, False), ("comm_bytes_cum", "communicated GB", 1e-9, True),
          ("client_gflops_cum", "total client TFLOP", 1e-3, False)]
    for key, rs in _setting_groups(runs).items():
        rs = _matched_solo(rs)
        fams = [f for f in FAMILIES if any(family_of(r["family"]) == f for r in rs)]
        if not fams:
            continue
        fig, axes = plt.subplots(len(fams), 3, figsize=(14, 3.0 * len(fams)), squeeze=False)
        for row, fam in zip(axes, fams):
            labs = _method_order({r["label"] for r in rs if family_of(r["family"]) == fam
                                  or r["family"] == "local_only" or (fam != "ours" and r["label"] == "FRCO")})
            col = _palette(labs)
            for ax, (x, xl, sc, logx) in zip(row, xs):
                for lab in labs:
                    if lab.startswith("Solo") and x == "comm_bytes_cum":
                        continue                      # no communication
                    m, _ = _mean_curve([r for r in rs if r["label"] == lab], "mean_acc_pers", x)
                    if m is None:
                        continue
                    xv = m.index.values * sc
                    keep = xv > 0 if logx else np.ones_like(xv, bool)
                    ls = "--" if lab.startswith("Solo") or (fam != "ours" and lab == "FRCO") else "-"
                    ax.plot(xv[keep], m.values[keep], color=col[lab], ls=ls, marker="o", ms=3, label=lab)
                if logx:
                    ax.set_xscale("log")
                ax.set_title(f"personalised acc vs {xl}", fontsize=9, loc="left")
            row[0].set_ylabel(fam, fontsize=9)
            row[-1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=8)
        for ax, (x, xl, _, _) in zip(axes[-1], xs):
            ax.set_xlabel(xl)
        fig.tight_layout()
        fig.savefig(os.path.join(out, f"fig_efficiency_{_tag(key)}.png"), dpi=140)
        plt.close(fig)


def plot_pg(rr, out, rho, solo):
    plt = _plt()
    df = rr[(rr["solo"] == solo) & (rr["algo"] != "local_only")].replace([np.inf], np.nan)
    if df.empty or f"PGi_rho{rho}_median" not in df:
        return
    vary = [k for k in SETTING_KEYS if k in df and df[k].astype(str).nunique() > 1]
    keys = list(df.groupby(vary).groups) if vary else [()]
    labs = _method_order(df["label"].unique())
    # identity is carried by the axis labels; colour only separates ours from baselines
    col = {l: ("#f47230" if l.startswith("FRCO") else "#257de0") for l in labs}
    fig, axes = plt.subplots(1, len(keys), figsize=(4.0 * len(keys) + 1.5, 0.33 * len(labs) + 1.8),
                             sharey=True, squeeze=False)
    for ax, k in zip(axes[0], keys):
        sub = df if not vary else df[np.all([df[v] .astype(str) == str(kv) for v, kv in
                                             zip(vary, k if isinstance(k, tuple) else (k,))], axis=0)]
        for y, lab in enumerate(labs):
            s = sub[sub["label"] == lab]
            if s.empty:
                continue
            med = s[f"PGi_rho{rho}_median"].mean()
            lo, hi = s[f"PGi_rho{rho}_q25"].mean(), s[f"PGi_rho{rho}_q75"].mean()
            wc = s[f"PGworst_rho{rho}"].mean()
            if not np.isfinite(med) or med <= 0:
                ax.plot(0.05, y, "<", color=col[lab], ms=7)
                continue
            ax.plot([max(lo, 0.05), hi], [y, y], color=col[lab], lw=2.2, solid_capstyle="round")
            ax.plot(med, y, "o", color=col[lab], ms=7, mec="white", mew=1.5)
            if np.isfinite(wc) and wc > 0:
                ax.plot(wc, y, "D", color="#333333", ms=5, mfc="none")
        ax.axvline(1, color="#333333", lw=0.8, ls=":")
        ax.set_xscale("log"); ax.set_xlim(left=0.04)
        ax.set_title(", ".join(f"{v}={kv}" for v, kv in zip(vary, k if isinstance(k, tuple) else (k,))) or "all",
                     fontsize=9, loc="left")
        ax.set_xlabel(f"PG (ρ={rho}, vs {solo} solo)")
    axes[0][0].set_yticks(range(len(labs))); axes[0][0].set_yticklabels(labs)
    fig.text(0.01, 0.01, "● median PG_i, bar = IQR over clients   ◇ worst-client PG\n"
             "◀ target never reached   ⋮ PG = 1   orange: FRCO family", fontsize=8, color="#555555")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(os.path.join(out, f"fig_pg_{solo}.png"), dpi=140)
    plt.close(fig)


def plot_fairness(cl, out, solo="matched"):
    plt = _plt()
    df = cl[cl["solo"] == solo]
    if df.empty or "acc_final" not in df:
        return
    labs = _method_order(df["label"].unique())
    fig, axes = plt.subplots(1, 2, figsize=(12, 0.33 * len(labs) + 1.8), sharey=True)
    for ax, (k, title, sc) in zip(axes, [("acc_final", "final personalised acc per client", 100),
                                         ("dacc_final", "gain over solo per client (pp)", 100)]):
        for y, lab in enumerate(labs):
            v = df[df["label"] == lab][k].dropna().values * sc
            if not len(v):
                continue
            jit = (np.random.default_rng(y).random(len(v)) - 0.5) * 0.4
            ax.plot(v, y + jit, ".", color="#f47230" if lab.startswith("FRCO") else "#257de0", ms=3, alpha=0.5)
            ax.plot([np.percentile(v, 10), np.percentile(v, 90)], [y, y], color="#333333", lw=1.2)
            ax.plot(np.median(v), y, "|", color="#333333", ms=12, mew=2)
        if k == "dacc_final":
            ax.axvline(0, color="#333333", ls=":", lw=0.8)
        ax.set_title(title, fontsize=9, loc="left")
    axes[0].set_yticks(range(len(labs))); axes[0].set_yticklabels(labs)
    fig.text(0.01, 0.01, "dots: clients × seeds; bar: 10th–90th percentile; tick: median", fontsize=8, color="#555555")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(os.path.join(out, f"fig_fairness_{solo}.png"), dpi=140)
    plt.close(fig)


def plot_vs(rr, out, param, rho, solo="matched"):
    """Metrics against a swept parameter: one row per method family (Solo and FRCO dashed as
    references in every row, so no panel needs more than 8 colours); one figure per value of
    the other varying settings."""
    plt = _plt()
    df = rr[rr["solo"].isin([solo, "none"])].replace([np.inf], np.nan)
    if param not in df or df[param].astype(str).nunique() < 2:
        return
    df = df.assign(_x=pd.to_numeric(df[param], errors="coerce"))
    if df["_x"].isna().all():
        return
    metrics = [("final_mean_acc_pers", "personalised acc", False),
               ("final_min_acc_pers", "worst-client acc", False),
               (f"PGi_rho{rho}_median", f"median PG_i (ρ={rho})", True),
               ("dacc_final_mean", "Δacc vs solo", False)]
    metrics = [m for m in metrics if m[0] in df]
    others = [k for k in SETTING_KEYS if k != param and k in df and df[k].astype(str).nunique() > 1]
    for fk, sub in (df.groupby(others) if others else [((), df)]):
        fams = [f for f in FAMILIES if sub["algo"].map(family_of).eq(f).any()]
        if not fams:
            continue
        fig, axes = plt.subplots(len(fams), len(metrics), figsize=(4.0 * len(metrics) + 2, 3.0 * len(fams)),
                                 squeeze=False)
        for row, fam in zip(axes, fams):
            labs = _method_order({l for l, a in zip(sub["label"], sub["algo"]) if family_of(a) == fam
                                  or a == "local_only" or (fam != "ours" and l == "FRCO")})
            col = _palette(labs)
            for ax, (k, title, logy) in zip(row, metrics):
                for lab in labs:
                    g = sub[sub["label"] == lab].groupby("_x")[k]
                    m, sd = g.mean(), g.std()
                    if m.dropna().empty:
                        continue
                    ref = lab.startswith("Solo") or (fam != "ours" and lab == "FRCO")
                    ax.errorbar(m.index, m.values, yerr=sd.fillna(0).values, color=col[lab], marker="o", ms=4,
                                capsize=2, ls="--" if ref else "-", label=lab)
                if logy:
                    ax.set_yscale("log"); ax.axhline(1, color="#333333", ls=":", lw=0.8)
                ax.set_title(title, fontsize=9, loc="left")
            row[0].set_ylabel(fam, fontsize=9)
            if row[-1].get_legend_handles_labels()[0]:
                row[-1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=8)
        for ax in axes[-1]:
            ax.set_xlabel(param)
        fk = fk if isinstance(fk, tuple) else (fk,)
        tag = "_".join(f"{k}{v}" for k, v in zip(others, fk)) or "all"
        fig.tight_layout()
        fig.savefig(os.path.join(out, f"fig_vs_{param}_{tag}.png"), dpi=140)
        plt.close(fig)


def plot_zeta(rr, out, rho, solo="matched"):
    plt = _plt()
    df = rr[rr["solo"] == solo].replace([np.inf], np.nan)
    pc = df[(df["algo"] == "frco_pc") & (df["safeguard"] == "none") & (~df["label"].str.contains(r"\(ema\)"))]
    if pc["zeta"].nunique() < 2:
        return
    fr = df[(df["algo"] == "frco") & df["matched_zeta"].isna()].assign(zeta=0.0)
    pc = pd.concat([pc, fr])
    mt = df[df["matched_zeta"].notna()].assign(zeta=lambda d: d["matched_zeta"])
    mt = pd.concat([mt, fr])
    other = df[(df["algo"] == "frco_pc") & ((df["safeguard"] != "none") | df["label"].str.contains(r"\(ema\)"))]
    panels = [(f"PGi_rho{rho}_median", f"median PG_i (ρ={rho})"), (f"PGworst_rho{rho}", "worst-client PG"),
              ("final_mean_acc_pers", "final personalised acc"), ("final_disagreement", "consensus gap"),
              ("final_grad_Lt_zeta_sq", "final ‖∇L̃_ζ‖²"), ("cos_uw_tail", "cos(u_i, w_i), last 20%")]
    others = [k for k in SETTING_KEYS if k in df and df[k].astype(str).nunique() > 1]
    for fk, _ in (df.groupby(others) if others else [((), df)]):
        fk = fk if isinstance(fk, tuple) else (fk,)
        sel = lambda d: d[np.all([d[k].astype(str) == str(v) for k, v in zip(others, fk)], axis=0)] if others else d  # noqa
        fig, axes = plt.subplots(2, 3, figsize=(13, 6.6))
        for ax, (k, title) in zip(axes.ravel(), panels):
            for d, lab, c, ls, mk in [(sel(pc), "FRCO-PC(ζ)", "#f47230", "-", "o"),
                                      (sel(mt), "FRCO with λ(1−ζ)", "#257de0", "--", "s")]:
                if k not in d or d.empty:
                    continue
                g = d.groupby("zeta")[k]
                ax.errorbar(g.mean().index, g.mean().values, yerr=g.std().fillna(0).values, color=c, ls=ls,
                            marker=mk, ms=5, capsize=2, label=lab)
            sty = {"gate": ("#6a4ce2", "D"), "backtrack": ("#ec4647", "v"), "lipschitz": ("#00b894", "^"),
                   "none": ("#008a17", "s")}
            o = sel(other)
            if k in o:
                for (lbl, sg), gg in o.groupby(["label", "safeguard"]):
                    c, mk = sty.get(sg, ("#444444", "x"))
                    ax.plot([gg["zeta"].mean() + 0.015], [gg[k].mean()], mk, color=c, ms=6, label=lbl)
            if k.startswith("PG"):
                ax.axhline(1, color="#333333", ls=":", lw=0.8); ax.set_ylim(bottom=0)
            if k in ("final_disagreement", "final_grad_Lt_zeta_sq"):
                ax.set_yscale("log")
            ax.set_xlabel("ζ"); ax.set_title(title, fontsize=9, loc="left")
        h, l = [], []
        for ax in axes.ravel():
            for hh, ll in zip(*ax.get_legend_handles_labels()):
                if ll not in l:
                    h.append(hh); l.append(ll)
        fig.legend(h, l, loc="lower center", ncol=min(len(l), 4), fontsize=8)
        tag = "_".join(f"{k}{v}" for k, v in zip(others, fk)) or "all"
        fig.suptitle(f"Effect of ζ — {tag} (mean ± std over seeds)", x=0.01, ha="left", fontsize=10)
        fig.tight_layout(rect=(0, 0.08, 1, 1))
        fig.savefig(os.path.join(out, f"fig_zeta_{tag}.png"), dpi=140)
        plt.close(fig)


def plot_conflict(runs, out):
    plt = _plt()
    rs = [r for r in runs if r["family"] in ("frco", "frco_pc") and "cos_uw_boundary" in r["clients"]
          and r["cfg"].get("matched_zeta") is None]
    for key, g in _setting_groups(rs).items():
        labs = _method_order({r["label"] for r in g})
        col = _palette(labs)
        fig, ax = plt.subplots(figsize=(7, 3.6))
        for lab in labs:
            ss = [r["clients"].dropna(subset=["cos_uw_boundary"]).groupby("round")["cos_uw_boundary"].mean()
                  for r in g if r["label"] == lab]
            if ss:
                m = pd.concat(ss, axis=1).mean(axis=1)
                ax.plot(m.index, m.values, color=col[lab], label=lab)
        ax.axhline(-1, color="#333333", ls=":", lw=0.8); ax.set_ylim(-1.05, 1.05)
        ax.set_xlabel("round")
        ax.set_title("cos(∇R_i, consensus gradient) at round boundaries (Lemma 6: FRCO → −1)", fontsize=9, loc="left")
        ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(out, f"fig_conflict_{_tag(key)}.png"), dpi=140)
        plt.close(fig)


# ================================================================================== main
def main():
    p = argparse.ArgumentParser()
    p.add_argument("root")
    p.add_argument("--rho", type=float, default=0.25)
    p.add_argument("--solo", default="matched", choices=["matched", "tuned"], help="reference for tables")
    p.add_argument("--vs", nargs="*", default=None, help="swept params to plot against (auto if omitted)")
    p.add_argument("--include-partial", action="store_true")
    p.add_argument("--no-figs", action="store_true")
    a = p.parse_args()
    runs = load_runs(a.root, a.include_partial)
    print(f"[aggregate] {len(runs)} runs under {a.root} "
          f"({sum(r['status'] == 'partial' for r in runs)} partial, "
          f"{sum(r['status'] == 'diverged' for r in runs)} diverged)")
    out = os.path.join(a.root, "analysis")
    os.makedirs(out, exist_ok=True)
    for f in glob.glob(os.path.join(out, "fig_*.png")):    # no stale figures from earlier runs
        os.remove(f)
    rhos = tuple(sorted({0.5, 0.25, 0.1, a.rho}, reverse=True))
    cl, rr = compute(runs, rhos, a.rho)
    cl.to_csv(os.path.join(out, "per_client.csv"), index=False)
    rr.to_csv(os.path.join(out, "runs.csv"), index=False)
    for solo in ("matched", "tuned"):
        t = make_table(rr, a.rho, solo)
        with open(os.path.join(out, f"table_{solo}.md"), "w") as f:
            f.write(t.to_markdown(index=False))
        with open(os.path.join(out, f"table_{solo}.tex"), "w") as f:
            f.write(to_latex(t))
        if solo == a.solo:
            print(t.to_string(index=False))
    if not a.no_figs:
        plot_convergence(runs, out)
        plot_efficiency(runs, out)
        for s in ("matched", "tuned"):
            plot_pg(rr, out, a.rho, s)
        plot_fairness(cl, out)
        def swept(k):
            if k not in rr or rr[k].astype(str).nunique() < 2:
                return False
            if k in ("lam", "Gamma"):        # only if some method was run at several values
                return bool((rr.groupby("label")[k].nunique() > 1).any())
            return True
        vs = a.vs if a.vs is not None else [k for k in ["byzantine_frac", "participation", "m",
                                                         "num_clients", "E", "lam", "Gamma"] if swept(k)]
        for v in vs:
            plot_vs(rr, out, v, a.rho)
        plot_zeta(rr, out, a.rho)
        plot_conflict(runs, out)
    print(f"[aggregate] wrote {out}")


if __name__ == "__main__":
    main()
