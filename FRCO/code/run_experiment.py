"""Run (or resume) one experiment.

    python run_experiment.py --algo frco_pc --zeta 0.5 --dataset CIFAR10 --alpha 0.1
    python run_experiment.py --config configs/default.yaml --set lr=0.3 --set E=10

Re-running the same command resumes from <run_dir>/ckpt/latest.pt if the run was
interrupted (crash, reboot, SIGTERM from a scheduler). A finished run is skipped unless
`num_rounds` was increased (it is then extended) or --fresh is given.
"""
import argparse
import json
import os
import shutil
import sys

import yaml

NAME_KEYS = {"algo", "dataset", "alpha", "num_clients", "E", "lr", "lambda", "zeta",
             "safeguard", "proj_source", "feddf_mode", "proto_weight", "seed", "tiers",
             "matched_zeta", "run_dir", "results_dir"}


def run_name(cfg, extra_keys=()):
    a = cfg["algo"]
    parts = [a, cfg["dataset"], str(cfg["tiers"]).replace(",", "-"), f"a{cfg['alpha']}",
             f"K{cfg['num_clients']}", f"E{cfg['E']}", f"lr{cfg['lr']}"]
    if a in ("frco", "frco_pc"):
        parts.append(f"lam{cfg['lambda']}")
    if a == "frco_pc":
        parts += [f"z{cfg['zeta']}", f"sg-{cfg['safeguard']}"]
        if cfg.get("proj_source", "minibatch") != "minibatch":
            parts.append(f"proj-{cfg['proj_source']}")
    if a == "feddf" and cfg.get("feddf_mode", "group_avg") != "group_avg":
        parts.append(cfg["feddf_mode"])
    for k in sorted(set(extra_keys) - NAME_KEYS):
        parts.append(f"{k}{cfg[k]}")
    parts.append(f"s{cfg['seed']}")
    return "_".join(str(p) for p in parts)


class _Tee:
    def __init__(self, path, stream):
        self.f = open(path, "a", buffering=1)
        self.s = stream

    def write(self, x):
        self.s.write(x)
        self.f.write(x)

    def flush(self):
        self.s.flush()
        self.f.flush()


def _parse_value(v):
    try:
        return yaml.safe_load(v)
    except Exception:
        return v


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/default.yaml")
    for k, t in [("algo", str), ("dataset", str), ("alpha", float), ("lam", float),
                 ("zeta", float), ("safeguard", str), ("m", int), ("E", int), ("lr", float),
                 ("num_rounds", int), ("seed", int), ("tiers", str), ("num_clients", int),
                 ("results_dir", str)]:
        p.add_argument(f"--{k}", type=t, default=None)
    p.add_argument("--set", action="append", default=[], help="key=value override")
    p.add_argument("--run_dir", default=None)
    p.add_argument("--fresh", action="store_true", help="delete an existing run dir and restart")
    a = p.parse_args()
    with open(a.config) as f:
        cfg = yaml.safe_load(f)
    for k in ["algo", "dataset", "alpha", "zeta", "safeguard", "m", "E", "lr", "num_rounds",
              "seed", "tiers", "num_clients", "results_dir"]:
        if getattr(a, k) is not None:
            cfg[k] = getattr(a, k)
    if a.lam is not None:
        cfg["lambda"] = a.lam
    for s in a.set:
        k, v = s.split("=", 1)
        cfg[k] = _parse_value(v)
    if a.run_dir:
        cfg["run_dir"] = a.run_dir
    return cfg, a.fresh


def main(cfg=None, fresh=False):
    if cfg is None:
        cfg, fresh = parse_args()
    if cfg.get("Gamma") is not None:          # total coupling Gamma = K*lambda (Sec. 5.5: lambda ~ 1/K)
        cfg["lambda"] = float(cfg["Gamma"]) / cfg["num_clients"]
    run_dir = cfg.get("run_dir") or os.path.join(cfg["results_dir"], run_name(cfg))
    cfg["run_dir"] = run_dir
    if fresh and os.path.exists(run_dir):
        shutil.rmtree(run_dir)
    fin = os.path.join(run_dir, "final.json")
    if os.path.exists(fin):
        with open(fin) as f:
            done = json.load(f)
        if done.get("status") in ("done", "diverged") and done.get("rounds", 0) >= cfg["num_rounds"]:
            print(f"[run] {run_dir} already finished ({done['status']}); use --fresh to rerun")
            return run_dir
        os.remove(fin)                       # extend a finished run to more rounds
    os.makedirs(run_dir, exist_ok=True)
    sys.stdout = _Tee(os.path.join(run_dir, "log.txt"), sys.__stdout__)
    sys.stderr = _Tee(os.path.join(run_dir, "log.txt"), sys.__stderr__)

    import torch
    from frco.algorithms import get_algorithm
    from frco.data import build_federated_data
    from frco.logger import RunLogger
    from frco.models import assign_tiers, get_model
    from frco.utils import get_device, num_params, set_seed

    device = get_device(cfg.get("device", "auto"))
    if cfg.get("deterministic", False):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    set_seed(cfg["seed"])
    fed = build_federated_data(cfg, device)
    tiers = assign_tiers(cfg["num_clients"], cfg["tiers"], cfg.get("tier_layout", "blocks"))
    set_seed(cfg["seed"])                    # identical Theta^0 for every algorithm
    models = [get_model(t, fed.num_classes, cfg.get("cifar_stem", True),
                        cfg.get("feature_dim", 0)).to(device) for t in tiers]
    cfg_out = dict(cfg, num_classes=fed.num_classes, tier_list=tiers,
                   client_sizes=[fed.n(i) for i in range(len(tiers))],
                   client_params=[num_params(m) for m in models])
    with open(os.path.join(run_dir, "config.yaml"), "w") as f:
        yaml.safe_dump(cfg_out, f, sort_keys=False)
    logger = RunLogger(run_dir, {k: v for k, v in cfg.items()}, fsync=cfg.get("fsync", True))
    print(f"[run] {run_dir} | device={device} | sizes={cfg_out['client_sizes']}")
    print(f"[run] tiers={tiers}")
    set_seed(cfg["seed"] + 1)
    algo = get_algorithm(cfg["algo"], models, fed, cfg, tiers, device, run_dir, logger)
    algo.run()
    return run_dir


if __name__ == "__main__":
    main()
