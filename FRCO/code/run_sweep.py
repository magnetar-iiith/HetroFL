"""Expand a sweep file into runs and execute them (resumable, parallel, shardable).

    python run_sweep.py configs/sweeps/main.yaml --dry-run
    python run_sweep.py configs/sweeps/zeta.yaml --jobs 4 --gpus 0,1,2,3
    python run_sweep.py configs/sweeps/zeta.yaml --shard 0/8      # cluster array job

Sweep file format
    name: zeta
    base: configs/default.yaml        # optional, default configs/default.yaml
    fixed:   {key: value, ...}        # applied to every run
    grid:    {key: [v1, v2], ...}     # cartesian product, crossed with every variant
    variants:                         # one entry per method; list values expand too
      - {algo: local_only}
      - {algo: frco_pc, zeta: [0.25, 0.5, 1.0], safeguard: none}
      - {algo: frco, matched_zeta: [0.25, 0.5]}   # FRCO with lambda*(1-zeta), Thm 7(c)
"""
import argparse
import json
import itertools
import os
import subprocess
import sys
import time

import yaml

from run_experiment import run_name


def _product(d):
    keys = list(d)
    vals = [v if isinstance(v, list) else [v] for v in d.values()]
    for combo in itertools.product(*vals):
        yield dict(zip(keys, combo))


def expand(sweep):
    with open(sweep.get("base", "configs/default.yaml")) as f:
        base = yaml.safe_load(f)
    base.update(sweep.get("fixed", {}))
    base["results_dir"] = os.path.join(base.get("results_dir", "results"), sweep["name"])
    runs, seen = [], set()
    varied = set(sweep.get("grid", {}))
    for var in sweep["variants"]:
        varied |= set(var)
    for g in _product(sweep.get("grid", {})):
        for var in sweep["variants"]:
            for v in _product(var):
                cfg = dict(base, **g)
                mz = v.pop("matched_zeta", None)
                cfg.update(v)
                if not cfg.get("byzantine_frac"):     # attack mode is irrelevant without attackers
                    cfg["byzantine_mode"] = base.get("byzantine_mode", "noise")
                if cfg.get("Gamma") is not None:
                    cfg["lambda"] = float(cfg["Gamma"]) / cfg["num_clients"]
                if mz is not None:          # FRCO run with the endpoint weight of PC(zeta)
                    cfg["lambda"] = round(float(cfg["lambda"]) * (1 - float(mz)), 12)
                    cfg["matched_zeta"] = float(mz)
                rd = os.path.join(cfg["results_dir"], run_name(cfg, [k for k in varied if cfg.get(k) != base.get(k)]))
                if rd in seen:
                    continue
                seen.add(rd)
                cfg["run_dir"] = rd
                runs.append(cfg)
    return runs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("sweep")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--gpus", default="")
    p.add_argument("--shard", default="0/1")
    p.add_argument("--force", action="store_true", help="re-run finished runs")
    args = p.parse_args()
    with open(args.sweep) as f:
        sweep = yaml.safe_load(f)
    runs = expand(sweep)
    k, n = map(int, args.shard.split("/"))
    runs = runs[k::n]
    def finished(r):
        fp = os.path.join(r["run_dir"], "final.json")
        if not os.path.exists(fp):
            return False
        with open(fp) as f:
            d = json.load(f)
        return d.get("status") in ("done", "diverged") and d.get("rounds", 0) >= r["num_rounds"]
    todo = [r for r in runs if args.force or not finished(r)]
    print(f"[sweep] {sweep['name']}: {len(runs)} runs in shard, {len(todo)} to do")
    if args.dry_run:
        try:
            for r in todo:
                print("  ", r["run_dir"])
        except BrokenPipeError:
            pass
        return

    cfg_dir = os.path.join("cache", "sweep_cfgs")
    os.makedirs(cfg_dir, exist_ok=True)
    gpus = [g for g in args.gpus.split(",") if g] or [None]
    running = []
    for j, cfg in enumerate(todo):
        while len(running) >= args.jobs:
            running = [(pr, s) for pr, s in running if pr.poll() is None]
            time.sleep(2)
        path = os.path.join(cfg_dir, os.path.basename(cfg["run_dir"]) + ".yaml")
        with open(path, "w") as f:
            yaml.safe_dump(cfg, f)
        env = dict(os.environ)
        slot = gpus[j % len(gpus)]
        if slot is not None:
            env["CUDA_VISIBLE_DEVICES"] = slot
        os.makedirs(cfg["run_dir"], exist_ok=True)
        log = open(os.path.join(os.path.dirname(cfg["run_dir"]) or ".", ".sweep_" + os.path.basename(cfg["run_dir"]) + ".out"), "a")
        cmd = [sys.executable, "run_experiment.py", "--config", path, "--run_dir", cfg["run_dir"]]
        if args.force:
            cmd.append("--fresh")
        print(f"[sweep] ({j + 1}/{len(todo)}) {cfg['run_dir']}", flush=True)
        if args.jobs == 1:
            subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
        else:
            running.append((subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT), cfg))
    for pr, _ in running:
        pr.wait()
    print("[sweep] done")


if __name__ == "__main__":
    main()
