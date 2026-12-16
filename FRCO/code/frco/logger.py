"""Crash-safe run logging.

Layout of a run directory
    meta.json          config, config hash, environment (host, GPU, torch, git), start time
    events.jsonl       start / resume / checkpoint / diverged / preempted / finished
    rounds.jsonl       one row per evaluation round (global metrics)
    clients.jsonl      one row per (evaluation round, client)
    steps.jsonl        one row per (training round, client): local-step statistics
    progress.json      heartbeat: last round, elapsed time, ETA, last metrics
    dumps/rXXXXX.npz   raw arrays from which most metrics can be recomputed later:
                       per-client test confusion matrices and calibration histograms,
                       per-client test predictions + confidences, predictions on A,
                       optional full test logits
    ckpt/latest.pt     everything needed to resume (written atomically)
    ckpt/rXXXXX.pt     optional milestone checkpoints
    *.csv              CSV copies of the JSONL streams (regenerated at checkpoints)
    final.json         written last; its presence marks the run as complete
    log.txt            stdout/stderr (appended across resumes)

Every JSONL line is flushed and fsync'ed at the end of each round, so a crash loses at
most the round in progress. On resume, rows of rounds after the checkpoint are dropped.
"""
import hashlib
import json
import os
import platform
import socket
import subprocess
import sys
import time

import numpy as np

STREAMS = ("rounds", "clients", "steps", "events")
NON_SEMANTIC = {"results_dir", "run_dir", "device", "num_workers", "eval_every", "test_every",
                "save_every", "ckpt_every", "keep_milestones", "dump_every", "dump_test_preds",
                "dump_logits_every", "dump_phi_every", "grad_norm_every", "resume", "cache_dir",
                "data_root", "data_on_device", "num_rounds", "fsync"}


def config_hash(cfg):
    sem = {k: v for k, v in cfg.items() if k not in NON_SEMANTIC}
    return hashlib.md5(json.dumps(sem, sort_keys=True, default=str).encode()).hexdigest()[:16]


def _jsonable(v):
    if isinstance(v, (np.floating,)):
        return float(v)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, np.ndarray):
        return v.tolist()
    if hasattr(v, "item") and callable(v.item):
        try:
            return v.item()
        except Exception:
            return str(v)
    return v


def atomic_write_bytes(path, data: bytes):
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def atomic_json(path, obj):
    atomic_write_bytes(path, json.dumps(obj, indent=1, default=_jsonable).encode())


def read_jsonl(path):
    rows = []
    if not os.path.exists(path):
        return rows
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:      # torn last line after a hard crash
                pass
    return rows


def env_info():
    info = dict(host=socket.gethostname(), python=sys.version.split()[0],
                platform=platform.platform(), argv=sys.argv)
    try:
        import torch
        info["torch"] = torch.__version__
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
            info["cuda"] = torch.version.cuda
    except Exception:
        pass
    try:
        here = os.path.dirname(os.path.abspath(__file__))
        info["git"] = subprocess.check_output(["git", "-C", here, "rev-parse", "HEAD"],
                                              stderr=subprocess.DEVNULL).decode().strip()
        info["git_dirty"] = bool(subprocess.check_output(
            ["git", "-C", here, "status", "--porcelain"], stderr=subprocess.DEVNULL).strip())
    except Exception:
        pass
    return info


class RunLogger:
    def __init__(self, run_dir, cfg, fsync=True):
        self.dir = run_dir
        self.fsync = fsync
        os.makedirs(run_dir, exist_ok=True)
        os.makedirs(os.path.join(run_dir, "dumps"), exist_ok=True)
        os.makedirs(os.path.join(run_dir, "ckpt"), exist_ok=True)
        self.cfg_hash = config_hash(cfg)
        meta_path = os.path.join(run_dir, "meta.json")
        if not os.path.exists(meta_path):
            atomic_json(meta_path, dict(config=cfg, config_hash=self.cfg_hash, env=env_info(),
                                        created=time.strftime("%Y-%m-%d %H:%M:%S")))
        self.files = {s: open(os.path.join(run_dir, f"{s}.jsonl"), "a") for s in STREAMS}
        self.t_start = time.time()

    # --------------------------------------------------------------------- rows
    def log(self, stream, row):
        self.files[stream].write(json.dumps({k: _jsonable(v) for k, v in row.items()},
                                            default=_jsonable) + "\n")

    def event(self, kind, **kw):
        self.log("events", dict(event=kind, time=time.strftime("%Y-%m-%d %H:%M:%S"), **kw))
        self.sync()

    def sync(self):
        for f in self.files.values():
            f.flush()
            if self.fsync:
                os.fsync(f.fileno())

    def truncate_after(self, rnd):
        """Drop rows with round > rnd (rounds re-done after resuming from a checkpoint)."""
        for s in ("rounds", "clients", "steps"):
            self.files[s].close()
            path = os.path.join(self.dir, f"{s}.jsonl")
            rows = [r for r in read_jsonl(path) if r.get("round", -1) <= rnd]
            atomic_write_bytes(path, "".join(json.dumps(r) + "\n" for r in rows).encode())
            self.files[s] = open(path, "a")
        for f in os.listdir(os.path.join(self.dir, "dumps")):
            if f.startswith("r") and f.endswith(".npz") and int(f[1:6]) > rnd:
                os.remove(os.path.join(self.dir, "dumps", f))

    # -------------------------------------------------------------------- dumps
    def dump(self, rnd, **arrays):
        path = os.path.join(self.dir, "dumps", f"r{rnd:05d}.npz")
        existing = {}
        if os.path.exists(path):
            with np.load(path) as z:
                existing = {k: z[k] for k in z.files}
        existing.update({k: np.asarray(v) for k, v in arrays.items()})
        tmp = path + ".tmp.npz"
        np.savez_compressed(tmp, **existing)
        os.replace(tmp, path)

    def progress(self, rnd, total, last):
        el = time.time() - self.t_start
        atomic_json(os.path.join(self.dir, "progress.json"),
                    dict(round=rnd, total=total, elapsed_s=el, updated=time.strftime("%H:%M:%S"),
                         last={k: _jsonable(v) for k, v in last.items()}))

    # ---------------------------------------------------------------------- csv
    def export_csv(self):
        import pandas as pd
        for s in STREAMS:
            rows = read_jsonl(os.path.join(self.dir, f"{s}.jsonl"))
            if rows:
                pd.DataFrame(rows).to_csv(os.path.join(self.dir, f"{s}.csv"), index=False)

    def close(self):
        self.sync()
        for f in self.files.values():
            f.close()
