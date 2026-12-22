"""Common machinery for all federated algorithms.

Units. Every method moves client i with step `lr` (= eta) along a direction whose risk
part is  u_i = (1/K)(grad CE(minibatch) + weight_decay * theta_i), i.e. the same
effective risk step eta/K for every method (the matched comparison of Theorem 9).
Method-specific regularisers are added to the CE inside the same (1/K)-scaled step.
Server-side or public-data distillation steps (FedDF, FedMD, DS-FL, KT-pFL) use their own
optimiser (`distill_*`), as in the original papers.

Each round t
  1. seeds: torch global RNG <- f(seed, t); client batches <- f(seed, i, t)
  2. active clients sampled with rate `participation` (f(seed, t))
  3. self.round(t)  (method specific)
  4. evaluation / dumps / checkpoint at the configured intervals
"""
import json
import math
import os
import signal
import time

import numpy as np
import torch
import torch.nn.functional as F

from ..data import _seed
from ..logger import atomic_json, read_jsonl
from ..models import count_macs
from ..utils import add_flat_, flat_grad, flat_params, num_params, ref_mode, trainable_params

_STOP = {"flag": False}


def _on_signal(signum, frame):        # SIGTERM / SIGINT / SIGUSR1: finish round, checkpoint, exit
    _STOP["flag"] = True
    print(f"[signal] {signum} received: checkpointing after this round", flush=True)


class FLAlgorithm:
    name = "base"
    uses_consensus = False
    needs_common_features = False

    def __init__(self, models, fed, cfg, tiers, device, run_dir, logger):
        self.models, self.fed, self.cfg = models, fed, cfg
        self.tiers, self.device, self.run_dir, self.log = tiers, device, run_dir, logger
        self.K = len(models)
        self.C = fed.num_classes
        self.lr = float(cfg["lr"])
        self.lr_i = np.full(len(models), self.lr)     # per-client step (FRCO family may lower it)
        self.E = int(cfg["E"])
        self.B = int(cfg["batch_size"])
        self.wd = float(cfg.get("weight_decay", 0.0))
        self.momentum = float(cfg.get("momentum", 0.0))
        self.max_update_norm = float(cfg.get("max_update_norm", 0.0) or 0.0)
        self.lam = float(cfg.get("lambda", 0.0))
        self.zeta = float(cfg.get("zeta", 0.0))
        self.bn_mode = cfg.get("ref_bn_mode", "batch")
        self.reduction = cfg.get("penalty_reduction", "sum")
        self.ref = fed.ref_x.to(device)
        self.m = self.ref.shape[0]
        self.params = [trainable_params(m) for m in models]
        self.d = [num_params(m) for m in models]
        self.n_i = np.array([fed.n(i) for i in range(self.K)])
        self.mom_buf = [None] * self.K
        self.macs = [count_macs(m) for m in models]
        self.cost = np.zeros((self.K, 2))          # cumulative (forward, backward) sample passes
        self.extra_gflops = np.zeros(self.K)       # client compute outside the main model (FML meme)
        self.server_gflops = 0.0                   # server compute (FedDF distillation, FRCO phi eval)
        self.comm_up = self.comm_down = 0.0
        self.active = list(range(self.K))
        self.round_no = 0
        self.status = "running"
        self._stats = {}
        self._last_psi = None
        self._last_Lt = 0.0
        self.t_round = 0
        if self.needs_common_features and len({m.feat_dim for m in models}) > 1:
            raise ValueError(f"{self.name} needs a common feature width: set feature_dim > 0")
        # ---- Byzantine clients -----------------------------------------------------------
        byz = cfg.get("byzantine_frac", 0.0) or 0.0
        nb = int(round(byz * self.K))
        rng = np.random.default_rng(_seed(cfg["seed"], 777))
        self.byzantine = sorted(rng.choice(self.K, nb, replace=False).tolist()) if nb else []
        self.byz_mode = cfg.get("byzantine_mode", "noise")
        self.byz_scale = float(cfg.get("byzantine_scale", 1.0))
        if self.byzantine and self.byz_mode == "flip":
            fed.label_map = [None] * self.K
            for i in self.byzantine:
                fed.label_map[i] = (torch.arange(self.C) + 1) % self.C
        self.honest = [i for i in range(self.K) if i not in self.byzantine]

    # =========================================================================== primitives
    def batch(self, i, gen):
        x, y = self.fed.batch(i, gen, self.B)
        return x.to(self.device, non_blocking=True), y.to(self.device, non_blocking=True)

    def client_gen(self, i, t):
        return torch.Generator().manual_seed(_seed(self.cfg["seed"], i, t, 11))

    def count(self, i, fwd=0, bwd=0):
        self.cost[i] += (fwd, bwd)

    def stat(self, i, **kv):
        """Accumulate per-(round, client) statistics (averaged when flushed)."""
        d = self._stats.setdefault(i, {})
        for k, v in kv.items():
            s, n = d.get(k, (0.0, 0))
            d[k] = (s + float(v), n + 1)

    def risk_loss_grad(self, i, x, y, extra=None):
        """Flat gradient of (CE + extra(logits, feats, y)) and the scalar values."""
        model = self.models[i]
        model.train()
        logits, feats = model(x, return_features=True)
        ce = F.cross_entropy(logits, y)
        loss = ce
        reg = None
        if extra is not None:
            reg = extra(logits, feats, y)
            if reg is not None:
                loss = ce + reg
        g = flat_grad(loss, self.params[i])
        self.count(i, len(x), len(x))
        return g, ce.item(), (reg.item() if reg is not None else 0.0)

    def risk_direction(self, i, x, y, extra=None):
        """u_i = (1/K)(grad(CE + extra) + wd*theta)."""
        g, ce, reg = self.risk_loss_grad(i, x, y, extra)
        if self.wd > 0:
            g = g + self.wd * flat_params(self.params[i])
        return g / self.K, ce, reg

    def step(self, i, direction):
        if self.momentum > 0:
            if self.mom_buf[i] is None:
                self.mom_buf[i] = torch.zeros_like(direction)
            self.mom_buf[i].mul_(self.momentum).add_(direction)
            direction = self.mom_buf[i]
        if self.max_update_norm > 0:
            n = direction.norm()
            if n > self.max_update_norm:
                direction = direction * (self.max_update_norm / n)
        add_flat_(self.params[i], direction, -self.lr_i[i])

    def local_train(self, i, t, n_steps=None, extra=None):
        """Standard local SGD on CE (+ optional regulariser) with the matched step."""
        gen = self.client_gen(i, t)
        for _ in range(self.E if n_steps is None else n_steps):
            x, y = self.batch(i, gen)
            u, ce, reg = self.risk_direction(i, x, y, extra)
            self.step(i, u)
            self.stat(i, ce=ce, reg=reg, u_norm=u.norm().item())

    def penalty_scale(self):
        return 1.0 / self.m if self.reduction == "mean" else 1.0

    def phi(self, i, inputs=None):
        """Prediction map phi_i(theta_i) on A (differentiable; deterministic mode)."""
        with ref_mode(self.models[i], self.bn_mode):
            return self.models[i](self.ref if inputs is None else inputs)

    @torch.no_grad()
    def all_phis(self, clients=None):
        return [self.phi(i) for i in (range(self.K) if clients is None else clients)]

    @torch.no_grad()
    def ref_outputs(self, i, idx=None, features=False):
        """Eval-mode logits (and features) of client i on A (or a subset)."""
        m = self.models[i]
        m.eval()
        x = self.ref if idx is None else self.ref[idx]
        out = []
        for s in range(0, len(x), 500):
            out.append(m(x[s:s + 500], return_features=features))
        self.count(i, len(x), 0)
        if features:
            return torch.cat([o[0] for o in out]), torch.cat([o[1] for o in out])
        return torch.cat(out)

    def distill(self, i, t, target_fn, steps, lr, bs, loss="kl", T=1.0, idx_pool=None, server=False):
        """Train client i on the public set towards target_fn(idx) (separate Adam optimiser).
        loss: kl (soft labels, temperature T), ce_soft, l1 or mse (on logits)."""
        model = self.models[i]
        opt = torch.optim.Adam(model.parameters(), lr=lr)
        gen = torch.Generator().manual_seed(_seed(self.cfg["seed"], i, t, 23))
        pool = torch.arange(self.m) if idx_pool is None else idx_pool.cpu()
        model.train()
        tot = 0.0
        for _ in range(steps):
            idx = pool[torch.randperm(len(pool), generator=gen)[:bs]].to(self.device)
            out = model(self.ref[idx])
            tgt = target_fn(idx)
            if loss == "kl":
                l = F.kl_div(F.log_softmax(out / T, 1), tgt, reduction="batchmean") * T * T
            elif loss == "ce_soft":
                l = -(tgt * F.log_softmax(out, 1)).sum(1).mean()
            elif loss == "l1":
                l = (out - tgt).abs().mean()
            else:
                l = ((out - tgt) ** 2).mean()
            opt.zero_grad()
            l.backward()
            opt.step()
            if server:
                self.server_gflops += 2 * self.macs[i] * 3 * len(idx) / 1e9
            else:
                self.count(i, len(idx), len(idx))
            tot += l.item()
        self.mom_buf[i] = None
        self.stat(i, distill_loss=tot / max(steps, 1))

    # ---------------------------------------------------------------- uploads / comm
    def upload(self, i, x):
        """What the server receives from client i. Byzantine clients corrupt it
        (byzantine_mode noise | negate); with 'flip' they upload honestly but train on
        permuted labels."""
        if i in self.byzantine and self.byz_mode in ("noise", "negate"):
            g = torch.Generator(device="cpu").manual_seed(_seed(self.cfg["seed"], i, self.round_no, 5))
            if self.byz_mode == "noise":
                z = torch.randn(x.shape, generator=g).to(x.device, x.dtype)
                return z * (x.float().std() + 1e-8) * self.byz_scale + x.float().mean()
            return -self.byz_scale * x
        return x

    def upload_state(self, i, sd):
        if i in self.byzantine and self.byz_mode in ("noise", "negate"):
            return {k: (self.upload(i, v) if v.dtype.is_floating_point else v) for k, v in sd.items()}
        return sd

    def comm(self, up_floats=0, down_floats=0):
        self.comm_up += 4.0 * up_floats
        self.comm_down += 4.0 * down_floats

    # ======================================================================== protocol
    def round(self, t):
        raise NotImplementedError

    def extra_state(self):
        """Method-specific server/client state for checkpoints (override)."""
        return {}

    def load_extra_state(self, s):
        pass

    # =========================================================================== warmup
    def warmup(self):
        W = int(self.cfg.get("warmup_rounds", 0))
        if W <= 0:
            return
        keys = ["dataset", "alpha", "partition", "num_clients", "tiers", "tier_layout", "seed", "m",
                "ref_source", "lr", "E", "batch_size", "weight_decay", "warmup_rounds",
                "cifar_stem", "feature_dim", "byzantine_frac", "byzantine_mode"]
        import hashlib
        h = hashlib.md5(json.dumps({k: self.cfg.get(k) for k in keys}, sort_keys=True,
                                   default=str).encode()).hexdigest()[:12]
        path = os.path.join(self.cfg.get("cache_dir", "cache"), f"warmup_{h}.pt")
        if os.path.exists(path):
            for mdl, s in zip(self.models, torch.load(path, map_location=self.device)):
                mdl.load_state_dict(s)
        else:
            for w in range(W):
                for i in range(self.K):
                    gen = self.client_gen(i, -1 - w)
                    for _ in range(self.E):
                        x, y = self.batch(i, gen)
                        u, _, _ = self.risk_direction(i, x, y)
                        add_flat_(self.params[i], u, -self.lr)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            torch.save([m.state_dict() for m in self.models], path + ".tmp")
            os.replace(path + ".tmp", path)
        self.cost[:] = 0
        self.log.event("warmup", rounds=W, cache=path)

    # ====================================================================== checkpoint
    def _ckpt_path(self, name="latest"):
        return os.path.join(self.run_dir, "ckpt", f"{name}.pt")

    def save_checkpoint(self, t, milestone=False):
        state = dict(round=t, config_hash=self.log.cfg_hash, status=self.status,
                     models=[m.state_dict() for m in self.models],
                     mom_buf=self.mom_buf, cost=self.cost, comm=(self.comm_up, self.comm_down),
                     extra_gflops=self.extra_gflops, server_gflops=self.server_gflops, lr_i=self.lr_i,
                     last_psi=self._last_psi, extra=self.extra_state(),
                     rng=dict(torch=torch.get_rng_state(), numpy=np.random.get_state(),
                              cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None))
        path = self._ckpt_path()
        torch.save(state, path + ".tmp")
        os.replace(path + ".tmp", path)
        if milestone:
            half = dict(round=t, models=[{k: (v.half() if v.is_floating_point() else v)
                                          for k, v in m.state_dict().items()} for m in self.models])
            torch.save(half, self._ckpt_path(f"r{t:05d}"))
        self.log.export_csv()
        self.log.event("checkpoint", round=t, milestone=milestone)

    def try_resume(self):
        path = self._ckpt_path()
        if not self.cfg.get("resume", True) or not os.path.exists(path):
            return 0
        st = torch.load(path, map_location=self.device, weights_only=False)
        if st["config_hash"] != self.log.cfg_hash:
            raise RuntimeError(f"checkpoint {path} was written with a different config "
                               f"({st['config_hash']} != {self.log.cfg_hash}); use --fresh")
        for m, s in zip(self.models, st["models"]):
            m.load_state_dict(s)
        self.mom_buf = st["mom_buf"]
        self.cost = st["cost"]
        self.comm_up, self.comm_down = st["comm"]
        self.extra_gflops, self.server_gflops = st["extra_gflops"], st["server_gflops"]
        self.lr_i = st.get("lr_i", self.lr_i)
        self._last_psi = st["last_psi"]
        self.load_extra_state(st["extra"])
        torch.set_rng_state(st["rng"]["torch"])
        np.random.set_state(st["rng"]["numpy"])
        t = int(st["round"])
        self.log.truncate_after(t)
        self.log.event("resume", round=t)
        print(f"[resume] from round {t}", flush=True)
        return t

    # ============================================================================= run
    def run(self):
        for s in (signal.SIGTERM, signal.SIGINT, getattr(signal, "SIGUSR1", None)):
            if s is not None:
                try:
                    signal.signal(s, _on_signal)
                except ValueError:       # not in main thread (e.g. tests)
                    pass
        c = self.cfg
        T = int(c["num_rounds"])
        ev, tv = int(c.get("eval_every", 1)), int(c.get("test_every", 5))
        ck = int(c.get("ckpt_every", 5))
        miles = set(int(x) for x in (c.get("keep_milestones") or []))
        part = float(c.get("participation", 1.0))
        t0 = self.try_resume()
        self.round_no = t0
        if t0 == 0:
            self.log.event("start", algo=self.name, byzantine=self.byzantine)
            self.warmup()
            self.evaluate(0, with_test=True)
            self.save_checkpoint(0)
        for t in range(t0 + 1, T + 1):
            self.round_no = t
            torch.manual_seed(_seed(c["seed"], t, 101))
            if part < 1.0:
                g = np.random.default_rng(_seed(c["seed"], t, 202))
                k = max(1, int(round(part * self.K)))
                self.active = sorted(g.choice(self.K, k, replace=False).tolist())
            tic = time.time()
            self.round(t)
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            self.t_round = time.time() - tic
            for i, d in self._stats.items():
                self.log.log("steps", dict(round=t, client=i, tier=self.tiers[i], active=True,
                                           **{k: s / n for k, (s, n) in d.items()}))
            self._stats = {}
            diverged = not self._finite()
            if t % ev == 0 or t == T or diverged or _STOP["flag"]:
                self.evaluate(t, with_test=(t % tv == 0 or t == T) and not diverged)
                diverged = diverged or not np.isfinite(self._last_Lt)   # e.g. overflowing logits
            self.log.sync()
            if diverged:
                self.status = "diverged"
                self.log.event("diverged", round=t)
                print(f"[{self.name}] diverged at round {t} (reduce lr or lambda)", flush=True)
                break
            if t % ck == 0 or t in miles or _STOP["flag"]:
                self.save_checkpoint(t, milestone=t in miles)
            if _STOP["flag"]:
                self.status = "preempted"
                self.log.event("preempted", round=t)
                self.log.close()
                raise SystemExit(143)
        if self.status == "running":
            self.status = "done"
        self.finish()

    def finish(self):
        T = self.round_no
        if self.cfg.get("save_final_models", True):
            torch.save([{k: (v.half() if v.is_floating_point() else v) for k, v in m.state_dict().items()}
                        for m in self.models], os.path.join(self.run_dir, "final_models.pt"))
        self.save_checkpoint(T)
        rows = read_jsonl(os.path.join(self.run_dir, "rounds.jsonl"))
        last = rows[-1] if rows else {}
        last_test = [r for r in rows if r.get("mean_acc_pers") is not None]
        summary = dict(status=self.status, rounds=T, algo=self.name, **last)
        if last_test:
            summary.update({f"final_{k}": v for k, v in last_test[-1].items()
                            if k.startswith(("mean_acc", "min_acc", "ens_acc", "acc_", "fair", "ece"))})
            summary["best_mean_acc_pers"] = max(r["mean_acc_pers"] for r in last_test)
        self.log.event("finished", status=self.status, round=T)
        self.log.export_csv()
        atomic_json(os.path.join(self.run_dir, "final.json"), summary)
        self.log.close()

    def _finite(self):
        return all(torch.isfinite(p).all() for ps in self.params for p in ps)

    # ======================================================================== evaluate
    @torch.no_grad()
    def _local_risk(self, i):
        model = self.models[i]
        model.eval()
        loss, correct, n = 0.0, 0, 0
        for x, y in self.fed.eval_batches(i):
            x, y = x.to(self.device), y.to(self.device)
            out = model(x)
            loss += F.cross_entropy(out, y, reduction="sum").item()
            correct += (out.argmax(1) == y).sum().item()
            n += len(y)
        return loss / n, correct / n

    @torch.no_grad()
    def _test_eval(self, want_logits=False, nbins=15):
        """Per-client confusion matrices, calibration histograms, per-class CE, predictions."""
        K, C = self.K, self.C
        conf = np.zeros((K, C, C), np.int64)
        cal = np.zeros((K, nbins, 3))            # count, sum confidence, sum correct
        lsum = np.zeros((K, C))
        preds, confs, logits_all = [[] for _ in range(K)], [[] for _ in range(K)], [[] for _ in range(K)]
        ens_correct, n = 0, 0
        for m in self.models:
            m.eval()
        for x, y in self.fed.test_batches():
            x, y = x.to(self.device), y.to(self.device)
            yc = y.cpu().numpy()
            ens = 0
            for i, m in enumerate(self.models):
                out = m(x)
                ens = ens + F.softmax(out, 1)
                p = F.softmax(out, 1)
                cf, pr = p.max(1)
                prn, cfn = pr.cpu().numpy(), np.nan_to_num(cf.cpu().numpy())
                np.add.at(conf[i], (yc, prn), 1)
                b = np.minimum((cfn * nbins).astype(int), nbins - 1)
                np.add.at(cal[i], (b, 0), 1)
                np.add.at(cal[i], (b, 1), cfn)
                np.add.at(cal[i], (b, 2), (prn == yc).astype(float))
                ce = F.cross_entropy(out, y, reduction="none").cpu().numpy()
                lsum[i] += np.bincount(yc, weights=ce, minlength=C)
                preds[i].append(prn.astype(np.int16)); confs[i].append(cfn.astype(np.float16))
                if want_logits:
                    logits_all[i].append(out.half().cpu().numpy())
            ens_correct += (ens.argmax(1) == y).sum().item()
            n += len(y)
        out = dict(conf=conf, cal=cal, lsum=lsum, ens_acc=ens_correct / n,
                   preds=np.stack([np.concatenate(p) for p in preds]),
                   confs=np.stack([np.concatenate(c) for c in confs]))
        if want_logits:
            out["logits"] = np.stack([np.concatenate(l) for l in logits_all])
        return out

    def _grad_diagnostics(self, psi):
        """Full eval-subset gradient of Lt at the round boundary: grad_i Lt = u_i + w_i."""
        out = []
        for i, model in enumerate(self.models):
            params = self.params[i]
            n = len(self.fed.client_eval_idx[i])
            u = torch.zeros(self.d[i], device=self.device)
            with ref_mode(model, self.bn_mode):
                for x, y in self.fed.eval_batches(i, 256):
                    x, y = x.to(self.device), y.to(self.device)
                    u += flat_grad(F.cross_entropy(model(x), y, reduction="sum") / n, params)
            if self.wd > 0:
                u += self.wd * flat_params(params)
            u /= self.K
            diff = self.phi(i) - psi
            w = flat_grad(0.5 * self.lam * self.penalty_scale() * (diff ** 2).sum(), params)
            out.append((u, w))
        return out

    def evaluate(self, t, with_test=False):
        tic = time.time()
        c, K, C = self.cfg, self.K, self.C
        risks = [self._local_risk(i) for i in range(K)]
        R = np.array([r[0] for r in risks])
        phis = self.all_phis()
        P = torch.stack(phis)
        psi = P.mean(0)
        dis_i = ((P - psi) ** 2).sum((1, 2)).cpu().numpy() * self.penalty_scale()
        disagree = float(dis_i.sum())
        Lt = R.mean() + 0.5 * self.lam * disagree
        self._last_Lt = Lt
        drift = (float(((psi - self._last_psi) ** 2).sum()) * self.penalty_scale()
                 if self._last_psi is not None else float("nan"))
        self._last_psi = psi
        am = P.argmax(2)                                           # [K, m]
        agree = (am[:, None, :] == am[None, :, :]).float().mean(2).cpu().numpy()
        H = self.honest
        gflops = 2 * np.array(self.macs) * (self.cost[:, 0] + 2 * self.cost[:, 1]) / 1e9 + self.extra_gflops
        row = dict(round=t, Lt=Lt, mean_risk=R.mean(), max_risk=R.max(),
                   honest_mean_risk=R[H].mean(), disagreement=disagree, psi_drift=drift,
                   agreement_on_A=float(agree[np.triu_indices(K, 1)].mean()),
                   mean_local_acc=float(np.mean([r[1] for r in risks])),
                   comm_up_bytes=self.comm_up, comm_down_bytes=self.comm_down,
                   comm_bytes_cum=self.comm_up + self.comm_down,
                   comm_bytes_cum_if_predictions=getattr(self, "comm_pred_alt", float("nan")),
                   client_gflops_cum=float(gflops.sum()), client_gflops_max=float(gflops.max()),
                   server_gflops_cum=self.server_gflops,
                   round_time=self.t_round, wall=time.time() - self.log.t_start,
                   gpu_mem_gb=(torch.cuda.max_memory_allocated() / 1e9
                               if self.device.type == "cuda" else 0.0))
        crow = [dict(round=t, client=i, tier=self.tiers[i], n_i=int(self.n_i[i]),
                     byzantine=i in self.byzantine, risk=risks[i][0], local_acc=risks[i][1],
                     disagreement_i=float(dis_i[i]), gflops_cum=float(gflops[i]),
                     lr_i=float(self.lr_i[i]))
                for i in range(K)]

        ge = int(c.get("grad_norm_every", 5))
        if c.get("track_grad_norm", True) and self.lam > 0 and (t % ge == 0 or with_test):
            with torch.enable_grad():
                uw = self._grad_diagnostics(psi)
            row["grad_Lt_sq"] = sum(((u + w) ** 2).sum().item() for u, w in uw)
            row["grad_Lt_zeta_sq"] = sum(((u + (1 - self.zeta) * w) ** 2).sum().item() for u, w in uw)
            row["grad_risk_sq"] = sum((u ** 2).sum().item() for u, _ in uw)
            for i, (u, w) in enumerate(uw):
                crow[i].update(grad_u_norm=u.norm().item(), grad_w_norm=w.norm().item(),
                               cos_uw_boundary=(u @ w / (u.norm() * w.norm() + 1e-12)).item())

        dumps = {}
        if with_test:
            dl = int(c.get("dump_logits_every", 0) or 0)
            want_logits = (dl > 0 and t % dl == 0) or (t == int(c["num_rounds"]) and c.get("dump_final_logits", True))
            ts = self._test_eval(want_logits)
            conf = ts["conf"]
            cnt = np.maximum(conf.sum(2), 1)                       # [K, C]
            acc_c = np.diagonal(conf, axis1=1, axis2=2) / cnt
            Pp = self.fed.client_class_props
            acc_pers = (Pp * acc_c).sum(1)
            acc_glob = np.diagonal(conf, axis1=1, axis2=2).sum(1) / conf.sum((1, 2))
            loss_pers = (Pp * ts["lsum"] / cnt).sum(1)
            cal = ts["cal"]
            ece = (np.abs(cal[:, :, 1] - cal[:, :, 2]).sum(1)) / np.maximum(cal[:, :, 0].sum(1), 1)
            # per-client accuracy on the classes it actually holds (>= 1% of its data)
            own = Pp >= 0.01
            acc_own = (acc_c * own).sum(1) / np.maximum(own.sum(1), 1)
            ah = acc_pers[H]
            jain = float(ah.sum() ** 2 / (len(ah) * (ah ** 2).sum() + 1e-12))
            row.update(ens_acc=ts["ens_acc"], mean_acc_global=acc_glob[H].mean(),
                       mean_acc_pers=ah.mean(), min_acc_pers=ah.min(),
                       p10_acc_pers=float(np.percentile(ah, 10)), std_acc_pers=float(ah.std()),
                       fairness_jain=jain, mean_acc_balanced=acc_c[H].mean(),
                       mean_acc_own_classes=acc_own[H].mean(),
                       mean_loss_pers=loss_pers[H].mean(), ece_mean=ece[H].mean())
            for tier in sorted(set(self.tiers)):
                idx = [i for i in H if self.tiers[i] == tier]
                if idx:
                    row[f"acc_pers_{tier}"] = acc_pers[idx].mean()
            for i in range(K):
                crow[i].update(acc_global=acc_glob[i], acc_pers=acc_pers[i], loss_pers=loss_pers[i],
                               acc_own_classes=acc_own[i], worst_class_acc=float(acc_c[i].min()),
                               ece=ece[i])
            dumps.update(confusion=conf.astype(np.int32), calibration=cal.astype(np.float32),
                         class_loss_sum=ts["lsum"].astype(np.float32))
            if c.get("dump_test_preds", True):
                dumps.update(test_pred=ts["preds"], test_conf=ts["confs"])
            if "logits" in ts:
                dumps["test_logits"] = ts["logits"]
        dp = int(c.get("dump_phi_every", 0) or c.get("test_every", 5))
        if t % dp == 0 or with_test:
            dumps.update(phi_A=P.half().cpu().numpy(), agreement_A=agree.astype(np.float32),
                         risk=R.astype(np.float32))
        if dumps:
            if t == 0:
                dumps.update(class_props=self.fed.client_class_props, n_i=self.n_i,
                             byzantine=np.array(self.byzantine, dtype=np.int64),
                             test_y=self.fed.test_y.cpu().numpy().astype(np.int16))
            self.log.dump(t, **dumps)
        row["eval_time"] = time.time() - tic
        self.log.log("rounds", row)
        for r in crow:
            self.log.log("clients", r)
        self.log.progress(t, int(c["num_rounds"]), {k: row[k] for k in
                          ("Lt", "mean_risk", "mean_acc_pers", "comm_bytes_cum") if k in row})
        msg = f"[{self.name}] t={t:4d} Lt={Lt:.4f} risk={R.mean():.4f} D={disagree:.3e}"
        if "grad_Lt_sq" in row:
            msg += f" |gLt|^2={row['grad_Lt_sq']:.3e}"
        if with_test:
            msg += f" acc_pers={row['mean_acc_pers']:.4f} ens={row['ens_acc']:.4f}"
        msg += f" ({self.t_round:.1f}s/round)"
        print(msg, flush=True)
