"""Re-evaluate saved models of a run on a new metric without retraining.

    python -m analysis.eval_checkpoint results/main/<run> --which final --metric corruption
    python -m analysis.eval_checkpoint results/main/<run> --which r00100 --metric ood

Model files: final_models.pt (fp16, end of training), ckpt/latest.pt (last checkpoint),
ckpt/rXXXXX.pt (milestones from keep_milestones). Add new metrics to METRICS below.
"""
import argparse
import json
import os

import numpy as np
import torch
import torch.nn.functional as F
import yaml


def load_models(run_dir, which="final", device="cpu"):
    from frco.data import build_federated_data
    from frco.models import get_model
    with open(os.path.join(run_dir, "config.yaml")) as f:
        cfg = yaml.safe_load(f)
    cfg["data_on_device"] = False
    fed = build_federated_data(cfg, "cpu")
    models = [get_model(t, cfg["num_classes"], cfg.get("cifar_stem", True), cfg.get("feature_dim", 0))
              for t in cfg["tier_list"]]
    path = {"final": os.path.join(run_dir, "final_models.pt"),
            "latest": os.path.join(run_dir, "ckpt", "latest.pt")}.get(which, os.path.join(run_dir, "ckpt", f"{which}.pt"))
    st = torch.load(path, map_location="cpu", weights_only=False)
    states = st if isinstance(st, list) else st["models"]
    for m, s in zip(models, states):
        m.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in s.items()})
        m.to(device).eval()
    return cfg, fed, models


@torch.no_grad()
def acc_on(models, fed, x_transform=None, device="cpu"):
    accs = []
    for m in models:
        c = n = 0
        for x, y in fed.test_batches(500):
            x = x if x_transform is None else x_transform(x)
            c += (m(x.to(device)).argmax(1).cpu() == y).sum().item()
            n += len(y)
        accs.append(c / n)
    return np.array(accs)


def metric_corruption(cfg, fed, models, device):
    """Accuracy under Gaussian noise of increasing severity (robustness of personalised models)."""
    out = {}
    for sev in [0.0, 0.1, 0.2, 0.4]:
        g = torch.Generator().manual_seed(0)
        out[f"noise{sev}"] = acc_on(models, fed, lambda x: x + sev / 0.25 * torch.randn(x.shape, generator=g),
                                    device).tolist()
    return out


@torch.no_grad()
def metric_ood(cfg, fed, models, device):
    """Mean max-softmax on in-distribution test vs Gaussian-noise inputs (OOD detection proxy)."""
    x_in = next(fed.test_batches(1000))[0].to(device)
    x_out = torch.randn_like(x_in)
    return {f"client{i}": dict(msp_in=F.softmax(m(x_in), 1).max(1)[0].mean().item(),
                               msp_out=F.softmax(m(x_out), 1).max(1)[0].mean().item())
            for i, m in enumerate(models)}


METRICS = {"corruption": metric_corruption, "ood": metric_ood}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run_dir")
    p.add_argument("--which", default="final")
    p.add_argument("--metric", default="corruption", choices=list(METRICS))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    cfg, fed, models = load_models(a.run_dir, a.which, a.device)
    res = METRICS[a.metric](cfg, fed, models, a.device)
    path = os.path.join(a.run_dir, f"posthoc_{a.metric}_{a.which}.json")
    with open(path, "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1)[:2000])
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
