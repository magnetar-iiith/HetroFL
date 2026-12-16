"""Recompute metrics from the raw dumps of finished (or interrupted) runs, without
re-running training. Useful when a reviewer asks for a statistic that was not tabulated.

    python -m analysis.from_dumps results/main/frco_CIFAR10_...  --metric all

Available in dumps/rXXXXX.npz (every test round):
    confusion [K,C,C]     per-client test confusion matrix
    calibration [K,15,3]  per-client (count, sum conf, sum correct) per confidence bin
    class_loss_sum [K,C]  per-client summed CE per true class
    test_pred [K,N], test_conf [K,N]   per-client top-1 prediction and confidence
    phi_A [K,m,C]         predictions on the reference set (fp16)
    agreement_A [K,K]     pairwise argmax agreement on A
    risk [K]              local risk R_i on the client's eval subset
    test_logits [K,N,C]   full logits (final round, or every dump_logits_every rounds)
r00000.npz also holds class_props [K,C], n_i [K], byzantine ids and test_y [N].
"""
import argparse
import glob
import os

import numpy as np


def load_dumps(run_dir):
    out = {}
    for f in sorted(glob.glob(os.path.join(run_dir, "dumps", "r*.npz"))):
        with np.load(f) as z:
            out[int(os.path.basename(f)[1:6])] = {k: z[k] for k in z.files}
    return out


def static_info(d):
    z = d[min(d)]
    return dict(props=z.get("class_props"), n_i=z.get("n_i"), y=z.get("test_y"),
                byz=z.get("byzantine", np.array([], int)))


# ----------------------------------------------------------------------------- metrics
def per_class_accuracy(conf):
    return np.diagonal(conf, axis1=1, axis2=2) / np.maximum(conf.sum(2), 1)


def personalised_accuracy(conf, weights):
    """Accuracy re-weighted by any per-client class weighting (e.g. label proportions)."""
    return (weights * per_class_accuracy(conf)).sum(1)


def balanced_accuracy(conf):
    return per_class_accuracy(conf).mean(1)


def ece_from_preds(pred, conf, y, bins=15):
    """ECE with any binning, from stored predictions/confidences."""
    out = []
    for p, c in zip(pred, conf.astype(float)):
        b = np.minimum((c * bins).astype(int), bins - 1)
        e = 0.0
        for k in range(bins):
            s = b == k
            if s.any():
                e += s.mean() * abs(c[s].mean() - (p[s] == y[s]).mean())
        out.append(e)
    return np.array(out)


def pairwise_test_agreement(pred):
    K = len(pred)
    return np.array([[(pred[i] == pred[j]).mean() for j in range(K)] for i in range(K)])


def ensemble_accuracy(logits, y, members=None):
    members = range(len(logits)) if members is None else members
    p = sum(np.exp(l.astype(float) - l.max(1, keepdims=True)) /
            np.exp(l.astype(float) - l.max(1, keepdims=True)).sum(1, keepdims=True) for l in logits[list(members)])
    return (p.argmax(1) == y).mean()


def consensus_gap(phi):
    phi = phi.astype(float)
    return ((phi - phi.mean(0)) ** 2).sum((1, 2))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run_dir")
    a = p.parse_args()
    d = load_dumps(a.run_dir)
    info = static_info(d)
    print(f"{len(d)} dumps: rounds {sorted(d)}")
    for r, z in sorted(d.items()):
        msg = f"r={r:4d}"
        if "confusion" in z:
            msg += f" acc_pers={personalised_accuracy(z['confusion'], info['props']).mean():.4f}"
            msg += f" balanced={balanced_accuracy(z['confusion']).mean():.4f}"
        if "test_pred" in z and info["y"] is not None:
            msg += f" ECE(10 bins)={ece_from_preds(z['test_pred'], z['test_conf'], info['y'], 10).mean():.4f}"
            A = pairwise_test_agreement(z["test_pred"])
            msg += f" test-agreement={A[np.triu_indices(len(A), 1)].mean():.4f}"
        if "phi_A" in z:
            msg += f" gap={consensus_gap(z['phi_A']).sum():.3e}"
        if "test_logits" in z:
            msg += f" ensemble={ensemble_accuracy(z['test_logits'], info['y']):.4f}"
        print(msg)


if __name__ == "__main__":
    main()
