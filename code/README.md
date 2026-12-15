# FRCO: Functional Regularized Consensus Optimization

Experimental codebase for **"Functional Regularized Consensus Optimization for
Model-Heterogeneous Federated Learning"** (AISTATS 2027 submission).

## Setup

```bash
pip install torch torchvision pyyaml numpy
```

Requires PyTorch ≥ 2.0 with CUDA support for GPU training.

## Quick Start

```bash
# Run FRCO with default settings (CIFAR-10, α=0.5, λ=1.0, m=500)
python run_experiment.py

# Run with command-line overrides
python run_experiment.py --algo frco --dataset CIFAR100 --alpha 0.1 --lam 0.5

# Run a baseline
python run_experiment.py --algo feddf --dataset CIFAR10 --alpha 0.5
python run_experiment.py --algo fedproto --dataset CIFAR10 --alpha 0.5
python run_experiment.py --algo local_only --dataset CIFAR10 --alpha 0.5
```

## Batch Experiments

```bash
# Preview all experiment commands
python run_all_experiments.py --dry-run

# Run all main comparison experiments (4 algos × 2 datasets × 3 α values = 24 runs)
python run_all_experiments.py --main-only

# Run ablation studies only (λ, m, E sweeps)
python run_all_experiments.py --ablation

# Run everything
python run_all_experiments.py
```

## Architecture Tiers

| Tier | Architecture | Parameters | Role |
|:-----|:-------------|:-----------|:-----|
| 1 (Large) | ResNet-18 | 11.17M | High-capacity devices |
| 2 (Medium) | MobileNetV2 | 2.24M | Medium-capacity devices |
| 3 (Small) | ShuffleNetV2 ×0.5 | 0.35M | Low-capacity edge devices |

All architectures adapted for 32×32 CIFAR images (ResNet-18 uses kernel=3 first
conv with stride=1 and no max-pool).

## Algorithms

### FRCO (Ours)
- Clients evaluate on reference set A → send prediction matrices ϕ_i ∈ ℝ^{m×C}
- Server averages → consensus target ψ = (1/K) Σ ϕ_i
- Clients train with: (1/K)·CE(D_i) + (λ/2)·‖ϕ_i(θ) − ψ‖²_F
- **Communication**: m × C floats per client per round (~20 KB for m=500, C=10)

### FedDF (Baseline)
- Clients train locally, send logits on A to server
- Server averages logits → soft labels with temperature T
- Server distills ensemble knowledge back to each client via KL-divergence

### FedProto (Baseline)
- Clients extract per-class prototypes (mean penultimate features)
- Server aggregates prototypes within same-architecture tiers
- Clients regularize toward global prototypes during local training

### Local Only (Lower Bound)
- Each client trains independently, no communication

## Project Structure

```
code/
├── configs/default.yaml         # Hyperparameters
├── data/
│   ├── datasets.py              # CIFAR-10/100 loading
│   └── partition.py             # Dirichlet non-IID split
├── models/
│   ├── resnet.py                # ResNet-18 (Tier 1)
│   ├── mobilenet.py             # MobileNetV2 (Tier 2)
│   └── shufflenet.py            # ShuffleNetV2 x0.5 (Tier 3)
├── algorithms/
│   ├── base.py                  # Base FL class with ensemble test()
│   ├── frco.py                  # FRCO (Algorithm 1)
│   ├── feddf.py                 # FedDF baseline
│   ├── fedproto.py              # FedProto baseline
│   └── local_only.py            # No-communication baseline
├── utils/
│   ├── metrics.py               # Accuracy tracking
│   └── logging.py               # CSV/experiment logging
├── run_experiment.py            # Single experiment runner
└── run_all_experiments.py       # Batch runner for all configs
```

## Output

Results are saved as CSV files in `results/` with columns:
- `round`, `ensemble_acc`, `avg_loss`, `time_sec`, `comm_bytes_total`
- `acc_resnet18`, `acc_mobilenetv2`, `acc_shufflenetv2` (per-tier accuracy)
