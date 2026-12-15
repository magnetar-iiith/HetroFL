"""
Batch experiment runner for AISTATS paper.
Runs all algorithm × dataset × alpha combinations and ablation studies.

Usage:
    python run_all_experiments.py                    # Run all main experiments
    python run_all_experiments.py --ablation         # Run ablation studies only
    python run_all_experiments.py --dry-run           # Print commands without running
"""
import subprocess
import sys
import itertools
import argparse
import os


# ============================================================
# Main comparison experiments
# ============================================================
MAIN_EXPERIMENTS = {
    'algorithms': ['frco', 'feddf', 'fedproto', 'local_only'],
    'datasets': ['CIFAR10', 'CIFAR100'],
    'alphas': [0.1, 0.5, 1.0],
}

# ============================================================
# Ablation studies (FRCO only)
# ============================================================
ABLATION_LAMBDA = {
    'algorithms': ['frco'],
    'datasets': ['CIFAR10'],
    'alphas': [0.5],
    'lambdas': [0.01, 0.1, 1.0, 5.0, 10.0],
}

ABLATION_M = {
    'algorithms': ['frco'],
    'datasets': ['CIFAR10'],
    'alphas': [0.5],
    'ref_sizes': [50, 100, 200, 500, 1000],
}

ABLATION_E = {
    'algorithms': ['frco'],
    'datasets': ['CIFAR10'],
    'alphas': [0.5],
    'local_steps': [1, 5, 10, 20],
}

# Default shared settings
DEFAULTS = {
    'num_rounds': 100,
    'num_clients': 10,
    'lr': 0.01,
    'E': 5,
    'm': 500,
    'lambda': 1.0,
    'batch_size': 128,
    'seed': 42,
}


def build_command(algo, dataset, alpha, results_dir, overrides=None):
    """Build a command string for run_experiment.py."""
    cmd = [
        sys.executable, 'run_experiment.py',
        '--config', 'configs/default.yaml',
        '--algo', algo,
        '--dataset', dataset,
        '--alpha', str(alpha),
        '--num_rounds', str(DEFAULTS['num_rounds']),
        '--seed', str(DEFAULTS['seed']),
    ]
    if overrides:
        for k, v in overrides.items():
            cmd.extend([f'--{k}', str(v)])

    # Set results directory via environment or config
    return cmd, results_dir


def run_main_experiments(dry_run=False):
    """Run all main comparison experiments."""
    print("=" * 60)
    print("MAIN EXPERIMENTS")
    print("=" * 60)

    commands = []
    for algo, dataset, alpha in itertools.product(
        MAIN_EXPERIMENTS['algorithms'],
        MAIN_EXPERIMENTS['datasets'],
        MAIN_EXPERIMENTS['alphas']
    ):
        results_dir = f"results/main/{dataset}/{algo}/alpha_{alpha}"
        cmd, rdir = build_command(algo, dataset, alpha, results_dir)
        commands.append((cmd, rdir, f"{algo} | {dataset} | alpha={alpha}"))

    _execute_commands(commands, dry_run)


def run_ablation_lambda(dry_run=False):
    """Ablation: lambda sensitivity."""
    print("=" * 60)
    print("ABLATION: Lambda Sensitivity")
    print("=" * 60)

    commands = []
    for lam in ABLATION_LAMBDA['lambdas']:
        results_dir = f"results/ablation_lambda/lam_{lam}"
        cmd, rdir = build_command(
            'frco', 'CIFAR10', 0.5, results_dir,
            overrides={'lam': lam}
        )
        commands.append((cmd, rdir, f"FRCO | lambda={lam}"))

    _execute_commands(commands, dry_run)


def run_ablation_m(dry_run=False):
    """Ablation: reference set size m."""
    print("=" * 60)
    print("ABLATION: Reference Set Size (m)")
    print("=" * 60)

    commands = []
    for m in ABLATION_M['ref_sizes']:
        results_dir = f"results/ablation_m/m_{m}"
        cmd, rdir = build_command(
            'frco', 'CIFAR10', 0.5, results_dir,
            overrides={'m': m}
        )
        commands.append((cmd, rdir, f"FRCO | m={m}"))

    _execute_commands(commands, dry_run)


def run_ablation_E(dry_run=False):
    """Ablation: local SGD steps E."""
    print("=" * 60)
    print("ABLATION: Local Steps (E)")
    print("=" * 60)

    commands = []
    for E in ABLATION_E['local_steps']:
        results_dir = f"results/ablation_E/E_{E}"
        cmd, rdir = build_command(
            'frco', 'CIFAR10', 0.5, results_dir,
            overrides={'E': E}
        )
        commands.append((cmd, rdir, f"FRCO | E={E}"))

    _execute_commands(commands, dry_run)


def _execute_commands(commands, dry_run=False):
    """Execute or print a list of commands."""
    total = len(commands)
    for idx, (cmd, results_dir, desc) in enumerate(commands, 1):
        print(f"\n[{idx}/{total}] {desc}")
        print(f"  Results -> {results_dir}")
        cmd_str = ' '.join(cmd)

        if dry_run:
            print(f"  CMD: {cmd_str}")
        else:
            os.makedirs(results_dir, exist_ok=True)
            print(f"  Running...")
            try:
                result = subprocess.run(
                    cmd, cwd=os.path.dirname(os.path.abspath(__file__)),
                    capture_output=False
                )
                if result.returncode != 0:
                    print(f"  [!] Exited with code {result.returncode}")
                else:
                    print(f"  [+] Completed successfully")
            except KeyboardInterrupt:
                print(f"\n  Interrupted. Skipping remaining experiments.")
                return



def main():
    parser = argparse.ArgumentParser(description='Batch experiment runner')
    parser.add_argument('--dry-run', action='store_true',
                        help='Print commands without running')
    parser.add_argument('--ablation', action='store_true',
                        help='Run ablation studies only')
    parser.add_argument('--main-only', action='store_true',
                        help='Run main experiments only')
    args = parser.parse_args()

    if args.ablation:
        run_ablation_lambda(args.dry_run)
        run_ablation_m(args.dry_run)
        run_ablation_E(args.dry_run)
    elif args.main_only:
        run_main_experiments(args.dry_run)
    else:
        run_main_experiments(args.dry_run)
        run_ablation_lambda(args.dry_run)
        run_ablation_m(args.dry_run)
        run_ablation_E(args.dry_run)

    print("\n" + "=" * 60)
    print("ALL EXPERIMENTS COMPLETE")
    print("=" * 60)


if __name__ == '__main__':
    main()
