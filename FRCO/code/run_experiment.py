"""
FRCO Experiment Runner
Usage:
    python run_experiment.py --config configs/default.yaml
    python run_experiment.py --config configs/default.yaml --algo local_only --alpha 0.1
"""
import argparse
import yaml
import torch
import numpy as np
import random
from data.datasets import get_cifar_datasets
from models import get_model
from algorithms import get_algorithm


def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def assign_tiers(num_clients):
    """Assign architecture tiers to clients.
    
    Default split: roughly equal thirds.
    Tier 1 (ResNet-18): high-capacity devices
    Tier 2 (MobileNetV2): medium-capacity devices
    Tier 3 (ShuffleNetV2 x0.5): low-capacity devices
    """
    tiers = []
    tier_names = ['resnet18', 'mobilenetv2', 'shufflenetv2']
    split_size = num_clients // 3
    remainder = num_clients % 3

    for i, name in enumerate(tier_names):
        count = split_size + (1 if i < remainder else 0)
        tiers.extend([name] * count)
    return tiers


def main():
    parser = argparse.ArgumentParser(description='FRCO Experiments')
    parser.add_argument('--config', type=str, default='configs/default.yaml')
    # Command-line overrides
    parser.add_argument('--algo', type=str, default=None)
    parser.add_argument('--dataset', type=str, default=None)
    parser.add_argument('--alpha', type=float, default=None)
    parser.add_argument('--lam', type=float, default=None, help='Lambda (consensus weight)')
    parser.add_argument('--m', type=int, default=None, help='Reference set size')
    parser.add_argument('--E', type=int, default=None, help='Local SGD steps')
    parser.add_argument('--num_rounds', type=int, default=None)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)

    # Apply command-line overrides
    if args.algo is not None:
        config['algo'] = args.algo
    if args.dataset is not None:
        config['dataset'] = args.dataset
    if args.alpha is not None:
        config['alpha'] = args.alpha
    if args.lam is not None:
        config['lambda'] = args.lam
    if args.m is not None:
        config['m'] = args.m
    if args.E is not None:
        config['E'] = args.E
    if args.num_rounds is not None:
        config['num_rounds'] = args.num_rounds

    set_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    if device.type == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name()}")

    # Data
    train_ds, test_ds, clients_data, num_classes = get_cifar_datasets(
        dataset_name=config['dataset'],
        num_clients=config['num_clients'],
        alpha=config['alpha']
    )
    config['num_classes'] = num_classes
    print(f"Dataset: {config['dataset']} | Classes: {num_classes} | "
          f"Clients: {config['num_clients']} | α={config['alpha']}")
    for i, cd in enumerate(clients_data):
        print(f"  Client {i}: {len(cd)} samples")

    # Models with tier assignments
    tier_assignments = assign_tiers(config['num_clients'])
    models = []
    for i in range(config['num_clients']):
        tier = tier_assignments[i]
        model = get_model(tier, num_classes).to(device)
        param_count = sum(p.numel() for p in model.parameters())
        print(f"  Client {i} → {tier} ({param_count/1e6:.2f}M params)")
        models.append(model)

    # Algorithm
    algo = get_algorithm(
        config['algo'], clients_data, test_ds, models, device, config,
        tier_assignments=tier_assignments
    )

    print(f"\n{'='*60}")
    print(f"Starting {config['algo'].upper()} training")
    print(f"{'='*60}\n")
    algo.train()


if __name__ == '__main__':
    main()
