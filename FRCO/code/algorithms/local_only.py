"""
Local-Only baseline: Each client trains independently, no communication.
Lower bound on what federation can achieve.
"""
import torch
import torch.nn as nn
import torch.optim as optim
from .base import BaseFLAlgorithm
import numpy as np
import csv
import os
import time


class LocalOnly(BaseFLAlgorithm):
    def __init__(self, clients_data, test_data, models, device, config,
                 tier_assignments=None):
        super().__init__(clients_data, test_data, models, device, config)
        self.E = config.get('E', 5)
        self.lr = config.get('lr', 0.01)
        self.K = self.num_clients
        self.tier_assignments = tier_assignments or ['unknown'] * self.K
        self.results = []

    def _per_tier_accuracy(self):
        tier_accs = {}
        for i, model in enumerate(self.models):
            model.eval()
            correct = 0
            total = 0
            with torch.no_grad():
                for inputs, targets in self.test_loader:
                    inputs, targets = inputs.to(self.device), targets.to(self.device)
                    outputs = model(inputs)
                    _, predicted = outputs.max(1)
                    total += targets.size(0)
                    correct += predicted.eq(targets).sum().item()
            acc = correct / total
            tier = self.tier_assignments[i]
            if tier not in tier_accs:
                tier_accs[tier] = []
            tier_accs[tier].append(acc)
        return {tier: np.mean(accs) for tier, accs in tier_accs.items()}

    def train(self):
        num_rounds = self.config.get('num_rounds', 50)
        save_path = self.config.get('results_dir', 'results')
        os.makedirs(save_path, exist_ok=True)

        print(f"LocalOnly | E={self.E}, K={self.K} (no communication)")

        for r in range(num_rounds):
            t_start = time.time()
            round_losses = []

            for i, model in enumerate(self.models):
                model.train()
                optimizer = optim.SGD(model.parameters(), lr=self.lr,
                                     momentum=0.9, weight_decay=5e-4)
                criterion = nn.CrossEntropyLoss()

                loader_iter = iter(self.client_loaders[i])
                client_loss = 0.0
                for e in range(self.E):
                    try:
                        inputs, targets = next(loader_iter)
                    except StopIteration:
                        loader_iter = iter(self.client_loaders[i])
                        inputs, targets = next(loader_iter)

                    inputs = inputs.to(self.device)
                    targets = targets.to(self.device)
                    optimizer.zero_grad()
                    outputs = model(inputs)
                    loss = criterion(outputs, targets)
                    loss.backward()
                    optimizer.step()
                    client_loss += loss.item()
                round_losses.append(client_loss / self.E)

            t_elapsed = time.time() - t_start

            ensemble_acc = self.test()
            tier_accs = self._per_tier_accuracy()
            avg_loss = np.mean(round_losses)

            result = {
                'round': r + 1,
                'ensemble_acc': ensemble_acc,
                'avg_loss': avg_loss,
                'time_sec': t_elapsed,
                'comm_bytes_total': 0,  # no communication
            }
            for tier, acc in tier_accs.items():
                result[f'acc_{tier}'] = acc
            self.results.append(result)

            tier_str = " | ".join(f"{t}: {a:.4f}" for t, a in tier_accs.items())
            print(f"Round {r+1}/{num_rounds} | Ensemble: {ensemble_acc:.4f} | "
                  f"{tier_str} | Loss: {avg_loss:.4f} | {t_elapsed:.1f}s")

        self._save_results(save_path)
        return self.results

    def _save_results(self, save_path):
        if not self.results:
            return
        filepath = os.path.join(save_path, 'local_only_results.csv')
        keys = self.results[0].keys()
        with open(filepath, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            writer.writerows(self.results)
        print(f"Results saved to {filepath}")
