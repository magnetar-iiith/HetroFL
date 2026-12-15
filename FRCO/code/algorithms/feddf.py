"""
FedDF: Federated learning via Ensemble Distillation (NeurIPS 2020, Lin et al.)

Each round:
  1. Clients train locally on D_i
  2. Clients send predictions on reference set A to server (like FRCO)
  3. Server averages predictions → ensemble logits (soft labels)
  4. Server trains a global model by distilling from ensemble logits on A
  5. Server sends global model to clients as initialization for next round

Note: For heterogeneous architectures, FedDF typically uses one global model
architecture. Here we follow the variant where each client keeps its own
architecture but receives distillation signal from the ensemble.
"""
import torch
import torch.nn as nn
import torch.optim as optim
from .base import BaseFLAlgorithm
from torch.utils.data import DataLoader, Subset
import numpy as np
import csv
import os
import time


class FedDF(BaseFLAlgorithm):
    def __init__(self, clients_data, test_data, models, device, config,
                 tier_assignments=None):
        super().__init__(clients_data, test_data, models, device, config)

        # Reference set (same as FRCO for fair comparison)
        m = config.get('m', 500)
        ref_indices = np.random.choice(len(test_data), m, replace=False)
        self.ref_set = Subset(test_data, ref_indices)
        self.ref_loader = DataLoader(self.ref_set, batch_size=m, shuffle=False)

        self.E = config.get('E', 5)
        self.lr = config.get('lr', 0.01)
        self.K = self.num_clients
        self.m = m
        self.num_classes = config.get('num_classes', 10)
        self.distill_epochs = config.get('distill_epochs', 5)
        self.distill_lr = config.get('distill_lr', 0.01)
        self.temperature = config.get('temperature', 3.0)
        self.tier_assignments = tier_assignments or ['unknown'] * self.K
        self.results = []

    def _get_ref_inputs(self):
        if not hasattr(self, '_ref_inputs_cache'):
            ref_inputs, _ = next(iter(self.ref_loader))
            self._ref_inputs_cache = ref_inputs.to(self.device)
        return self._ref_inputs_cache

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

        print(f"FedDF | m={self.m}, E={self.E}, K={self.K}, "
              f"T={self.temperature}, distill_epochs={self.distill_epochs}")

        ref_inputs = self._get_ref_inputs()

        for r in range(num_rounds):
            t_start = time.time()
            round_losses = []

            # ---- Step 1: Local training ----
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

            # ---- Step 2: Clients send predictions on A ----
            with torch.no_grad():
                client_logits = []
                for model in self.models:
                    model.eval()
                    logits = model(ref_inputs)  # [m, C]
                    client_logits.append(logits)

            # ---- Step 3: Server computes ensemble soft labels ----
            ensemble_logits = torch.stack(client_logits).mean(dim=0).detach()
            soft_labels = nn.functional.softmax(
                ensemble_logits / self.temperature, dim=1
            )

            # ---- Step 4: Distill ensemble knowledge back to each client ----
            kl_loss_fn = nn.KLDivLoss(reduction='batchmean')
            for i, model in enumerate(self.models):
                model.train()
                distill_optimizer = optim.SGD(
                    model.parameters(), lr=self.distill_lr,
                    momentum=0.9, weight_decay=5e-4
                )
                for _ in range(self.distill_epochs):
                    distill_optimizer.zero_grad()
                    student_logits = model(ref_inputs)
                    student_log_probs = nn.functional.log_softmax(
                        student_logits / self.temperature, dim=1
                    )
                    distill_loss = kl_loss_fn(student_log_probs, soft_labels) * (
                        self.temperature ** 2
                    )
                    distill_loss.backward()
                    distill_optimizer.step()

            t_elapsed = time.time() - t_start

            # ---- Evaluate ----
            ensemble_acc = self.test()
            tier_accs = self._per_tier_accuracy()
            avg_loss = np.mean(round_losses)

            # Communication: like FRCO, clients send m×C logits, plus receive
            # m×C soft labels back. Same payload as FRCO.
            comm_bytes = int(self.m * self.num_classes * 4 * 2 * self.K)

            result = {
                'round': r + 1,
                'ensemble_acc': ensemble_acc,
                'avg_loss': avg_loss,
                'time_sec': t_elapsed,
                'comm_bytes_total': comm_bytes,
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
        filepath = os.path.join(save_path, 'feddf_results.csv')
        keys = self.results[0].keys()
        with open(filepath, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            writer.writerows(self.results)
        print(f"Results saved to {filepath}")
