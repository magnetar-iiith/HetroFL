import torch
import torch.nn as nn
import torch.optim as optim
from .base import BaseFLAlgorithm
from torch.utils.data import DataLoader, Subset
import numpy as np
import csv
import os
import time


class FRCO(BaseFLAlgorithm):
    """
    FRCO: Functional Regularized Consensus Optimization (Algorithm 1).

    Each round:
      1. Clients evaluate models on reference set A → send ϕ_i ∈ R^{m×C}
      2. Server computes consensus target ψ = (1/K) Σ ϕ_i
      3. Server broadcasts ψ to all clients
      4. Clients run E local SGD steps on:
         (1/K)*CrossEntropy(D_i) + (λ/2)*||ϕ_i(θ) - ψ||²_F
    """

    def __init__(self, clients_data, test_data, models, device, config,
                 tier_assignments=None):
        super().__init__(clients_data, test_data, models, device, config)

        # Reference set A
        m = config.get('m', 500)
        ref_indices = np.random.choice(len(test_data), m, replace=False)
        self.ref_set = Subset(test_data, ref_indices)
        # Load entire reference set in one batch (no augmentation since test_data
        # already uses deterministic transforms)
        self.ref_loader = DataLoader(self.ref_set, batch_size=m, shuffle=False)

        self.lam = config.get('lambda', 1.0)
        self.E = config.get('E', 5)
        self.lr = config.get('lr', 0.01)
        self.K = self.num_clients
        self.m = m
        self.num_classes = config.get('num_classes', 10)

        # Tier tracking for per-tier evaluation
        # tier_assignments: list[str] of length K, e.g. ['resnet18', 'mobilenetv2', ...]
        self.tier_assignments = tier_assignments or ['unknown'] * self.K

        # Results log
        self.results = []

    def _get_ref_inputs(self):
        """Load reference set inputs (cached after first call)."""
        if not hasattr(self, '_ref_inputs_cache'):
            ref_inputs, _ = next(iter(self.ref_loader))
            self._ref_inputs_cache = ref_inputs.to(self.device)
        return self._ref_inputs_cache

    def _compute_predictions(self, ref_inputs):
        """Each client evaluates its model on A. Returns list of [m, C] tensors."""
        client_phis = []
        with torch.no_grad():
            for model in self.models:
                model.eval()
                phi = model(ref_inputs)  # [m, C]
                client_phis.append(phi)
        return client_phis

    def _communication_cost_bytes(self):
        """Bytes communicated per round (upload + download per client)."""
        floats_per_client = self.m * self.num_classes
        bytes_per_float = 4  # float32
        upload = floats_per_client * bytes_per_float  # client → server: ϕ_i
        download = floats_per_client * bytes_per_float  # server → client: ψ
        total_per_client = upload + download
        total_all_clients = total_per_client * self.K
        return total_per_client, total_all_clients

    def _per_tier_accuracy(self):
        """Compute test accuracy per architecture tier."""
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

        # Average within each tier
        return {tier: np.mean(accs) for tier, accs in tier_accs.items()}

    def train(self):
        num_rounds = self.config.get('num_rounds', 50)
        save_path = self.config.get('results_dir', 'results')
        os.makedirs(save_path, exist_ok=True)

        per_client_bytes, total_bytes = self._communication_cost_bytes()
        print(f"FRCO | λ={self.lam}, m={self.m}, E={self.E}, K={self.K}")
        print(f"Communication per round: {per_client_bytes/1024:.1f} KB/client, "
              f"{total_bytes/1024:.1f} KB total")

        ref_inputs = self._get_ref_inputs()

        for r in range(num_rounds):
            t_start = time.time()

            # ---- Step 1: Clients evaluate on A ----
            client_phis = self._compute_predictions(ref_inputs)

            # ---- Step 2: Server computes consensus target ----
            psi = torch.stack(client_phis).mean(dim=0).detach()  # [m, C]

            # ---- Step 3 & 4: Broadcast ψ, local SGD ----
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

                    # Cross-entropy loss on local data
                    outputs = model(inputs)
                    ce_loss = (1.0 / self.K) * criterion(outputs, targets)

                    # Consensus penalty on reference set
                    # ψ is detached (frozen broadcast target, per Algorithm 1)
                    phi_i = model(ref_inputs)
                    consensus_penalty = (self.lam / 2.0) * (
                        torch.sum((phi_i - psi) ** 2) / self.m
                    )

                    loss = ce_loss + consensus_penalty
                    loss.backward()
                    optimizer.step()

                    client_loss += loss.item()

                round_losses.append(client_loss / self.E)

            t_elapsed = time.time() - t_start

            # ---- Evaluate ----
            ensemble_acc = self.test()
            tier_accs = self._per_tier_accuracy()
            avg_loss = np.mean(round_losses)

            # Log
            result = {
                'round': r + 1,
                'ensemble_acc': ensemble_acc,
                'avg_loss': avg_loss,
                'time_sec': t_elapsed,
                'comm_bytes_total': total_bytes,
            }
            for tier, acc in tier_accs.items():
                result[f'acc_{tier}'] = acc
            self.results.append(result)

            tier_str = " | ".join(f"{t}: {a:.4f}" for t, a in tier_accs.items())
            print(f"Round {r+1}/{num_rounds} | Ensemble: {ensemble_acc:.4f} | "
                  f"{tier_str} | Loss: {avg_loss:.4f} | {t_elapsed:.1f}s")

        # Save results
        self._save_results(save_path)
        return self.results

    def _save_results(self, save_path):
        if not self.results:
            return
        filepath = os.path.join(save_path, 'frco_results.csv')
        keys = self.results[0].keys()
        with open(filepath, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            writer.writerows(self.results)
        print(f"Results saved to {filepath}")
