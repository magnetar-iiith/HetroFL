"""
FedProto: Federated Prototype Learning (AAAI 2022)

Each round:
  1. Clients train locally on D_i with prototype regularization
  2. Clients extract per-class prototypes (mean penultimate-layer features)
  3. Server aggregates prototypes globally (average per-class across clients)
  4. Server broadcasts global prototypes to all clients
  5. Clients add regularization to align local prototypes with global prototypes
"""
import torch
import torch.nn as nn
import torch.optim as optim
from .base import BaseFLAlgorithm
from torch.utils.data import DataLoader
import numpy as np
import csv
import os
import time


class FedProto(BaseFLAlgorithm):
    def __init__(self, clients_data, test_data, models, device, config,
                 tier_assignments=None):
        super().__init__(clients_data, test_data, models, device, config)
        self.E = config.get('E', 5)
        self.lr = config.get('lr', 0.01)
        self.K = self.num_clients
        self.num_classes = config.get('num_classes', 10)
        self.proto_weight = config.get('proto_weight', 1.0)
        self.tier_assignments = tier_assignments or ['unknown'] * self.K
        self.results = []

        # Feature extractors: all models except last FC layer
        self.feature_dims = []
        for model in self.models:
            # Get the dimension of the penultimate layer
            last_layer = self._get_last_linear(model)
            self.feature_dims.append(last_layer.in_features)

    @staticmethod
    def _get_last_linear(model):
        """Find the last Linear layer in a model."""
        last_linear = None
        for module in model.modules():
            if isinstance(module, nn.Linear):
                last_linear = module
        return last_linear

    def _extract_features(self, model, inputs):
        """Extract penultimate layer features using a forward hook."""
        features = {}

        def hook_fn(module, input, output):
            features['feat'] = input[0]  # input to the last linear layer

        last_layer = self._get_last_linear(model)
        handle = last_layer.register_forward_hook(hook_fn)
        _ = model(inputs)
        handle.remove()
        return features['feat']

    def _compute_prototypes(self, model, loader, feat_dim):
        """Compute per-class mean feature vectors (prototypes)."""
        model.eval()
        class_features = {c: [] for c in range(self.num_classes)}

        with torch.no_grad():
            for inputs, targets in loader:
                inputs = inputs.to(self.device)
                feats = self._extract_features(model, inputs)
                for j, t in enumerate(targets):
                    class_features[t.item()].append(feats[j])

        prototypes = {}
        for c in range(self.num_classes):
            if class_features[c]:
                prototypes[c] = torch.stack(class_features[c]).mean(dim=0)
            # If client has no samples for class c, skip
        return prototypes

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
        return {tier: np.mean(accs) for tier, accs in tier_accs.items()}

    def train(self):
        num_rounds = self.config.get('num_rounds', 50)
        save_path = self.config.get('results_dir', 'results')
        os.makedirs(save_path, exist_ok=True)

        # Communication: prototypes are feat_dim-dimensional vectors per class
        # Much smaller than model params, but larger than FRCO's m×C
        print(f"FedProto | proto_weight={self.proto_weight}, E={self.E}, K={self.K}")

        global_prototypes = {}  # class -> feature vector

        for r in range(num_rounds):
            t_start = time.time()
            round_losses = []

            # ---- Step 1 & 2: Local training + prototype extraction ----
            all_local_prototypes = []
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

                    # CE loss
                    outputs = model(inputs)
                    ce_loss = criterion(outputs, targets)

                    # Prototype regularization (if global prototypes exist)
                    proto_loss = torch.tensor(0.0, device=self.device)
                    if global_prototypes:
                        feats = self._extract_features(model, inputs)
                        for j, t in enumerate(targets):
                            c = t.item()
                            if c in global_prototypes:
                                gp = global_prototypes[c].to(self.device)
                                # May need to project if dimensions differ
                                if feats[j].shape == gp.shape:
                                    proto_loss += torch.sum(
                                        (feats[j] - gp.detach()) ** 2
                                    )
                        proto_loss = proto_loss / len(targets)

                    loss = ce_loss + self.proto_weight * proto_loss
                    loss.backward()
                    optimizer.step()
                    client_loss += loss.item()

                round_losses.append(client_loss / self.E)

                # Extract local prototypes after training
                local_protos = self._compute_prototypes(
                    model, self.client_loaders[i], self.feature_dims[i]
                )
                all_local_prototypes.append(local_protos)

            # ---- Step 3: Server aggregates prototypes ----
            # For heterogeneous architectures, prototypes have different dims.
            # FedProto aggregates within same-dimension groups, then uses
            # class-level averaging. For simplicity, we aggregate per-tier.
            tier_groups = {}
            for i, tier in enumerate(self.tier_assignments):
                if tier not in tier_groups:
                    tier_groups[tier] = []
                tier_groups[tier].append(i)

            global_prototypes = {}
            for tier, client_ids in tier_groups.items():
                for c in range(self.num_classes):
                    protos_for_c = []
                    for cid in client_ids:
                        if c in all_local_prototypes[cid]:
                            protos_for_c.append(all_local_prototypes[cid][c])
                    if protos_for_c:
                        # Key uses (tier, class) to handle different dimensions
                        global_prototypes[(tier, c)] = torch.stack(
                            protos_for_c
                        ).mean(dim=0).detach()

            # Flatten: for each client, map class → appropriate tier prototype
            flat_global_prototypes = {}
            for i, tier in enumerate(self.tier_assignments):
                for c in range(self.num_classes):
                    key = (tier, c)
                    if key in global_prototypes:
                        flat_global_prototypes[c] = global_prototypes[key]
            global_prototypes = flat_global_prototypes

            t_elapsed = time.time() - t_start

            # ---- Evaluate ----
            ensemble_acc = self.test()
            tier_accs = self._per_tier_accuracy()
            avg_loss = np.mean(round_losses)

            # Communication cost: prototypes per client
            # Each client sends num_local_classes × feat_dim floats
            avg_feat_dim = np.mean(self.feature_dims)
            comm_bytes = int(self.num_classes * avg_feat_dim * 4 * 2 * self.K)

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
        filepath = os.path.join(save_path, 'fedproto_results.csv')
        keys = self.results[0].keys()
        with open(filepath, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            writer.writerows(self.results)
        print(f"Results saved to {filepath}")
