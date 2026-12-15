import torch
from torch.utils.data import DataLoader

class BaseFLAlgorithm:
    def __init__(self, clients_data, test_data, models, device, config):
        self.clients_data = clients_data
        self.test_data = test_data
        self.models = models
        self.device = device
        self.config = config
        self.num_clients = len(clients_data)
        
        self.test_loader = DataLoader(test_data, batch_size=config.get('batch_size', 128), shuffle=False)
        self.client_loaders = [DataLoader(data, batch_size=config.get('batch_size', 128), shuffle=True, drop_last=True) for data in clients_data]

    def train(self):
        raise NotImplementedError

    def test(self):
        correct = 0
        total = 0
        # Basic ensemble evaluation
        with torch.no_grad():
            for inputs, targets in self.test_loader:
                inputs, targets = inputs.to(self.device), targets.to(self.device)
                outputs = 0
                for model in self.models:
                    model.eval()
                    outputs += model(inputs)
                outputs /= len(self.models)
                _, predicted = outputs.max(1)
                total += targets.size(0)
                correct += predicted.eq(targets).sum().item()
        return correct / total
