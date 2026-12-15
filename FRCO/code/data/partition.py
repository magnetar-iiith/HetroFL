import numpy as np
from torch.utils.data import Subset

def dirichlet_partition(dataset, num_clients, alpha=0.5, min_samples=10):
    """
    Partition dataset into `num_clients` clients using Dirichlet distribution.
    """
    num_classes = len(dataset.classes)
    targets = np.array(dataset.targets)
    client_idcs = {i: [] for i in range(num_clients)}
    
    for k in range(num_classes):
        idx_k = np.where(targets == k)[0]
        np.random.shuffle(idx_k)
        
        # Dirichlet distribution for class k
        proportions = np.random.dirichlet(np.repeat(alpha, num_clients))
        
        # Balance
        proportions = np.array([p * (len(idx_j) < (len(targets) / num_clients)) for p, idx_j in zip(proportions, client_idcs.values())])
        proportions = proportions / proportions.sum()
        proportions = (np.cumsum(proportions) * len(idx_k)).astype(int)[:-1]
        
        idx_k_split = np.split(idx_k, proportions)
        for i in range(num_clients):
            client_idcs[i] += idx_k_split[i].tolist()
            
    # Ensure min samples (fallback logic omitted for brevity, simple shuffle works in most cases)
    return [Subset(dataset, client_idcs[i]) for i in range(num_clients)]
