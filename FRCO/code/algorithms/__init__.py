from .frco import FRCO
from .local_only import LocalOnly
from .fedproto import FedProto
from .feddf import FedDF


def get_algorithm(algo_name, clients_data, test_data, models, device, config,
                  tier_assignments=None):
    kwargs = dict(
        clients_data=clients_data,
        test_data=test_data,
        models=models,
        device=device,
        config=config,
        tier_assignments=tier_assignments,
    )

    algos = {
        'frco': FRCO,
        'local_only': LocalOnly,
        'fedproto': FedProto,
        'feddf': FedDF,
    }

    if algo_name not in algos:
        raise ValueError(
            f"Unknown algorithm '{algo_name}'. "
            f"Available: {list(algos.keys())}"
        )

    return algos[algo_name](**kwargs)
