from .baselines import (DSFL, FD, FML, FedDF, FedGH, FedHeNN, FedMD, FedProto, FedTGP, KTpFL,
                        LocalOnly, TierFedAvg)
from .frco import FRCO, FRCOPC

ALGORITHMS = {cls.name: cls for cls in
              [FRCO, FRCOPC, LocalOnly, TierFedAvg, FML, FedDF, FedMD, DSFL, KTpFL, FedHeNN, FD,
               FedProto, FedGH, FedTGP]}


def get_algorithm(name, *args, **kwargs):
    if name not in ALGORITHMS:
        raise ValueError(f"unknown algorithm '{name}', available: {list(ALGORITHMS)}")
    return ALGORITHMS[name](*args, **kwargs)
