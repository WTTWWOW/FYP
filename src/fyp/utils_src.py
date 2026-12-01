import random

import numpy as np
import torch
import torchvision


def seed_everything(seed: int = 42):
    random.seed(seed)                 # Python's RNG
    np.random.seed(seed)              # NumPy's RNG
    torch.manual_seed(seed)           # CPU + all CUDA devices
    torch.cuda.manual_seed_all(seed)  # explicit CUDA seeding, redundant

def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Registry: dataset name -> {split name -> function(root) that builds that raw (untransformed) split}.
# Each dataset lists only the splits it really has, so adding a dataset = adding one entry here.
_DATASETS = {
    "CIFAR-10": {
        "train": lambda root: torchvision.datasets.CIFAR10(f"{root}/cifar10", train=True, download=True),
        "test": lambda root: torchvision.datasets.CIFAR10(f"{root}/cifar10", train=False, download=True),
    },
}

def get_dataset(name: str, split: str, root: str = "data"):
    if name not in _DATASETS:  # unknown dataset -> clear error listing what exists
        raise ValueError(f"Unknown dataset '{name}'. Available: {list(_DATASETS)}")
    if split not in _DATASETS[name]:  # e.g. asking CIFAR-10 for "val" fails loudly instead of silently using another split
        raise ValueError(f"'{name}' has no split '{split}'. Available: {list(_DATASETS[name])}")
    return _DATASETS[name][split](root)




