import random

import numpy as np
import torch
import torchvision


# Seed python, numpy and pytorch RNGs for reproducibility
def seed_everything(seed: int = 42):
    random.seed(seed)                 
    np.random.seed(seed)             
    torch.manual_seed(seed)           
    torch.cuda.manual_seed_all(seed)  

def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Registry: name -> split -> path or builder function
_DATASETS = {
    "CIFAR-10": {
        "train": lambda root: torchvision.datasets.CIFAR10(f"{root}/cifar10", train=True, download=True),
        "test": lambda root: torchvision.datasets.CIFAR10(f"{root}/cifar10", train=False, download=True),
    },
}

# return raw dataset split
def get_dataset(name: str, split: str, root: str = "data"):
    if name not in _DATASETS:  
        raise ValueError(f"Unknown dataset '{name}'. Available: {list(_DATASETS)}")
    if split not in _DATASETS[name]:  
        raise ValueError(f"'{name}' has no split '{split}'. Available: {list(_DATASETS[name])}")
    return _DATASETS[name][split](root)




