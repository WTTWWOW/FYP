"""Small helpers shared by training and evaluation."""

import random

import numpy as np
import torch


def seed_everything(seed: int = 42):
    random.seed(seed)                 # Python's RNG
    np.random.seed(seed)              # NumPy's RNG
    torch.manual_seed(seed)           # CPU + all CUDA devices
    torch.cuda.manual_seed_all(seed)  # explicit CUDA seeding, redundant


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
