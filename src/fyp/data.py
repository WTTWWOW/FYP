"""Datasets and transforms: the dataset registry, a transform wrapper, and the evaluation transform."""

import torchvision
from lightly.transforms import utils as lightly_utils
from torch.utils.data import Dataset


#class for applying transforms to datasets
class transformed_dataset(Dataset):
    def __init__(self, dataset, transform):
        self.dataset = dataset
        self.transform = transform

    def __getitem__(self, i):
        x, y = self.dataset[i]
        return self.transform(x), y

    def __len__(self):
        return len(self.dataset)


def get_eval_transform_normalise(input_size: int):
    """Deterministic transform for evaluation: no augmentation, same size and normalisation as training."""
    return torchvision.transforms.Compose([
        torchvision.transforms.Resize((input_size, input_size)),  # match the training resolution
        torchvision.transforms.ToTensor(),                         # PIL image -> tensor in [0, 1]
        torchvision.transforms.Normalize(mean=lightly_utils.IMAGENET_NORMALIZE["mean"], std=lightly_utils.IMAGENET_NORMALIZE["std"]),  # same stats as training
    ])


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
