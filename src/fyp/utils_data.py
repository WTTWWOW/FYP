"""Data wrappers and transform"""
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


# Deterministic transform for evaluation: no augmentation, same size and normalisation as training.
def get_eval_transform_normalise(input_size: int):
    """Deterministic transform for evaluation: no augmentation, same size and normalisation as training."""
    return torchvision.transforms.Compose([
        torchvision.transforms.Resize((input_size, input_size)),  # match the training resolution
        torchvision.transforms.ToTensor(),                         # PIL image -> tensor in [0, 1]
        torchvision.transforms.Normalize(mean=lightly_utils.IMAGENET_NORMALIZE["mean"], std=lightly_utils.IMAGENET_NORMALIZE["std"]),  # same stats as training
    ])

