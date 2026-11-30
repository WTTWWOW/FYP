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