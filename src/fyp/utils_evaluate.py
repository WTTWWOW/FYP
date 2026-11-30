import torch
from tqdm import tqdm


@torch.no_grad()
def extract_features(backbone, dataloader, device):
    backbone.eval()
    features = []
    labels = []
    for x, y in tqdm(dataloader, desc="Extracting features"):
        x = x.to(device)
        h = backbone(x)
        if h.dim() != 2:
            raise ValueError(f"Backbone must return (batch, features), got {tuple(h.shape)}. Pool inside the backbone.")
        features.append(h.cpu())
        labels.append(y)
        return torch.cat(features), torch.cat(labels)
