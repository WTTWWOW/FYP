import torch
import torch.nn.functional
from tqdm import tqdm


# Run the backbone on the dataloader, returns (features, labels)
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

# placeholder evaluation method. each testing image finds k nearest training images in feature space.
# each neighbour votes for the testing image's class, weighetd by similarity. Returns top-1 accuracy in %.
@torch.no_grad()
def knn_accuracy_labelled(
    train_features: torch.Tensor,
    train_labels: torch.Tensor,
    test_features: torch.Tensor,
    test_labels: torch.Tensor,
    k: int = 200,
    temperature: float = 0.1,
    batch_size: int = 512,
) -> float:
    """Weighted k-NN classifier on frozen features. Returns top-1 test accuracy in %."""
    train_features = torch.nn.functional.normalize(train_features, dim=1)  
    test_features = torch.nn.functional.normalize(test_features, dim=1)
    num_classes = int(train_labels.max()) + 1             

    correct = 0
    for start in range(0, len(test_features), batch_size):  
        feats = test_features[start : start + batch_size]   
        labels = test_labels[start : start + batch_size]    

        sim = feats @ train_features.T                      
        top_sim, top_idx = sim.topk(k, dim=1)               
        top_labels = train_labels[top_idx]                  
        weights = (top_sim / temperature).exp()             

        votes = torch.zeros(len(feats), num_classes, device=feats.device)  
        votes.scatter_add_(1, top_labels, weights)          
        correct += (votes.argmax(dim=1) == labels).sum().item()  
    

    return 100.0 * correct / len(test_features)

# Train one linear layer on frozen features. Returns top-1 test accuracy in %.
def linear_probe_accuracy_labelled(
    train_features: torch.Tensor,
    train_labels: torch.Tensor,
    test_features: torch.Tensor,
    test_labels: torch.Tensor,
    epochs: int = 100,
    lr: float = 1e-3,
    batch_size: int = 256,
) -> float:
    """Train one linear layer on frozen features. Returns top-1 test accuracy in %.
    All four tensors must be on the same device (CPU or GPU)."""
    # Standardise each feature using TRAINING statistics only, so the test set never influences training
    mean = train_features.mean(dim=0)
    std = train_features.std(dim=0) + 1e-6           # + 1e-6 avoids dividing by zero
    train_features = (train_features - mean) / std
    test_features = (test_features - mean) / std

    device = train_features.device                    # train wherever the features are (CPU or GPU)
    num_classes = int(train_labels.max()) + 1         # read from the labels, so it works for any dataset
    classifier = torch.nn.Linear(train_features.shape[1], num_classes).to(device)  # the only thing that learns
    optimiser = torch.optim.Adam(classifier.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=epochs)  # lr decays smoothly to 0
    loss_fn = torch.nn.CrossEntropyLoss()             # standard classification loss

    for _ in tqdm(range(epochs), desc="Linear probe", leave=False):
        order = torch.randperm(len(train_features), device=device)  # new random order every epoch
        for start in range(0, len(train_features), batch_size):
            idx = order[start : start + batch_size]                 # indices of this mini-batch
            loss = loss_fn(classifier(train_features[idx]), train_labels[idx])
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
        scheduler.step()                                            # lower the lr once per epoch

    with torch.no_grad():                                           # testing only, no training
        predictions = classifier(test_features).argmax(dim=1)       # class with the highest score
    return 100.0 * (predictions == test_labels).sum().item() / len(test_labels)

