"""Backbones and SSL models"""

import torch
import torchvision
from lightly.loss import NTXentLoss
from lightly.models.modules import SimCLRProjectionHead


# Initialise a backbone with the last layer removed (fc for resnet).
# Return (backbone, feature_dim)
def get_backbone(name: str):
    if name in ("resnet18", "resnet34", "resnet50"):
        resnet = getattr(torchvision.models, name)()  # e.g. torchvision.models.resnet18(), randomly initialised
        backbone = torch.nn.Sequential(*list(resnet.children())[:-1], torch.nn.Flatten())  # remove fc, flatten -> (B, D)
        return backbone, resnet.fc.in_features        # D = what fc used to receive: 512 for resnet18/34, 2048 for resnet50
    raise ValueError(f"Unknown backbone '{name}'. Available: resnet18, resnet34, resnet50")

#class for simclr architecture. evaluation uses backbone output h
class simclr_model(torch.nn.Module):
    def __init__(self, backbone_name:str = "resnet18"):
        super().__init__()
        self.backbone, fc_features_dim = get_backbone(backbone_name)  
        self.projection_head = SimCLRProjectionHead(fc_features_dim, 512, 128)
        self.loss_fn = NTXentLoss()

    def forward(self, x):
        h = self.backbone(x)
        z = self.projection_head(h)
        return z


    