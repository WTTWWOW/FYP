import torch
import torchvision
from lightly.loss import NTXentLoss
from lightly.models.modules import SimCLRProjectionHead


#class for simclr architecture
class simclr_model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        resnet = torchvision.models.resnet18()
        self.backbone = torch.nn.Sequential(*list(resnet.children())[:-1], torch.nn.Flatten())  # remove the final fully connected layer and flatten the output
        self.projection_head = SimCLRProjectionHead(512, 512, 128)
        self.loss_fn = NTXentLoss()

    def forward(self, x):
        h = self.backbone(x)
        z = self.projection_head(h)
        return z


    