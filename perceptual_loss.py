# perceptual_loss.py

import torch
import torch.nn as nn
from torchvision.models import vgg19

class VGGPerceptualLoss(nn.Module):
    def __init__(self):
        super().__init__()
        vgg = vgg19(pretrained=True).features
        self.slice = nn.Sequential(*list(vgg.children())[:16])  # relu4_1
        for param in self.slice.parameters():
            param.requires_grad = False

        self.criterion = nn.L1Loss()

    def forward(self, pred, target):
        pred_features = self.slice(pred)
        target_features = self.slice(target)
        return self.criterion(pred_features, target_features)
