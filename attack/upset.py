# @Description:
import torch
import torch.nn.functional as F
from torch import nn


class BasicBlock(nn.Module):
    def __init__(self, planes):
        super().__init__()
        self.layer = nn.Sequential(
            nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(planes),
            nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(planes),
            nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(planes)
        )

    def forward(self, x):
        return F.relu(x + self.layer(x))


class ResidualModel(nn.Module):
    """
    UPSET

    For a label, an image is output, a perturbation is generated, and a clean sample + perturbation = an attack sample
    """

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 128, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(128)
        self.layer1 = BasicBlock(128)
        self.layer2 = BasicBlock(128)
        self.layer3 = BasicBlock(128)
        self.layer4 = BasicBlock(128)
        self.final = nn.Conv2d(128, 3, kernel_size=3, stride=1, padding=1, bias=False)

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = self.final(out)
        return out


class UPSET:
    def __init__(self, model, residual_model, device: str | torch.device = "cpu"):
        """
        UPSET
        https://arxiv.org/abs/1707.01159
        :param model: Classifier
        :param residual_model: Perturbation generator
        :param device: Device for the models
        """
        self.model = model.to(device)

        self.residual_model = residual_model.to(device)

    @torch.no_grad()
    def attack(self, image, target):
        """Add the generated perturbation; target is unused."""
        return (image + self.residual_model(image)).clamp(0, 1)
