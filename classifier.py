import timm
import torch
from timm.data.config import resolve_model_data_config
from torch import nn


class Classifier(nn.Module):
    """Normalize raw images inside the model before calling the timm backbone."""

    def __init__(self, model_name, num_classes=10, pretrained=False):
        super().__init__()
        self.backbone = timm.create_model(model_name, pretrained=pretrained, num_classes=num_classes)
        config = resolve_model_data_config(self.backbone)
        self.register_buffer("mean", torch.tensor(config["mean"]).view(1, -1, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(config["std"]).view(1, -1, 1, 1), persistent=False)

    def forward(self, images):
        return self.backbone((images - self.mean) / self.std)


def create_classifier(model_name, num_classes=10, pretrained=False, weights_path=None):
    model = Classifier(model_name, num_classes=num_classes, pretrained=pretrained)
    if weights_path:
        model.backbone.load_state_dict(torch.load(weights_path, map_location='cpu', weights_only=True))
    return model
