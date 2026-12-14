import torch


class FGSM:
    """Fast Gradient Sign Method (https://arxiv.org/abs/1412.6572)."""

    def __init__(self, model, device: str | torch.device = "cpu", epsilon=0.06, is_targeted=False):
        self.model = model.to(device)
        self.criterion = torch.nn.CrossEntropyLoss().to(device)
        self.epsilon = epsilon
        self.is_targeted = is_targeted

    def attack(self, image, target):
        """Attack a batch of [0, 1] images using class-index targets."""
        pert_image = image.detach().requires_grad_(True)
        with torch.enable_grad():
            loss = self.criterion(self.model(pert_image), target)
            if self.is_targeted:
                loss = -loss
            grad = torch.autograd.grad(loss, pert_image)[0]

        return (pert_image.detach() + self.epsilon * grad.sign()).clamp(0, 1)
