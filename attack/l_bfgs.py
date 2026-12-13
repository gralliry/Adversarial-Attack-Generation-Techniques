# @Description:
import torch
from torch import optim


class L_BFGS:
    def __init__(self, model, device: str | torch.device = "cpu", epsilon=0.1, alpha=0.001, iters=30, lr=1.0, is_targeted=True):
        """
        L_BFGS
        :param model: Model to attack
        :param epsilon: Maximum L-infinity perturbation
        :param alpha: Weight of the L1 perturbation penalty
        :param iters: Number of projected L-BFGS steps
        :param lr: Learning rate
        :param device: Device for the model
        """
        self.model = model.to(device)
        self.is_targeted = is_targeted

        self.criterion = torch.nn.CrossEntropyLoss()
        self.epsilon = epsilon
        self.alpha = alpha
        self.iters = iters
        self.lr = lr

    def attack(self, image, target):
        """Optimize within [0, 1] and an L-infinity ball around the input.

        Target is a (batch, classes) tensor; each row's largest value
        selects the desired class for a targeted attack, or the class whose
        cross-entropy should increase for an untargeted attack. Images are
        in [0, 1]; model, image and target must share a device. Projection
        makes this an approximate bound-constrained L-BFGS method.
        """
        image = image.detach()
        target = target.argmax(dim=1)
        if self.iters == 0 or self.epsilon == 0:
            return image.clone()

        lower = (-image).clamp(min=-self.epsilon)
        upper = (1 - image).clamp(max=self.epsilon)
        perturbation = torch.zeros_like(image, requires_grad=True)
        optimizer = optim.LBFGS([perturbation], lr=self.lr, max_iter=1, history_size=10)

        def closure():
            optimizer.zero_grad(set_to_none=True)
            delta = torch.clamp(perturbation, min=lower, max=upper)
            outputs = self.model(image + delta)
            classification_loss = self.criterion(outputs, target)
            if not self.is_targeted:
                classification_loss = -classification_loss
            loss = self.alpha * delta.abs().sum() + classification_loss
            perturbation.grad = torch.autograd.grad(loss, perturbation)[0]
            return loss

        with torch.enable_grad():
            for _ in range(self.iters):
                optimizer.step(closure)
                with torch.no_grad():
                    projected = torch.clamp(perturbation, min=lower, max=upper)
                    if not torch.equal(projected, perturbation):
                        # Projection changes the step used by L-BFGS's curvature history.
                        optimizer.state.clear()
                    perturbation.copy_(projected)

        return (image + perturbation.detach()).clamp(0, 1).detach()
