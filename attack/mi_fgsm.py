# @Description:
import torch


class MI_FGSM:
    def __init__(self, model, device: str | torch.device = "cpu", epsilon=0.03, alpha=0.01, decay=0.5, iters=10, is_targeted=False):
        """
        MI_FGSM

        https://arxiv.org/abs/1710.06081

        https://github.com/Jeffkang-94/pytorch-adversarial-attack/blob/master/attack/mifgsm.py
        :param model:
        :param decay: Decay factor
        :param iters: Number of iterations
        :param device: Device for the model
        """
        self.model = model.to(device)
        self.is_targeted = is_targeted

        self.criterion = torch.nn.CrossEntropyLoss().to(device)
        self.epsilon = epsilon
        self.alpha = alpha
        self.decay = decay
        self.iters = iters

    def attack(self, image, target):
        """
        MI-FGSM
        :param image:  Tensor (batch, channels, height, width) in [0, 1],
                       on the model device
        :param target: Tensor of shape (batch, classes) on the image device;
                       each row selects a class by argmax
        :return:       Generated adversarial samples
        """
        original = image.clone().detach()
        pert_image = original.clone()
        target = target.argmax(dim=1)
        momentum = torch.zeros_like(original)
        with torch.enable_grad():
            for _ in range(self.iters):
                pert_image = pert_image.detach().requires_grad_(True)
                output = self.model(pert_image)
                loss = self.criterion(output, target)
                if self.is_targeted:
                    loss = -loss
                grad = torch.autograd.grad(loss, pert_image)[0]
                grad_norm = grad.abs().mean(dim=(1, 2, 3), keepdim=True)
                grad_norm = torch.where(grad_norm == 0, torch.ones_like(grad_norm), grad_norm)
                momentum = self.decay * momentum + grad / grad_norm
                pert_image = pert_image.detach() + self.alpha * momentum.sign()
                delta = torch.clamp(pert_image - original, min=-self.epsilon, max=self.epsilon)
                pert_image = torch.clamp(original + delta, min=0, max=1)

        return pert_image.detach()
