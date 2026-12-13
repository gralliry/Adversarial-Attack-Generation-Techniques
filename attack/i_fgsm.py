# @Description:

import torch


class I_FGSM:
    def __init__(self, model, device: str | torch.device = "cpu", epsilon=0.2, alpha=0.01, iters=15, is_targeted=False):
        """
        I-FGSM

        https://github.com/1Konny/FGSM?tab=readme-ov-file
        :param model:
        :param epsilon:   Disturbance amplitude (maximum disturbance limit)
        :param iters:     The number of iterations
        :param device:      Device for the model
        """
        self.model = model.to(device)
        self.is_targeted = is_targeted

        self.criterion = torch.nn.CrossEntropyLoss().to(device)
        self.epsilon = epsilon
        self.alpha = alpha
        self.iters = iters

    def attack(self, image, target):
        """
        I-FGSM
        :param image:  Tensor (batch, channels, height, width) in [0, 1],
                       on the model device
        :param target: Tensor of shape (batch, classes) on the image device;
                       each row selects a class by argmax
        :return:       Adversarial sample generated
        """
        original = image.clone().detach()
        pert_image = original.clone()
        target = target.argmax(dim=1)

        with torch.enable_grad():
            for _ in range(self.iters):
                pert_image = pert_image.detach().requires_grad_(True)
                output = self.model(pert_image)
                loss = self.criterion(output, target)
                if self.is_targeted:
                    loss = -loss
                grad = torch.autograd.grad(loss, pert_image)[0]
                pert_image = pert_image.detach() + self.alpha * grad.sign()
                delta = torch.clamp(pert_image - original, min=-self.epsilon, max=self.epsilon)
                pert_image = torch.clamp(original + delta, 0, 1)

        return pert_image.detach()
