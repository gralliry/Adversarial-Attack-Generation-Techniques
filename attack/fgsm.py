# @Description:

import torch


class FGSM:
    def __init__(self, model, device: str | torch.device = "cpu",
        epsilon=0.06,
        is_targeted=False
    ):
        """
        FGSM

        https://github.com/1Konny/FGSM?tab=readme-ov-file

        https://github.com/Harry24k/FGSM-pytorch/blob/master/FGSM.ipynb
        :param model:
        :param epsilon:   Amplitude of disturbance
        """
        self.model = model.to(device)
        self.criterion = torch.nn.CrossEntropyLoss().to(device)
        self.epsilon = epsilon
        self.is_targeted = is_targeted

    def attack(self, image, target):
        """
        FGSM
        :param image:  Tensor (batch, channels, height, width) in [0, 1],
                       on the model device
        :param target: Tensor of shape (batch, classes) on the image device;
                       each row selects a class by argmax
        :return:       Adversarial sample generated
        """
        pert_image = image.clone().detach().requires_grad_(True)
        target = target.argmax(dim=1)
        with torch.enable_grad():
            output = self.model(pert_image)
            loss = self.criterion(output, target)
            if self.is_targeted:
                loss = -loss
            grad = torch.autograd.grad(loss, pert_image)[0]

        return torch.clamp(pert_image.detach() + self.epsilon * grad.sign(), 0, 1)
