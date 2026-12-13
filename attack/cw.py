# @Description:
import torch


class CW:
    def __init__(self, model, device: str | torch.device = "cpu", c=1, kappa=1, steps=50, lr=0.1, is_targeted=True):
        """
        C&W attack

        https://arxiv.org/abs/1709.03842

        https://github.com/carlini/nn_robust_attacks/blob/master/l2_attack.py

        https://colab.research.google.com/drive/1Lc36RwSqvbLTxY6G6O1hkuBn9W49x0jO?usp=sharing#scrollTo=d_a5K75-ZW00
        :param model:
        :param c:
        :param kappa:
        :param lr:
        :param device:      Device for the model
        """
        self.model = model.to(device)
        self.is_targeted = is_targeted
        self.c = c
        self.kappa = kappa
        self.steps = steps
        self.lr = lr

    def attack(self, image, target):
        """Return the lowest-L2 candidate satisfying the requested margin.

        Images are in [0, 1], and the largest value in each target row
        selects the class. Model, image and target must share a device.
        There is no hard L2 or L-infinity budget; each sample falls back
        to its original image if no candidate meets kappa.
        """
        image = image.detach()
        target = target.argmax(dim=1)

        with torch.no_grad():
            initial_outputs = self.model(image)

            initial_margin = self._margin(initial_outputs, target)
            initial_pred = initial_outputs.argmax(dim=1)
            initial_success = (initial_pred == target) if self.is_targeted else (initial_pred != target)
            initial_success &= initial_margin >= self.kappa
            best_l2 = torch.full_like(initial_margin, float("inf"))
            best_l2[initial_success] = 0

        best_adv_images = image.clone()
        eps = torch.finfo(image.dtype).eps
        w = self.atanh((image * 2 - 1).clamp(min=-1 + eps, max=1 - eps)).detach().requires_grad_(True)
        optimizer = torch.optim.Adam([w], lr=self.lr)

        with torch.enable_grad():
            for step in range(self.steps + 1):
                adv_images = self.tanh_space(w)
                current_l2 = (adv_images - image).flatten(start_dim=1).square().sum(dim=1)
                outputs = self.model(adv_images)
                margin = self._margin(outputs, target)

                with torch.no_grad():
                    prediction = outputs.argmax(dim=1)
                    success = (prediction == target) if self.is_targeted else (prediction != target)
                    success &= margin >= self.kappa
                    improved = success & (current_l2 < best_l2)
                    best_l2 = torch.where(improved, current_l2, best_l2)
                    mask = improved.view(-1, *([1] * (image.ndim - 1)))
                    best_adv_images = torch.where(mask, adv_images, best_adv_images)

                if step == self.steps:
                    break
                loss = current_l2.sum() + self.c * torch.clamp(-margin, min=-self.kappa).sum()
                optimizer.zero_grad(set_to_none=True)
                w.grad = torch.autograd.grad(loss, w)[0]
                optimizer.step()

        return best_adv_images.detach()

    def _margin(self, outputs, target):
        real = outputs.gather(1, target[:, None]).squeeze(1)
        other = outputs.scatter(1, target[:, None], -torch.inf).max(dim=1).values
        return real - other if self.is_targeted else other - real

    @staticmethod
    def tanh_space(x):
        # -inf, inf -> 0, 1
        return 1 / 2 * (torch.tanh(x) + 1)

    @staticmethod
    def atanh(x):
        # -1, 1 -> -inf, inf
        return 0.5 * torch.log((1 + x) / (1 - x))
