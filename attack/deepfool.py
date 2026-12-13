# @Description:
import torch


class DeepFool:
    def __init__(self, model, device: str | torch.device = "cpu", overshoot=0.001, iters=10):
        """
        DeepFool

        https://arxiv.org/abs/1511.04599
        https://github.com/LTS4/DeepFool
        https://github.com/aminul-huq/DeepFool
        https://medium.com/@aminul.huq11/pytorch-implementation-of-deepfool-53e889486ed4
        :param model:
        :param overshoot: Maximum limit
        :param iters:     The number of iterations
        :param device:      Device for the model
        """
        self.model = model.to(device)

        self.overshoot = overshoot
        self.iters = iters

    def attack(self, image, target):
        """
        DeepFool
        :param image:  Tensor (batch, channels, height, width) in [0, 1],
                       on the model device; attacked independently
        :param target: Unused; the attack changes the model's original prediction
        :return:       Adversarial samples generated
        """
        result = image.clone().detach()
        for index in range(image.size(0)):
            result[index:index + 1] = self._attack_single(image[index:index + 1])
        return result

    def _attack_single(self, image):
        original = image.clone().detach()
        x = original.clone()
        r_tot = torch.zeros_like(original)
        original_class = None

        with torch.enable_grad():
            for _ in range(self.iters):
                x = x.detach().requires_grad_(True)
                logits = self.model(x)
                scores = logits.detach()
                if not torch.isfinite(scores).all():
                    break
                current_class = scores[0].argmax().item()
                if original_class is None:
                    original_class = current_class
                elif current_class != original_class:
                    break
                candidates = [k for k in range(scores.shape[1]) if k != original_class]
                best = None
                # A small step beyond a boundary also handles exact score ties.
                step = max(1e-7, torch.finfo(x.dtype).eps)
                for index, k in enumerate(candidates):
                    # The score-difference gradient is the boundary normal.
                    difference = logits[0, k] - logits[0, original_class]
                    w_k = torch.autograd.grad(
                        difference, x, retain_graph=index < len(candidates) - 1
                    )[0]
                    norm = torch.linalg.vector_norm(w_k)
                    if not torch.isfinite(norm) or norm <= 0:
                        continue
                    distance = (scores[0, k] - scores[0, original_class]).abs() / norm
                    if not torch.isfinite(distance) or (best is not None and distance >= best[0]):
                        continue
                    candidate_r = r_tot + (distance + step) * (w_k / norm)
                    if not torch.isfinite(candidate_r).all():
                        continue
                    candidate_x = torch.clamp(original + (1 + self.overshoot) * candidate_r, 0, 1)
                    # Skip steps blocked entirely by the pixel bounds.
                    if torch.equal(candidate_x, x.detach()):
                        continue
                    best = (distance, candidate_r, candidate_x)

                if best is None:
                    break
                _, r_tot, x = best

        return x.detach()
