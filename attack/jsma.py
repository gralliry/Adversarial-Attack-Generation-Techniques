# @Description:
import torch


class JSMA:
    def __init__(self, model, device: str | torch.device = "cpu", theta=1.0, gamma=0.1, single_loop: bool = False):
        """Targeted JSMA with a maximum fraction of changed features.

        https://arxiv.org/abs/1511.07528

        theta is the signed pixel step and gamma must lie in [0, 1].
        single_loop uses more memory but fewer pair-search iterations.
        The caller controls the model mode and puts inputs on the model device.
        """
        self.model = model.to(device)
        self.theta = theta
        self.gamma = gamma
        self.single_loop = single_loop

    def attack(self, image, target):
        """Change pairs of features while respecting gamma and [0, 1].

        Images are in [0, 1], and target contains torch.long class indices
        of shape (batch,). Model, image and target must share a device.
        Each sample is attacked independently. A pair is used only if its
        target and other-class gradients have the required signs. If none
        exists, or fewer than two changes remain, that sample stops.
        """
        image = image.detach()
        adv_images = image.clone()
        for index in range(image.size(0)):
            adv_images[index:index + 1] = self._attack_one(image[index:index + 1], target[index].item())
        return adv_images.detach()

    def _attack_one(self, image, target_label):
        num_features = image[0].numel()
        max_pairs = int(self.gamma * num_features) // 2
        if max_pairs == 0 or self.theta == 0:
            return image
        increasing = self.theta > 0
        domain = (image.reshape(-1) < 1) if increasing else (image.reshape(-1) > 0)
        adv_image = image

        for _ in range(max_pairs):
            if domain.sum().item() < 2:
                break
            with torch.enable_grad():
                var_image = adv_image.detach().requires_grad_(True)
                outputs = self.model(var_image)

                if outputs.argmax(dim=1).item() == target_label:
                    break
                target_output = outputs[0, target_label]
                target_grad = torch.autograd.grad(target_output, var_image, retain_graph=True)[0].reshape(-1)
                others_grad = torch.autograd.grad(outputs.sum() - target_output, var_image)[0].reshape(-1)

            p1, p2 = self._saliency_pair(target_grad, others_grad, increasing, domain, self.single_loop)
            if p1 is None:
                break
            flattened = adv_image.reshape(-1).clone()
            flattened[[p1, p2]] = (flattened[[p1, p2]] + self.theta).clamp(0, 1)
            adv_image = flattened.reshape_as(image)
            domain[[p1, p2]] = False

        return adv_image.detach()

    def compute_jacobian(self, image):
        """Compute the full Jacobian for callers that explicitly request it."""
        with torch.enable_grad():
            var_image = image.detach().requires_grad_(True)
            output = self.model(var_image)
            gradients = [
                torch.autograd.grad(output[0, i], var_image, retain_graph=i + 1 < output.shape[1])[0].reshape(-1)
                for i in range(output.shape[1])
            ]
        return torch.stack(gradients)

    @torch.no_grad()
    def saliency_map(self, jacobian, target_label, increasing, search_space, nb_features):
        """Return a valid pair for a single class index, or (None, None)."""
        target_grad = jacobian[target_label].reshape(-1)
        others_grad = jacobian.sum(dim=0).reshape(-1) - target_grad
        p1, p2 = self._saliency_pair(target_grad, others_grad, increasing, search_space, self.single_loop)
        if p1 is None:
            return None, None
        return (torch.tensor([p1], device=jacobian.device),
                torch.tensor([p2], device=jacobian.device))

    @staticmethod
    def _pair_scores(target_grad, others_grad, increasing, rows, cols):
        alpha = target_grad[rows, None] + target_grad[cols][None, :]
        beta = others_grad[rows, None] + others_grad[cols][None, :]
        valid = rows[:, None] < cols[None, :]
        if increasing:
            valid &= (alpha > 0) & (beta < 0)
        else:
            valid &= (alpha < 0) & (beta > 0)
        return torch.where(valid, -alpha * beta, -torch.inf)

    @staticmethod
    @torch.no_grad()
    def _saliency_pair(target_grad, others_grad, increasing, search_space, single_loop=False):
        """Find the best distinct pair using one- or two-dimensional blocks."""
        indices = torch.nonzero(search_space.reshape(-1), as_tuple=True)[0]
        if indices.numel() < 2:
            return None, None

        best_score = target_grad.new_tensor(-torch.inf)
        best_pair = torch.full((2,), -1, device=indices.device, dtype=torch.long)
        block_size = 256
        for row_start in range(0, len(indices), block_size):
            rows = indices[row_start:row_start + block_size]
            if single_loop:
                scores = JSMA._pair_scores(target_grad, others_grad, increasing, rows, indices)
                score, flat = scores.reshape(-1).max(dim=0)
                row = torch.div(flat, len(indices), rounding_mode='floor')
                col = flat % len(indices)
                pair = torch.stack((rows[row], indices[col]))
            else:
                row_scores = target_grad.new_full((len(rows),), -torch.inf)
                row_cols = torch.full_like(rows, -1)
                for col_start in range(row_start, len(indices), block_size):
                    cols = indices[col_start:col_start + block_size]
                    scores = JSMA._pair_scores(target_grad, others_grad, increasing, rows, cols)
                    local_scores, positions = scores.max(dim=1)
                    row_cols = torch.where(local_scores > row_scores, cols[positions], row_cols)
                    row_scores = torch.maximum(row_scores, local_scores)

                score, row = row_scores.max(dim=0)
                pair = torch.stack((rows[row], row_cols[row]))
            best_pair = torch.where(score > best_score, pair, best_pair)
            best_score = torch.maximum(best_score, score)

        p1, p2 = best_pair.tolist()
        if p1 < 0:
            return None, None
        return p1, p2
