# @Description:
import numpy as np
import torch
import torch.nn.functional as F


class ONE_PIXEL:
    def __init__(self, model, device: str | torch.device = "cpu", pixels_size=40, iters=15, cr=0.75, factor=0.5, pixels_changed=1, is_targeted=False):
        """
        ONE_PIXEL

        https://arxiv.org/abs/1710.08864

        https://github.com/DebangLi/one-pixel-attack-pytorch

        https://github.com/Hyperparticle/one-pixel-attack-keras
        :param model: Model
        :param iters: Number of iterations
        :param pixels_size: Population size (at least 3 when iters > 0)
        :param cr: Probability of inheriting each gene from the crossover partner
        :param factor: Mutation scaling factor in N = child + F*(b-c)
        :param pixels_changed: Number of pixels to change
        :param device: Device for the model
        """
        self.model = model.to(device)
        self.is_targeted = is_targeted

        self.pixels_size = pixels_size
        self.iters = iters
        self.cr = cr
        self.factor = factor
        self.pixels_changed = pixels_changed

    def _initial_population(self, channels):
        """Each candidate contains coordinates and colors for all changed pixels."""
        coordinates = np.random.uniform(0.0, 1.0, size=(self.pixels_size, self.pixels_changed, 2))
        values = np.random.normal(0.5, 0.5, size=(self.pixels_size, self.pixels_changed, channels))
        return np.concatenate((coordinates, np.clip(values, 0, 1)), axis=2).reshape(self.pixels_size, -1)

    def _perturb_batch(self, image, vs):
        channels, height, width = image.shape[1:]
        genes = torch.as_tensor(vs, dtype=image.dtype, device=image.device)
        genes = genes.reshape(len(vs), self.pixels_changed, channels + 2)
        # Mutation may produce a coordinate of exactly 1.
        rows = (genes[:, :, 0] * height).long().clamp(max=height - 1)
        columns = (genes[:, :, 1] * width).long().clamp(max=width - 1)
        perturbed = image.expand(len(vs), -1, -1, -1).clone()
        batch = torch.arange(len(vs), device=image.device)
        # Assign one slot at a time so repeated coordinates have a deterministic last value.
        for pixel in range(self.pixels_changed):
            perturbed[batch, :, rows[:, pixel], columns[:, pixel]] = genes[:, pixel, 2:]
        return perturbed

    @torch.no_grad()
    def perturb(self, image, vi):
        return self._perturb_batch(image, np.asarray(vi).reshape(1, -1))

    def _logits(self, image):
        logits = self.model(image)
        if logits.dtype in (torch.float16, torch.bfloat16):
            logits = logits.float()
        return logits

    @torch.no_grad()
    def _evaluate_population(self, vs, image, label):
        """Return label log probabilities and prediction-based success flags."""
        label = label.reshape(-1)
        scores, successes = [], []
        for start in range(0, len(vs), 128):
            perturbed = self._perturb_batch(image, vs[start:start + 128])
            logits = self._logits(perturbed)
            # Preserve score differences when the label probability is close to one.
            label_indices = label.expand(logits.size(0), 1)
            label_logits = logits.gather(1, label_indices).squeeze(1)
            other_logits = logits.scatter(1, label_indices, -torch.inf)
            scores.append(-F.softplus(other_logits.logsumexp(dim=1) - label_logits))
            matches = logits.argmax(dim=1).eq(label)
            successes.append(matches if self.is_targeted else ~matches)
        return torch.cat(scores).cpu().numpy(), torch.cat(successes).cpu().numpy()

    def evaluate(self, vs: np.ndarray, img, label) -> np.ndarray:
        return np.exp(self._evaluate_population(vs, img, label)[0])

    @torch.no_grad()
    def fitness(self, image, label):
        probabilities = self._logits(image).softmax(dim=1)
        return probabilities.gather(1, label.reshape(1, 1)).item()

    def select_parents(self, scores):
        """Select two different parents per child using roulette-wheel selection."""
        scores = scores.astype(np.float64)
        if self.is_targeted:
            fitness = np.exp(scores - scores.max())
        else:
            fitness = -np.expm1(scores)

        max_fitness = fitness.max()
        if max_fitness == 0:
            probabilities = np.full(len(scores), 1 / len(scores))
        else:
            # Keep every individual eligible as a second parent.
            weights = np.maximum(fitness / max_fitness, np.finfo(np.float64).tiny)
            probabilities = weights / weights.sum()
        return np.array([
            np.random.choice(len(scores), 2, replace=False, p=probabilities)
            for _ in range(len(scores))
        ])

    def crossover(self, population, parents):
        """Mix each selected pair using binomial crossover."""
        population_size, dimensions = population.shape
        indices = np.arange(population_size)
        first = population[parents[:, 0]]
        second = population[parents[:, 1]]
        mask = np.random.random(population.shape) < self.cr
        # Every child inherits at least one gene from its second parent.
        mask[indices, np.random.randint(dimensions, size=population_size)] = True
        return np.where(mask, second, first)

    def mutate(self, children, population, first_parents):
        """Add a scaled difference between two individuals to each child."""
        indices = np.arange(len(population))
        donors = np.array([
            np.random.choice(indices[indices != parent], 2, replace=False)
            for parent in first_parents
        ])
        first = population[donors[:, 0]]
        second = population[donors[:, 1]]
        return np.clip(children + self.factor * (first - second), 0, 1)

    def evolve(self, population, scores):
        """Select parents, cross them, and mutate the resulting children."""
        # 3. Select parents according to fitness.
        parents = self.select_parents(scores)

        # 4. Cross each pair of parents.
        children = self.crossover(population, parents)

        # 5. Mutate the children using differences from the original population.
        return self.mutate(children, population, parents[:, 0])

    def select(self, population, scores, trials, trial_scores):
        """Keep the better candidate from each population-trial pair."""
        improved = (trial_scores > scores) if self.is_targeted else (trial_scores < scores)
        population[improved] = trials[improved]
        scores[improved] = trial_scores[improved]
        return population, scores

    def _best_index(self, fitness, success=None):
        indices = np.flatnonzero(success) if success is not None else np.arange(len(fitness))
        best = np.argmax(fitness[indices]) if self.is_targeted else np.argmin(fitness[indices])
        return indices[best]

    @torch.no_grad()
    def attack(self, image, target):
        labels = target.argmax(dim=1)
        result = torch.empty_like(image)
        for index in range(image.size(0)):
            result[index:index + 1] = self._attack_single(image[index:index + 1], labels[index:index + 1])
        return result

    def _attack_single(self, image, target):
        # 1. Initialize the population.
        population = self._initial_population(image.shape[1])

        # 2. Evaluate the initial population and stop if an attack succeeds.
        scores, success = self._evaluate_population(population, image, target)
        if success.any():
            return self.perturb(image, population[self._best_index(scores, success)])

        for _ in range(self.iters):
            # 3-5. Select parents, cross them, and mutate the children.
            trials = self.evolve(population, scores)

            # 6. Evaluate trials and stop if an attack succeeds.
            trial_scores, success = self._evaluate_population(trials, image, target)
            if success.any():
                return self.perturb(image, trials[self._best_index(trial_scores, success)])

            # 7. Select the next generation and repeat until the iteration limit.
            population, scores = self.select(population, scores, trials, trial_scores)

        return self.perturb(image, population[self._best_index(scores)])
