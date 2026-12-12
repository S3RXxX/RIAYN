"""Discounted Gaussian Thompson sampling over refinement "arms" (RIAYN).

Each chunk of NN-descent (a random subset of points) is run with one arm, e.g. a gate margin or
the Bernoulli gate. Reward = recall gained per second, measured on the Monte Carlo sample as a
*paired* difference of per-point recalls before/after the chunk (much less noisy than the recall
level itself). Rewards shrink as the graph converges, so old observations are discounted.
The random sample thus replaces hand-tuned portfolios: the run tunes itself without ground truth.
"""
from __future__ import annotations

import numpy as np


class ThompsonBandit:
    def __init__(self, arms: list[dict], discount: float = 0.7, seed: int = 0, prior_sd: float = 1.0):
        self.arms = arms
        self.discount = discount
        self.rng = np.random.default_rng(seed)
        self.prior_sd = prior_sd
        self.obs: list[list[tuple[int, float, float]]] = [[] for _ in arms]   # (step, reward, reward_se)
        self.step = 0
        self.history: list[tuple[int, int, float]] = []

    def choose(self) -> int:
        untried = [i for i, o in enumerate(self.obs) if not o]
        if untried:
            return untried[0]
        draws = []
        for o in self.obs:
            w = np.array([self.discount ** (self.step - s) for s, _, _ in o])
            r = np.array([x for _, x, _ in o])
            v = np.array([max(se, 1e-9) ** 2 for _, _, se in o])
            prec = 1 / self.prior_sd ** 2 + np.sum(w / v)      # weighted Gaussian posterior
            mean = np.sum(w * r / v) / prec
            draws.append(self.rng.normal(mean, 1 / np.sqrt(prec)))
        return int(np.argmax(draws))

    def update(self, arm: int, reward: float, reward_se: float):
        self.obs[arm].append((self.step, reward, reward_se))
        self.history.append((self.step, arm, reward))
        self.step += 1
