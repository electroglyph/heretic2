# SPDX-License-Identifier: AGPL-3.0-or-later
"""Bayesian optimization for Sparrow's mixed categorical and numeric space."""

from random import Random

import torch
from optuna.samplers import GPSampler


class SparrowSampler(GPSampler):
    """Fit all observations and let expected improvement drive exploration."""

    def __init__(self, *, seed, n_startup_trials, random_percent=0):
        super().__init__(seed=seed, n_startup_trials=n_startup_trials)
        self.seed = seed
        self.random_percent = random_percent
        self.startup = n_startup_trials

    def sample_relative(self, study, trial, search_space):
        if (
            self.random_percent
            and trial.number >= self.startup
            and Random(f"{self.seed}:{trial.number}").random() * 100
            < self.random_percent
        ):
            # Returning no joint proposal delegates the entire trial to RandomSampler.
            return {}
        # Heretic disables gradients for model evaluation. GP fitting needs them on CPU.
        with torch.enable_grad():
            return super().sample_relative(study, trial, search_space)
