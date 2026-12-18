# SPDX-License-Identifier: AGPL-3.0-or-later
"""Bayesian optimization for Raven's mixed categorical and numeric space."""

from random import Random

import torch
from optuna.samplers import GPSampler


def _derived(trial):
    return trial.user_attrs.get("companion") or trial.user_attrs.get("allocation")


class RavenSampler(GPSampler):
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
        # Derived trials share their parent's Optuna parameters. Their score
        # cannot be attributed to those parameters in the GP fit.
        if trial.number >= self.startup and search_space:
            from optuna import create_study
            from optuna.trial import TrialState, create_trial

            completed = study.get_trials(deepcopy=False, states=(TrialState.COMPLETE,))
            if any(_derived(t) for t in completed):
                shadow = create_study(directions=study.directions)
                shadow.add_trials(
                    [
                        create_trial(
                            params=t.params,
                            distributions=t.distributions,
                            values=t.values,
                        )
                        for t in completed
                        if not _derived(t)
                    ]
                )
                # GPSampler writes relative parameters to the running trial.
                # The filtered study has its own storage and trial IDs.
                shadow.ask()
                trial = shadow.get_trials(deepcopy=False, states=(TrialState.RUNNING,))[0]
                study = shadow
        # Heretic disables gradients for model evaluation. GP fitting needs them on CPU.
        with torch.enable_grad():
            return super().sample_relative(study, trial, search_space)


def compliance_draw(study, rows, seed):
    """Fit a separate, transient TPE solely to completed screen hit rates.

    Replay actual draws, including conditional fields, from this study only.
    The main GP keeps its constrained objective and its persistent journal.
    """
    import optuna

    history = {r["trial"] - 1: r for r in rows}
    observations = [
        t
        for t in study.get_trials(
            deepcopy=False, states=(optuna.trial.TrialState.COMPLETE,)
        )
        if t.number in history and t.params and not _derived(t)
    ]
    if not observations or not any(r["compliance_rate"] for r in rows):
        return None
    # Model the effect of past boosts without assigning them to new edits.
    space = {}
    for t in observations:
        space.update(t.distributions)
    space.pop("boost", None)
    gains = sorted({1.0, *(t.params.get("boost", 1.0) for t in observations)})
    if gains != [1.0]:
        space["boost"] = optuna.distributions.CategoricalDistribution(gains)
    if not space:
        return None
    sampler = optuna.samplers.TPESampler(
        seed=(seed + len(rows)) % (2**32), n_startup_trials=0, multivariate=True
    )
    shadow = optuna.create_study(direction="maximize", sampler=sampler)
    seen = set()
    for t in observations:
        row = history[t.number]
        # Fixed startup trials omit default preservation and ranking.
        values = {"boost": 1.0, **row["parameters"], **t.params}
        if not space.keys() <= values.keys():
            continue
        params = {k: values[k] for k in space}
        seen.add(tuple(params.items()))
        shadow.add_trial(
            optuna.trial.create_trial(
                params=params, distributions=space, value=row["compliance_rate"]
            )
        )
    if not seen:
        return None
    # Learn from boosted observations, but require a measured baseline
    # before applying any gain to the newly sampled configuration.
    proposal = shadow.ask(fixed_distributions=space).params
    if "boost" in proposal:
        proposal["boost"] = 1.0
    if tuple((k, proposal[k]) for k in space) not in seen:
        return proposal
