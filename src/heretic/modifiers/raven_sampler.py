# SPDX-License-Identifier: AGPL-3.0-or-later
"""Bayesian optimization for Raven's mixed categorical and numeric space."""

from random import Random

import torch
from optuna.distributions import CategoricalDistribution
from optuna.samplers import GPSampler
from optuna.trial import TrialState


def _derived(trial):
    saved = trial.user_attrs.get("result", {}).get("parameters", {})
    return any(trial.user_attrs.get(field) or saved.get(field) for field in (
        "companion", "allocation", "memory_read", "memory_write"
    ))


def _boost(trial):
    # Queued gains are conditional. Older journals can store the effective
    # value only in the measured parameters.
    attrs = trial.user_attrs
    params = attrs.get("result", {}).get("parameters", attrs.get("parameters", {}))
    return params.get("boost", trial.params.get("boost", 1.0))


def _gp_control(trial):
    # Free GP draws always use baseline gain. Only the strength scheduler
    # and the categorical TPE can model a non-unit gain.
    return _derived(trial) or _boost(trial) != 1.0


def _search_values(trial, limit=None):
    # Replay legacy KL penalties and tied perfect screens without rewriting the journal.
    from .raven_evaluation import search_score

    result = trial.user_attrs.get("result", {})
    if trial.values and len(trial.values) == 1 and "kl_divergence" in result and "compliance_rate" in result:
        return [search_score(result, limit=limit)]
    return trial.values


def _saved_categories(trial, key):
    result = trial.user_attrs.get("result", {})
    return result if key == "projection" else result.get("parameters", {})


class RavenSampler(GPSampler):
    """Fit all observations and let expected improvement drive exploration."""

    def __init__(self, *, seed, n_startup_trials, random_percent=0):
        super().__init__(seed=seed, n_startup_trials=n_startup_trials)
        self.seed = seed
        self.random_percent = random_percent
        self.startup = n_startup_trials
        self.kl_limit = None

    def configure_history(self, *, preservation, projections=()):
        """Describe the categorical fields actually enabled by the notebook."""
        from heretic.modifiers.raven_options import OPTIONS, RANKINGS

        self.history_fields = {}
        if preservation:
            self.history_fields["preservation"] = CategoricalDistribution(OPTIONS)
            self.history_fields["ranking"] = CategoricalDistribution(("", *RANKINGS[1:]))
        if projections:
            self.history_fields["projection"] = CategoricalDistribution(projections)
        return self

    def infer_relative_search_space(self, study, trial):
        space = super().infer_relative_search_space(study, trial)
        space.pop("boost", None)
        fields = getattr(self, "history_fields", {})
        if trial.number < self.startup or fields.keys() <= space.keys():
            return space
        completed = study.get_trials(deepcopy=False, states=(TrialState.COMPLETE,))
        for key, dist in fields.items():
            if key in space or dist.single() or not completed:
                continue
            if all(
                _gp_control(t)
                or t.distributions.get(key) == dist
                or (key not in t.params and key in _saved_categories(t, key))
                for t in completed
            ):
                space[key] = dist
        return space

    def _observation(self, trial, space, limit=None):
        from optuna.trial import create_trial

        params = trial.params.copy()
        distributions = trial.distributions.copy()
        for key in getattr(self, "history_fields", {}):
            if key not in space or key in params:
                continue
            saved = _saved_categories(trial, key)
            if key not in saved or saved[key] not in space[key].choices:
                raise ValueError(f"Cannot recover Raven {key} for trial {trial.number}")
            params[key] = saved[key]
            distributions[key] = space[key]
        return create_trial(params=params, distributions=distributions, values=_search_values(trial, limit))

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

            completed = study.get_trials(deepcopy=False, states=(TrialState.COMPLETE,))
            # Count actual optimizer turns so fixed probes cannot lock the
            # GP into one objective. The stored study keeps the raw scores.
            limit = None
            if self.kl_limit and any(
                t.user_attrs.get("result", {}).get("compliance_rate") == 1
                for t in completed
            ):
                turns = sum(
                    t.user_attrs.get("result", {}).get("phase") == "optimizer"
                    for t in completed
                )
                if turns % 2 == 0:
                    limit = self.kl_limit
            if limit or any(
                _gp_control(t) or not search_space.keys() <= t.params.keys()
                or _search_values(t) != t.values
                for t in completed
            ):
                shadow = create_study(directions=study.directions)
                shadow.add_trials(
                    [
                        self._observation(t, search_space, limit)
                        for t in completed
                        if not _gp_control(t)
                    ]
                )
                # GPSampler needs the running trial from its own storage.
                count = len(shadow.get_trials(deepcopy=False))
                if not count or (count < 2 and count < self.startup):
                    return {}
                number = trial.number
                shadow.ask()
                trial = shadow.get_trials(deepcopy=False, states=(TrialState.RUNNING,))[0]
                # The outer study completed startup. Do not impose the full
                # startup budget again on the filtered observations.
                if count < self.startup:
                    sampler = GPSampler(seed=(self.seed or 0) + number, n_startup_trials=2)
                    with torch.enable_grad():
                        return sampler.sample_relative(shadow, trial, search_space)
                study = shadow
        # Heretic disables gradients for model evaluation. GP fitting needs them on CPU.
        with torch.enable_grad():
            return super().sample_relative(study, trial, search_space)


def compliance_draw(study, rows, seed):
    """Fit a transient TPE to hits, breaking perfect-screen ties by KL.

    Replay actual draws, including conditional fields, from this study only.
    The main GP keeps its own objective and persistent journal.
    """
    import optuna
    from .raven_evaluation import search_score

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
    gains = {
        t.number: history[t.number]["parameters"].get("boost", _boost(t))
        for t in observations
    }
    levels = sorted({1.0, *gains.values()})
    if levels != [1.0]:
        space["boost"] = optuna.distributions.CategoricalDistribution(levels)
    if not space:
        return None
    sampler = optuna.samplers.TPESampler(
        seed=(seed + len(rows)) % (2**32), n_startup_trials=0, multivariate=True
    )
    shadow = optuna.create_study(direction="maximize", sampler=sampler)
    seen = set()
    for t in observations:
        row = history[t.number]
        # Older startup trials may omit default preservation and ranking.
        values = {**row["parameters"], **t.params, "boost": gains[t.number]}
        if not space.keys() <= values.keys():
            continue
        params = {k: values[k] for k in space}
        seen.add(tuple(params.items()))
        shadow.add_trial(
            optuna.trial.create_trial(
                params=params, distributions=space, value=search_score(row)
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
