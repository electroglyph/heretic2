# SPDX-License-Identifier: AGPL-3.0-or-later
import optuna
import pytest
import torch
from optuna.samplers import GPSampler

from heretic.modifiers.raven_search import RavenSearch


@pytest.mark.parametrize("random_percent", [0, 100])
@torch.no_grad()
def test_sampler_fits_only_during_proposal(monkeypatch, random_percent):
    calls = []
    sample = GPSampler.sample_relative

    def track(self, study, trial, space):
        assert torch.is_grad_enabled()
        if space and trial.number >= 3:
            calls.append(trial.number)
        return sample(self, study, trial, space)

    monkeypatch.setattr(GPSampler, "sample_relative", track)
    sampler = RavenSearch.sampler_class(
        seed=1, n_startup_trials=3, random_percent=random_percent
    )
    study = optuna.create_study(sampler=sampler, direction="maximize")
    for i in range(5):
        trial = study.ask()
        category = trial.suggest_categorical("color", ["a", "b"])
        x = trial.suggest_float("size", 0.1, 1.0, log=True)
        assert not torch.is_grad_enabled()
        study.tell(trial, x + (category == "a"))
    assert calls == ([] if random_percent else [3, 4])
    assert len(study.trials) == 5


@torch.no_grad()
def test_stream_input_fit_stays_in_joint_gp_after_mixed_startup(monkeypatch):
    from types import SimpleNamespace

    from heretic.config import QuantizationMethod
    from heretic.modifiers.raven_search import Settings

    mod = RavenSearch(SimpleNamespace(quantization=QuantizationMethod.NONE), Settings())
    mod.modules = dict.fromkeys(range(3))
    mod.bases = dict.fromkeys(mod.modules, torch.eye(2))
    mod.max_rank = mod.radius = 2
    mod.ridges = [0.1, 1.0]
    mod.stream_fit = SimpleNamespace(peak=1)
    mod.preservation_risk = {0: 1.0}
    sampler = mod.sampler_class(seed=9, n_startup_trials=3)
    study = optuna.create_study(sampler=sampler, direction="maximize")
    for source in mod.bases:
        mode = mod.input_fit_limit(source)
        study.enqueue_trial({"source": source, "input_fit": mode})
        trial = study.ask()
        params = mod.suggest_parameters(None, trial)
        assert params.input_fit == mode
        study.tell(trial, float(mode))

    def fail_independent(study, trial, name, distribution):
        pytest.fail(f"{name} fell back to independent sampling")

    monkeypatch.setattr(sampler, "sample_independent", fail_independent)
    trial = study.ask()
    params = mod.suggest_parameters(None, trial)
    assert 0 <= params.input_fit <= mod.input_fit_limit(params.source)
    assert len({t.distributions["input_fit"] for t in study.trials}) == 1
    study.tell(trial, 0.5)
    for source in mod.bases:
        for mode in range(mod.input_fit_limit(mod.stream_fit.peak) + 1):
            fixed = optuna.trial.FixedTrial({"input_fit": mode})
            assert mod.suggest_input_fit(fixed, source) == min(
                mode, mod.input_fit_limit(source)
            )
