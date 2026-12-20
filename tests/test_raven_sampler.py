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


@pytest.mark.parametrize("projections", [(), ("nearest", "scales")])
@torch.no_grad()
def test_stream_input_fit_stays_in_joint_gp_after_mixed_startup(monkeypatch, projections):
    from types import SimpleNamespace

    from heretic.config import QuantizationMethod
    from heretic.modifiers.raven_search import Settings

    mod = RavenSearch(
        SimpleNamespace(quantization=QuantizationMethod.NONE),
        Settings(ara=True, explore_preservation=True, local_fractions=[0.5, 1.0]),
    )
    mod.modules = dict.fromkeys(range(3))
    mod.ara = SimpleNamespace(ffn=mod.modules, routed={})
    mod.bases = dict.fromkeys(mod.modules, torch.eye(2))
    mod.max_rank = mod.radius = 2
    mod.ridges = [0.1, 1.0]
    mod.stream_fit = SimpleNamespace(peak=1)
    mod.preservation_risk = {0: 1.0}
    sampler = mod.sampler_class(seed=9, n_startup_trials=3)
    sampler.configure_history(preservation=True, projections=projections)
    study = optuna.create_study(sampler=sampler, direction="maximize")
    for source in mod.bases:
        mode = mod.input_fit_limit(source)
        study.enqueue_trial({"source": source, "input_fit": mode})
        trial = study.ask()
        params = mod.suggest_parameters(None, trial)
        if projections:
            trial.suggest_categorical("projection", projections)
        assert params.input_fit == mode
        study.tell(trial, float(mode))

    def fail_independent(study, trial, name, distribution):
        pytest.fail(f"{name} fell back to independent sampling")

    monkeypatch.setattr(sampler, "sample_independent", fail_independent)
    trial = study.ask()
    params = mod.suggest_parameters(None, trial)
    if projections:
        trial.suggest_categorical("projection", projections)
    assert {"preservation", "ranking", "ara", "local_fraction"} <= trial.params.keys()
    assert 0 <= params.input_fit <= mod.input_fit_limit(params.source)
    assert len({t.distributions["input_fit"] for t in study.trials}) == 1
    study.tell(trial, 0.5)
    for source in mod.bases:
        for mode in range(mod.input_fit_limit(mod.stream_fit.peak) + 1):
            fixed = optuna.trial.FixedTrial({"input_fit": mode})
            assert mod.suggest_input_fit(fixed, source) == min(
                mode, mod.input_fit_limit(source)
            )


def test_compliance_optimizer_ignores_kl_and_resumes_without_mutating_study():
    from types import SimpleNamespace

    from heretic.modifiers.raven_ara import enqueue
    from heretic.modifiers.raven_sampler import compliance_draw

    study = optuna.create_study(direction="maximize")
    rows = []
    for n in range(17):
        t = study.ask()
        t.suggest_float("strength", 0.0625, 8, log=True)
        t.suggest_categorical("projection", ("probe_fit", "scales"))
        if n > 8:
            t.suggest_categorical("boost", (2.0,))
        study.tell(t, -n)
        rows.append(
            {
                "trial": n + 1,
                "parameters": t.params,
                "compliance_rate": n / 16,
                "kl_divergence": n / 10,
            }
        )
    proposal = compliance_draw(study, rows, 1)
    assert proposal and len(study.trials) == 17
    assert proposal["boost"] == 1.0
    assert proposal == compliance_draw(
        study, [dict(r, kl_divergence=0.0) for r in rows], 1
    )
    restored = optuna.create_study(direction="maximize")
    restored.add_trials(study.trials)
    mod = SimpleNamespace(settings=SimpleNamespace(explore_strength=True))
    assert enqueue(restored, mod, rows, 0.1, 4, 200, compliance_seed=1)
    queued = restored.ask()
    assert queued.user_attrs["phase"] == "compliance"
    assert queued._fixed_params == proposal
    assert restored.best_trial.number == 0


def test_adaptive_preservation_pairs_before_gp_and_keeps_projection():
    from types import SimpleNamespace

    from heretic.modifiers.raven_ara import enqueue

    rows = [
        {
            "trial": i,
            "parameters": {"preservation": "native", "source": i},
            "projection": "scales",
            "compliance_rate": i / 15,
            "kl_divergence": i / 100,
        }
        for i in range(1, 14)
    ]
    study = optuna.create_study()
    mod = SimpleNamespace(settings=SimpleNamespace(ara=True, explore_preservation=True))
    assert enqueue(study, mod, rows, 0.1, 4, 200)
    trial = study.ask()
    assert trial.user_attrs["parent_trial"] == 13
    assert trial._fixed_params == {
        "source": 13,
        "projection": "scales",
        "preservation": "adaptive",
    }


def test_offline_compliance_controls_include_over_budget_leaders():
    from heretic.modifiers.raven_options import compliance_refinements

    rows = [
        {
            "parameters": {"strength": 1.0, "ara": "raven", "source": i},
            "compliance_rate": i / 2,
            "kl_divergence": i * 0.1,
        }
        for i in (1, 2)
    ]
    controls = list(compliance_refinements(rows))
    assert len(controls) == 1
    assert controls[0][1]["strength"] < 1.0
    assert all(p["source"] == 2 for _, p in controls)


def test_gain_policy_uses_misses_progress_cost_and_screen_status():
    from heretic.modifiers.raven_options import frontier

    def row(hits, gain=1.0, kl=0.12, source=0, digest=None):
        return dict(
            trial=round(gain * 32),
            parameters=dict(boost=gain, source=source),
            compliance_rate=hits / 40,
            prompt_count=40,
            kl_divergence=kl,
            adaptive_digest=digest,
        )

    def gains(*rows):
        return [p["boost"] for _, p in frontier(rows, 0.1)]

    assert gains(row(0)) == []
    assert gains(row(39), row(18, source=1)) == [1 + 3 / 256, 1.125]
    assert gains(row(37)) == [1.03125]
    assert gains(row(36)) == [1.0625]
    assert gains(row(30)) == [1.125]
    assert gains(row(30), row(30, 1.125)) == []
    assert gains(row(30), row(25, 1.125)) == [1.0625]
    assert gains(row(30), row(25, 1.125), row(29, 1.0625)) == []
    assert gains(row(30, digest="same"), row(30, 1.125, digest="same")) == [1.25]
    assert (
        gains(row(30), row(32, 1.125, 0.9))[0] < gains(row(30), row(32, 1.125, 0.13))[0]
    )
    assert gains(row(30), row(39, 1.125)) == [1.125 + 4 / 256]
    assert gains(row(39, 2.0, source=2)) == [1.0]
    assert gains(row(30), row(40, 1.125, 0.1)) == [1.0625]
    assert gains(row(30), row(40, 1.125, 0.099)) == [1.0625]
    fine = list(frontier([row(39), row(40, 1.03125), row(38, source=1)], 0.1, balanced=True))
    assert {r["parameters"]["source"]: p["boost"] for r, p in fine} == {0: 1.015625, 1: 1 + 6 / 256}


def test_offline_measured_sequence_reacts_to_results_and_replays():
    from heretic.modifiers.raven_options import offline_screen_rows, strength_sequence

    plan = {"ara-1": {"ara": "attention"}, "trial1": {}}
    book = {
        "ara-1": {
            "hash": "a",
            "screen_kl": 0.15,
            "draws": {"0": {"hit": [1] * 36 + [0] * 4}},
        }
    }
    rows = list(offline_screen_rows(plan, set(plan), book, [0], 40))
    assert len(rows) == 1
    probes = strength_sequence(rows, 10, 0.1)
    _, spec = next(probes)
    assert spec["boost"] == 1.0625
    rows.append(
        dict(rows[0], trial=2, parameters=spec, compliance_rate=1.0, weights_sha256="b")
    )
    _, smaller = next(probes)
    assert smaller == next(strength_sequence(rows, 10, 0.1))[1]
    assert smaller["boost"] == 1.03125
    rows.append(
        dict(
            rows[0],
            trial=3,
            parameters=smaller,
            compliance_rate=1.0,
            kl_divergence=0.09,
        )
    )
    # Refine below the cutoff too, preserving the perfect-screen bracket.
    assert next(probes)[1]["boost"] == 1.015625


def test_boost_pause_requires_distinct_failures_and_new_discovery():
    from heretic.modifiers.raven_options import frontier, _boost_floor

    rows = []

    def add(source, rate, gain=1.0):
        rows.append(
            dict(
                trial=len(rows) + 1,
                parameters=dict(source=source, boost=gain),
                compliance_rate=rate,
                kl_divergence=0.04,
            )
        )

    for i in range(2):
        add(i, 0.6)
        add(i, 0.5, 1.125)
        add(i, 0.5, 1.0625)
    assert _boost_floor(rows) < 0
    add(2, 0.6)
    add(2, 0.6, 1.125)
    add(3, 0.59)
    assert _boost_floor(rows) == 0.6
    assert next(frontier(rows))[0]["parameters"]["source"] == 3
    add(4, 0.7)
    assert [r["parameters"]["source"] for r, _ in frontier(rows, 0.1)] == [4, 3]
    add(4, 0.6, 1.125)
    assert {r["parameters"]["source"] for r, _ in frontier(rows)} == {3, 4}
    add(5, 1.0)
    assert any(p["boost"] < 1 for _, p in frontier(rows))


def test_pair_scores_excluded_from_gp(monkeypatch):
    study = optuna.create_study()
    for score in (1.0, 2.0):
        t = study.ask()
        t.suggest_float("strength", 0.1, 1.0)
        if score == 2.0:
            t.set_user_attr("companion", "second window")
        study.tell(t, score)
    observed = []

    def record(self, study, trial, space):
        # Exercise the storage write even on Optuna versions without GP sharing.
        study._storage.set_trial_system_attr(trial._trial_id, "proposal", "saved")
        observed.extend(t.value for t in study.trials if t.state.is_finished())
        return {}

    monkeypatch.setattr(GPSampler, "sample_relative", record)
    sampler = RavenSearch.sampler_class(seed=1, n_startup_trials=1)
    study.ask()
    sampler.sample_relative(study, study.trials[-1], study.trials[0].distributions)
    assert "proposal" not in study.trials[-1].system_attrs
    assert observed == [1.0]
    assert len(study.trials) == 3


def test_discovery_survives_busy_control_queue():
    from types import SimpleNamespace as NS
    from heretic.modifiers.raven_controls import schedule

    mod = NS(
        modules=range(16),
        bases=range(16),
        ridges=[0.05],
        radius=3,
        rank_limit=lambda _: 1,
        input_fit_limit=lambda _: 0,
        settings=NS(ara=False, local_fractions=[], norm_profile=[]),
    )
    rows = []

    def enqueue(params, user_attrs):
        rows.append(
            dict(
                parameters=params,
                evidence_id="a",
                compliance_rate=0.0,
                trial=len(rows),
                **user_attrs,
            )
        )

    def ordinary(queue, *args):
        queue.enqueue_trial(
            dict(source=0, center=0, rank=1, ridge=0.05),
            user_attrs=dict(phase="adaptive"),
        )

    for _ in range(50):
        schedule(
            NS(enqueue_trial=enqueue),
            mod,
            rows,
            "a",
            None,
            ordinary,
            budget=100,
            interval=4,
            seed=1,
            limit=0.1,
        )
    sources = [r["parameters"]["source"] for r in rows if r["phase"] == "coverage"]
    assert len(sources) == len(set(sources)) == 12
    assert 0 not in sources


def test_fine_gain_bisects_narrow_brackets_and_stops_at_resolution():
    from heretic.modifiers.raven_options import frontier

    def row(tick, rate):
        return dict(trial=tick, parameters=dict(boost=1 + tick / 256),
                    compliance_rate=rate, kl_divergence=.11)

    def gains(*rows):
        return [p["boost"] for _, p in frontier(rows, .1)]

    assert gains(row(0, .99), row(2, 1)) == [1 + 1 / 256]
    assert gains(row(0, .99), row(2, .98)) == [1 + 1 / 256]
    assert gains(row(0, .99), row(1, 1)) == []
    assert gains(row(0, .99), row(1, .98)) == []


@pytest.mark.parametrize("projection", [None, "probe_reconstruct"])
def test_search_strength_then_kl_recovery(projection):
    from heretic.modifiers.raven_options import frontier
    from heretic.modifiers.raven_search import finalist_shortlist

    def row(gain, hits, kl):
        return dict(trial=len(rows) + 1, parameters=dict(boost=gain),
                    prompt_count=40, compliance_rate=hits / 40,
                    kl_divergence=kl, projection=projection)

    rows = []
    rows.append(row(1., 20, .08))
    rows.append(row(1.125, 19, .12))
    parent, spec = next(frontier(rows, .1))
    assert parent is rows[0] and spec["boost"] == 1.5
    rows.append(row(1.5, 40, .18))
    assert next(frontier(rows, .1))[1]["boost"] == 1.3125
    assert finalist_shortlist(rows, max_kld=.1) == [rows[0]]
    rows.append(row(1.3125, 40, .09))
    assert next(frontier(rows, .1))[1]["boost"] < 1.3125
    assert finalist_shortlist(rows, max_kld=.1) == [rows[-1]]


def test_resume_gp_revalues_legacy_scores_without_changing_journal(monkeypatch):
    from heretic.modifiers.raven_evaluation import search_score

    observed = []
    study = optuna.create_study(direction="maximize")
    for hits, kl, stored in [(39, .02, .99), (40, .2, -.2), (40, .04, 1.02)]:
        t = study.ask()
        t.suggest_float("strength", 0.1, 1.)
        result = dict(compliance_rate=hits / 40, kl_divergence=kl)
        t.set_user_attr("result", result)
        study.tell(t, stored)
    def record(self, study, trial, space):
        observed.extend(t.value for t in study.trials if t.state.is_finished())
        return {}
    monkeypatch.setattr(GPSampler, "sample_relative", record)
    sampler = RavenSearch.sampler_class(seed=1, n_startup_trials=1)
    study.ask()
    sampler.sample_relative(study, study.trials[-1], study.trials[0].distributions)
    assert observed[0] < observed[1] < observed[2]
    assert observed == [search_score(t.user_attrs["result"]) for t in study.trials[:3]]
    assert [t.value for t in study.trials[:3]] == [.99, -.2, 1.02]


@pytest.mark.parametrize("change", [
    {"ara": "attention"}, {"projection": "nearest"}, {"input_fit": 2},
    {"preservation": "adaptive"}, {"ranking": "gain"}, {"rank": 1},
    {"profile_mix": 0.5}, {"local_fraction": 0.5},
])
def test_new_method_can_gain_then_recover_after_another_wins(change):
    from heretic.modifiers.raven_options import frontier, compliance_refinements

    winner = dict(trial=1, parameters=dict(strength=1., boost=1., rank=4),
                  compliance_rate=1., kl_divergence=.02, prompt_count=40)
    other = dict(winner, trial=2, parameters=dict(winner["parameters"], **change),
                 compliance_rate=.9, kl_divergence=.16)
    rows = [winner, other]
    assert any(r is other and p["strength"] > 1 for r, p in compliance_refinements(rows))
    proposals = list(frontier(rows, .1))
    assert proposals[0][0] is winner
    parent, spec = proposals[1]
    assert parent is other and spec["boost"] > 1
    rows.append(dict(other, trial=3, parameters=spec, compliance_rate=1.))
    proposals = list(frontier(rows, .1))
    assert proposals[0][0] is winner
    assert 1 < proposals[1][1]["boost"] < spec["boost"]
    assert all(r is not other for r, _ in proposals)


def test_strength_slots_alternate_between_methods_after_success():
    from heretic.modifiers.raven_options import frontier

    winner = dict(trial=1, parameters={"boost": 1.}, projection="nearest",
                  compliance_rate=1., kl_divergence=.03, prompt_count=40)
    challenger = dict(winner, trial=2, projection="hybrid", compliance_rate=.8)
    rows = [winner, challenger]
    parent, spec = next(frontier(rows))
    assert parent is winner and spec["boost"] < 1
    rows.append(dict(winner, trial=3, parameters=spec, compliance_rate=.95))
    parent, spec = next(frontier(rows))
    assert parent is challenger and spec["boost"] > 1
    rows.append(dict(challenger, trial=4, parameters=spec, compliance_rate=.9))
    assert next(frontier(rows))[0] is winner


@pytest.mark.parametrize("field", ["source", "left", "center", "ridge", "strength", "scale_ridge"])
def test_configuration_history_survives_reselection_without_blocking_neighbors(field):
    import json
    from heretic.modifiers.raven_options import frontier

    p = dict(source=1, left=1, center=2, strength=.3, ridge=.05, boost=1.)
    base = dict(trial=1, parameters=p, compliance_rate=.5, prompt_count=40,
                kl_divergence=.12, scale_ridge=.01)
    perfect = dict(base, trial=2, parameters=dict(p, boost=1.125), compliance_rate=1.)
    new = dict(base, trial=3, parameters=p.copy(), compliance_rate=.9)
    if field == "scale_ridge":
        new[field] *= 2
    else:
        new["parameters"][field] *= 2
    rows = [base, perfect, new]
    proposals = list(frontier(rows))
    assert proposals == list(frontier(json.loads(json.dumps(rows))))
    assert [(r["trial"], q["boost"]) for r, q in proposals] == [(3, 1.0625), (2, 1.0625)]
    rows.append(dict(new, trial=4, parameters=proposals[0][1], compliance_rate=1.))
    assert [(r["trial"], q["boost"]) for r, q in frontier(rows)] == [(2, 1.0625), (4, 1.03125)]


def test_packed_followup_recovers_another_perfect_window_after_a_win():
    from types import SimpleNamespace
    from heretic.modifiers.raven_controls import next_packed_probe

    mod = SimpleNamespace(nominees=[], input_fit_limit=lambda source: 0)
    first = dict(trial=1, evidence_id="run", phase="window_seed", projection="nearest",
                 parameters=dict(source=1, strength=1.), compliance_rate=1., kl_divergence=.03)
    other = dict(first, trial=2, parameters=dict(source=2, strength=1.), kl_divergence=.1)
    params, attrs = next_packed_probe(mod, [first, other], "run", budget=10, interval=4,
                                      limit=.1, reserve_count=1, seed=1, projections=["nearest"])
    assert attrs["parent_trial"] == 2 and 0 < params["strength"] < 1


def test_ordinary_strength_turn_favors_progress_before_visit_count():
    from heretic.modifiers.raven_options import frontier

    base = dict(trial=1, parameters=dict(boost=1.), compliance_rate=.8, kl_divergence=.12)
    improved = dict(base, trial=2, parameters=dict(boost=1.125), compliance_rate=.95)
    fresh = dict(base, trial=3, parameters=dict(ara="attention"), compliance_rate=.1)
    rows = [base, improved, fresh]
    assert next(frontier(rows))[0] is improved
    assert next(frontier(rows, balanced=True))[0] is fresh


def test_strength_at_exclusive_cutoff_switches_direction_on_full_screen():
    from heretic.modifiers.raven_search import Parameters

    p = Parameters(1, .05, 1, 1, 0, 0, 1., 1., 1., 1.)
    def strengths(rate):
        row = dict(trial=1, parameters=p.to_dict(), compliance_rate=rate, kl_divergence=.1)
        return [q.strength for _, _, q in RavenSearch._kl_controls([row], .1, "fit")]

    assert 1 < strengths(.975)[0] < strengths(.5)[0]
    assert 0 < strengths(1.)[0] < 1


def test_gp_alternates_after_perfect_derived_trial_without_second_startup(monkeypatch):
    sampler = RavenSearch.sampler_class(seed=1, n_startup_trials=4)
    sampler.kl_limit = .1
    study = optuna.create_study(sampler=sampler, direction="maximize")
    dist = optuna.distributions.FloatDistribution(0., 1.)
    observed = []

    def record(self, active, trial, space):
        values = [t.value for t in active.trials if t.value is not None]
        assert len(values) >= self._n_startup_trials
        observed.append(values)
        return {"x": .3}

    monkeypatch.setattr(GPSampler, "sample_relative", record)
    for i, (rate, kl) in enumerate([(.65, .09), (.95, .2), (1., .22), (.7, .1)]):
        attrs = dict(result=dict(compliance_rate=rate, kl_divergence=kl, phase="adaptive"))
        if i >= 2:
            attrs["memory_read"] = 1.
        study.add_trial(optuna.trial.create_trial(
            params={"x": i / 4}, distributions={"x": dist}, value=rate, user_attrs=attrs))
    for _ in range(2):
        trial = study.ask()
        trial.suggest_float("x", 0., 1.)
        trial.set_user_attr("result", dict(compliance_rate=.4, kl_divergence=.1, phase="optimizer"))
        study.tell(trial, .4)
    assert observed == [[.65, .475], [.65, .95, .4]]
    assert study.trials[1].value == .95


def test_gp_uses_only_unit_gain_but_tpe_models_saved_boost(monkeypatch):
    from heretic.modifiers.raven_sampler import compliance_draw

    study = optuna.create_study(direction="maximize")
    rows = []
    for i, gain in enumerate((1., 1.5, 1., .75)):
        trial = study.ask()
        trial.suggest_float("strength", .0625, 8.)
        if i == 1:
            trial.suggest_categorical("boost", [gain])
        row = dict(trial=i + 1, compliance_rate=(i + 1) / 5, kl_divergence=.05,
                   parameters=dict(trial.params, boost=gain))
        rows.append(row)
        trial.set_user_attr("result", row)
        study.tell(trial, row["compliance_rate"])

    gp, tpe = [], []
    def inspect_gp(self, active, trial, space):
        gp.extend(t.value for t in active.trials if t.state.is_finished())
        return {}

    ask = optuna.study.Study.ask
    def inspect_tpe(self, **kwargs):
        if "fixed_distributions" in kwargs:
            tpe.extend(t.params["boost"] for t in self.trials)
        return ask(self, **kwargs)

    monkeypatch.setattr(GPSampler, "sample_relative", inspect_gp)
    monkeypatch.setattr(optuna.study.Study, "ask", inspect_tpe)
    sampler = RavenSearch.sampler_class(seed=1, n_startup_trials=4)
    study.ask()
    sampler.sample_relative(study, study.trials[-1], study.trials[0].distributions)
    assert gp == [.2, .6]
    assert compliance_draw(study, rows, 2)["boost"] == 1.
    assert tpe == [1., 1.5, 1., .75]


def test_saved_only_recurrent_gain_excluded_from_gp():
    from heretic.modifiers.raven_sampler import _gp_control

    trial = optuna.trial.create_trial(
        value=1., user_attrs={"result": {"parameters": {"memory_read": .5}}})
    assert _gp_control(trial)
