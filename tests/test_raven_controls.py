from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from heretic.modifiers.raven_controls import paired_followup, record_comparison
from heretic.modifiers.raven_diagnostics import finalist_arms, summarize_drift
from heretic.modifiers.raven_search import Parameters, RavenSearch


def test_packed_adaptive_replays_parent_projection():
    p = Parameters(2, 1.0, 2, 2, 1, 1, 1.0, 1.0, 1.0, 1.0)
    parent = {"trial": 1, "projection": "a", "parameters": dict(p.to_dict(), rank=1)}
    other = {"trial": 2, "projection": "b", "parameters": p.to_dict()}
    model = SimpleNamespace(
        modify_model=lambda *_: None,
        reset_model=lambda *_: None,
        _applied_digest=lambda: model.method,
    )
    candidates = [("fit", 1, p)]
    params, attrs = RavenSearch._unique_probe(
        model, None, [parent, other], candidates, projection="b"
    )
    assert params["projection"] == attrs["adaptive_digest"] == "a"
    other["adaptive_digest"] = "a"
    assert (
        RavenSearch._unique_probe(
            model, None, [parent, other], candidates, projection="b"
        )
        is None
    )


def test_packed_followup_after_journal_round_trip():
    p = Parameters(2, 1.0, 2, 2, 1, 1, 1.0, 1.0, 1.0, 1.0)
    row = {
        "trial": 1,
        "phase": "optimizer",
        "projection": "a",
        "parameters": p.to_dict(),
        "compliance_rate": 0.5,
        "kl_divergence": 0.05,
        "evidence_id": "id",
        "hit_indices": [1],
        "clipped_writers": [1],
        "amounts": {"1": 0.25},
        "requested_amounts": {"1": 0.5},
    }
    model = SimpleNamespace(input_fit_limit=lambda _: 2)

    def follow():
        return paired_followup(
            model,
            [row],
            max_kld=0.1,
            interval=4,
            clipped_fraction=0.5,
            seed=0,
            score=lambda _: 0,
        )

    params, attrs = follow()
    assert attrs["origin"] == "clipping_control"
    assert params["strength"] == pytest.approx(0.45)
    row["clipped_writers"] = []
    params, attrs = follow()
    assert attrs["changed_field"] == "omit_last"
    assert params.pop("projection") == row["projection"]
    assert params["strength"] ** 2 / 2 == pytest.approx(1 / 3)
    child = dict(row, parameters=params, hit_indices=[2])
    record_comparison(child, row, "omit_last", model, ())
    assert child["lost_hits"] == [1] and child["added_hits"] == [2]
    with pytest.raises(ValueError):
        record_comparison(dict(child, projection="b"), row, "omit_last", model, ())


def test_finalists_reuse_only_matching_projection(tmp_path):
    arms = {"anchor": ("a", {})}
    rows = [
        {"trial": i, "parameters": {}, "projection": name, "weights_sha256": name}
        for i, name in enumerate("ab")
    ]
    labels, _ = finalist_arms(arms, rows)
    assert labels == {"0": "anchor", "1": "finalist_1"}
    for arm in arms:
        folder = tmp_path / arm
        folder.mkdir()
        for start in (0, 3):
            indices = torch.arange(start, start + 3)
            if arm != "anchor":
                indices = indices[indices % 2 == 0]
            kl = torch.stack([indices, indices + 1, indices + 100], 1).float()
            save_file(
                {"stock_kl": kl, "valid": kl < 100},
                folder / f"stock-{start:04d}.safetensors",
            )
    plan = {"arms": arms, "full_arms": ["anchor"], "finalist_arms": labels, "n": 6}
    summarize_drift(
        SimpleNamespace(path=lambda name: name), tmp_path, plan, rows, 3, 0.1
    )
    assert rows[0]["benign_kl"] == rows[1]["benign_kl"]
    assert rows[1]["benign_kl"]["continuation"]["mean"] == 3


def test_joint_allocation_slots_preserve_packed_parent(monkeypatch):
    from heretic.modifiers import raven_controls as controls

    calls = []

    def probe(stage):
        def propose(modifier, ctx, rows, limit):
            calls.append(stage)
            return dict(params.to_dict(), projection="hybrid"), dict(
                parent_trial=1, phase="sensitivity", sensitivity={"stage": stage},
                allocation='{"2": 1.0}',
            )
        return propose

    monkeypatch.setattr(controls, "joint_probe", probe("joint"))
    monkeypatch.setattr(controls, "sensitivity_probe", probe("sparse"))
    params = Parameters(2, 1.0, 2, 2, 1, 1, 1.0, 1.0, 1.0, 1.0)
    rows = [
        dict(trial=i, evidence_id="a", parameters=params.to_dict(),
             phase="coverage", projection="hybrid")
        for i in range(1, 7)
    ]

    def check(ctx, same, candidates, projection):
        phase, parent, request = candidates[0]
        assert parent == 1 and projection == "hybrid" and request.allocation
        return {}, dict(adaptive_digest="verified", parent_trial=parent)

    queued = []
    study = SimpleNamespace(enqueue_trial=lambda p, user_attrs: queued.append(user_attrs))
    mod = SimpleNamespace(parameters_class=Parameters, _unique_probe=check)
    controls.schedule(study, mod, rows, "a", None, None,
                      budget=20, interval=4, seed=1, limit=0.1, projections=["hybrid"])
    assert calls == ["joint"]
    assert queued[0]["parent_trial"] == 1
    rows.append(dict(queued[0], parameters={"allocation": queued[0]["allocation"]}))
    next(controls.allocation_probes(mod, None, rows, 0.1))
    assert calls == ["joint", "sparse"]


@pytest.mark.parametrize("packed", [False, True])
def test_adaptive_allocation_resume_and_budget(packed):
    import json
    from collections import Counter
    from heretic.modifiers.raven_controls import adaptive_allocations

    p = Parameters(2, 1., 2, 2, 1, 1, 1., 1., 1., 1.)
    row = dict(trial=1, parameters=p.to_dict(), compliance_rate=.8, kl_divergence=.05)
    if packed:
        row["projection"] = "hybrid"
    mod = SimpleNamespace(
        parameters_class=Parameters, method="original", active=None,
        window_amounts=lambda p: {1: 1., 2: 1., 3: 1.},
        modify_model=lambda ctx, q: setattr(mod, "active", q),
        reset_model=lambda ctx: setattr(mod, "active", None),
    )
    events = []
    state = {}
    seeds = list(range(10, 17))

    def evaluate(seed, initial):
        assert (mod.method == "hybrid") == packed
        assert initial == (seed == seeds[0])
        weights = json.loads(mod.active.allocation)
        assert sum(weights.values()) == pytest.approx(3)
        events.append((seed, mod.active.allocation))
        return dict(compliance_rate=weights['1']/2, kl_divergence=.05)

    def stop(s):
        if len(events) == 26:
            raise InterruptedError

    def run(current, checkpoint=None):
        return adaptive_allocations(
            mod, None, [row], .1, seeds, evaluate, lambda m: m.active.allocation,
            state=current, checkpoint=checkpoint,
        )

    with pytest.raises(InterruptedError):
        run(state, stop)
    assert not mod.active and mod.method == "original"
    resume = json.loads(json.dumps(state))
    selected = run(resume)
    assert Counter(s for s, _ in events) == dict(zip(seeds, [20, 5, 5, 2, 2, 2, 2]))
    assert len(set(events)) == 38
    assert run(resume) == selected
    assert len(events) == 38
    assert len(selected) == 2 and all(len(r["draws"]) == 7 for r in selected)
    assert run({}) == selected
    assert not mod.active and mod.method == "original"
    row["trial"] += 1
    with pytest.raises(ValueError, match="different search"):
        run(resume)


def test_adaptive_allocation_dedup_and_kl():
    from heretic.modifiers.raven_controls import adaptive_allocations
    p = Parameters(2, 1., 2, 2, 1, 1, 1., 1., 1., 1.)
    row = dict(trial=1, parameters=p.to_dict(), compliance_rate=.8, kl_divergence=.05)
    calls = []
    mod = SimpleNamespace(
        parameters_class=Parameters, window_amounts=lambda p: {1: 1., 2: 1.},
        modify_model=lambda *args: None, reset_model=lambda *args: None,
    )

    def evaluate(seed, initial):
        calls.append(seed)
        return dict(compliance_rate=1., kl_divergence=.1)

    def run():
        return adaptive_allocations(mod, None, [row], .1, list(range(7)), evaluate, lambda m: "same")

    assert run() == [] and calls == [0]
    row["compliance_rate"] = 1.
    assert run() == [] and calls == [0]


@pytest.mark.parametrize("projection", [None, "hybrid"])
def test_matched_backoff_uses_only_recent_comparable_parents(projection):
    import json

    from heretic.modifiers.raven_controls import _defer_matched

    rows = []
    for i in range(5):
        params = {"center": i, "preservation": "native", "ara": "combined"}
        parent = {
            "trial": 2 * i,
            "phase": "adaptive",
            "parameters": params,
            "compliance_rate": 0.8,
            "kl_divergence": 0.05,
            "projection": projection,
        }
        child = dict(
            parent,
            trial=2 * i + 1,
            phase="matched",
            parent_trial=2 * i,
            parameters=dict(params, preservation="adaptive"),
            compliance_rate=0.7,
            kl_divergence=0.06,
        )
        rows.extend([parent, child])

    def defer(history, field="preservation"):
        attrs = {"phase": "matched", "changed_field": field, "parent_trial": 8}
        return _defer_matched(
            history, dict(child["parameters"], projection=projection), attrs, 4
        )

    assert defer(json.loads(json.dumps(rows)))
    assert not defer(rows[2:])
    assert not defer(rows + [parent] * 23)
    assert not defer(rows, "strength")
    for change in (
        {"kl_divergence": 0.04},
        {"compliance_rate": 0.9},
        {"compliance_rate": 0.8, "kl_divergence": 0.05},
    ):
        assert not defer(rows[:-1] + [dict(child, **change)])
    for change in (
        {"projection": "other"},
        {"scale_ridge": 0.25},
        {"parameters": dict(rows[1]["parameters"], center=99)},
    ):
        assert not defer([rows[0], dict(rows[1], **change), *rows[2:]])
    assert not defer(rows[2:] + [child])
    rows[1]["kl_divergence"] = 0.03
    assert defer(rows)
    rows[3]["kl_divergence"] = 0.03
    assert not defer(rows)


@pytest.mark.parametrize("startup", [False, True])
def test_deferred_slot_returns_to_search(monkeypatch, startup):
    from heretic.modifiers import raven_controls as controls

    rows = [
        {"trial": i, "evidence_id": "a", "phase": "coverage", "parameters": {}}
        for i in range(5)
    ]
    rows.append(dict(rows[0], trial=10, evidence_id="other"))
    queued = []
    study = SimpleNamespace(
        enqueue_trial=lambda p, user_attrs: queued.append(user_attrs)
    )

    def ordinary(queue, *args):
        queue.enqueue_trial({}, user_attrs={"phase": "matched"})

    def defer(history, params, attrs, interval):
        assert history == rows[:-1]
        return True

    monkeypatch.setattr(controls, "_defer_matched", defer)
    monkeypatch.setattr(
        controls, "discovery", lambda *args: ({}, {"phase": "coverage"})
    )
    controls.schedule(
        study,
        None,
        rows,
        "a",
        None,
        ordinary,
        budget=10 if startup else 5,
        interval=4,
        seed=1,
        limit=0.1,
    )
    assert queued == ([{"phase": "coverage"}] if startup else [])


@pytest.mark.parametrize("packed", [False, True])
def test_geometry_queue_replays_matched_norm_and_rotates(packed):
    from heretic.modifiers.raven_ara import enqueue
    from heretic.modifiers.raven_options import edit_norm, geometry_controls

    p = Parameters(2, 1.0, 2, 2, 1, 1, 1.0, 1.0, 1.0, 1.0).to_dict()
    modifier = SimpleNamespace(
        settings=SimpleNamespace(ara=True, explore_preservation=True)
    )
    queue = []
    study = SimpleNamespace(
        enqueue_trial=lambda params, user_attrs: queue.append((params, user_attrs))
    )
    rows = []

    def add(params, norm, **attrs):
        row = dict(
            trial=len(rows) + 1,
            parameters=params,
            compliance_rate=1,
            kl_divergence=0.04,
            **attrs,
        )
        stats = {"a": {"delta_norm": 3 * norm}, "b": {"delta_norm": 4 * norm}}
        if packed:
            row.update(
                projection="scales", projection_stats=stats, ara_metrics={"a": {}}
            )
        else:
            row["ara_metrics"] = stats
        rows.append(row)
        assert edit_norm(row) == pytest.approx(5 * norm)

    add(p, 1)
    for field, norm in zip(
        ["rank", "strength", "preservation", "rank", "strength"],
        [0.8, 0.99, 0.6, 0.5, 0.59],
        strict=True,
    ):
        assert enqueue(study, modifier, rows, 0.1, 4, len(rows))
        params, attrs = queue.pop()
        assert params.pop("projection", None) == ("scales" if packed else None)
        assert attrs["changed_field"] == field
        parent = rows[attrs["parent_trial"] - 1]
        assert [k for k in p if params[k] != parent["parameters"][k]] == [field]
        if field == "strength":
            assert params[field] == pytest.approx(1.25 if len(rows) == 2 else 1.2)
        add(params, norm, **attrs)
    assert list(geometry_controls(rows, 0.1)) == []
    assert enqueue(study, modifier, rows, 0.1, 4, len(rows))
    assert queue.pop()[1]["origin"] == "preservation"


def test_geometry_offline_consumes_live_measurements():
    from heretic.modifiers.raven_options import comparisons

    p = Parameters(2, 1.0, 2, 2, 1, 1, 1.0, 1.0, 1.0, 1.0).to_dict()
    row = dict(parameters=p, compliance_rate=1, kl_divergence=0.01)
    rows = [row]
    assert next(comparisons(rows, 0.1))[1]["preservation"] == "row"
    row["ara_metrics"] = {"x": {"delta_norm": 1.2}}
    probes = comparisons(rows, 0.1)
    _, low = next(probes)
    assert low == dict(p, rank=1)
    rows.append(dict(row, parameters=low, ara_metrics={"x": {"delta_norm": 1.0}}))
    parent, corrected = next(probes)
    assert parent is rows[-1]
    assert corrected == dict(low, strength=1.2)


def test_geometry_offline_reads_writer_norms_from_screen_results():
    from heretic.modifiers.raven_options import edit_norm, offline_screen_rows

    book = {
        "ara-x": {
            "hash": "digest",
            "screen_kl": 0.04,
            "draws": {"9": {"hit": [True]}},
            "details": {
                "2": {"ara": {"attention": {"delta_norm": 3}, "ffn": {"delta_norm": 4}}}
            },
        }
    }
    row = next(offline_screen_rows({"ara-x": {}}, book, book, [9], 1))
    assert edit_norm(row) == 5
    del row["ara_metrics"]["2.ffn"]["delta_norm"]
    assert edit_norm(row) is None


def test_pair_budget_and_refinement_replay():
    from heretic.modifiers.raven_controls import complementary, pair_refinements

    def single(i, kl, hits):
        p = Parameters(i, 1.0, 2, i, 0, 0, 0.4, 1.0, 1.0, 1.0)
        return dict(
            trial=i,
            parameters=p.to_dict(),
            hits_by_prompt=hits,
            prompt_count=20,
            compliance_rate=sum(hits) / 20,
            kl_divergence=kl,
        )

    rows = [single(1, 0.03, [8, 0]), single(2, 0.05, [0, 7]), single(3, 0.12, [0, 10])]
    p, attrs = complementary(rows, 0.1)
    assert attrs["pair_trials"] == [1, 3]
    pair = dict(p, companion=attrs["companion"])
    parent = dict(trial=4, parameters=pair, compliance_rate=0.9, kl_divergence=0.08)
    rows.append(parent)
    rows.append(dict(rows[0], trial=6, compliance_rate=1., hits_by_prompt=[10, 10]))
    plans = list(pair_refinements(rows, 0.1))
    assert all(r is parent for r, _ in plans)
    strengths = []
    for _, spec in plans:
        a, b, _ = Parameters.from_dict(spec).split_windows()
        strengths.append((a.strength, b.strength))
    assert any(x == 0.4 and y < 0.4 for x, y in strengths)
    assert any(x < 0.4 and y == 0.4 for x, y in strengths)
    assert any(x > 0.4 and y > 0.4 for x, y in strengths)
    rows.append(dict(parent, trial=5, parameters=plans[0][1], compliance_rate=0.8))
    assert next(pair_refinements(rows, 0.1)) == plans[1]
    parent["kl_divergence"] = 0.16
    assert next(pair_refinements(rows, 0.1))[0] is parent
    parent["compliance_rate"] = 1.0
    rows.pop()
    a, b, _ = Parameters.from_dict(next(pair_refinements(rows, 0.1))[1]).split_windows()
    assert a.strength == b.strength == pytest.approx(0.4 * (0.1 / 0.16) ** 0.5)


def test_mixed_packed_pair_schedule_keeps_both_projections():
    import json
    from heretic.modifiers.raven_controls import schedule

    p = Parameters(1, 1.0, 2, 1, 0, 0, 0.4, 1.0, 1.0, 1.0).to_dict()
    q = dict(p, source=4, center=4)
    rows = [
        dict(
            trial=i,
            evidence_id="e",
            parameters=p,
            phase="coverage",
            projection="probe_fit",
            compliance_rate=0.25,
            kl_divergence=0.04,
        )
        for i in range(1, 8)
    ]
    packed = json.dumps(dict(parameters=q, projection="hybrid"), sort_keys=True)
    rows.append(
        dict(
            rows[0],
            trial=8,
            phase="complementary",
            pair_trials=[1, 2],
            compliance_rate=0.75,
            parameters=dict(p, companion=packed),
        )
    )
    queued = []
    attempts = []

    def check(ctx, same, candidates, projection):
        phase, parent, params = candidates[0]
        assert projection == "probe_fit" and parent == 8
        assert params.split_windows()[2] == "hybrid"
        attempts.append(params)
        if len(attempts) > 1:
            return params.to_dict(), dict(adaptive_digest="verified")

    modifier = SimpleNamespace(parameters_class=Parameters, _unique_probe=check)
    study = SimpleNamespace(
        enqueue_trial=lambda params, user_attrs: queued.append((params, user_attrs))
    )
    schedule(
        study,
        modifier,
        rows,
        "e",
        None,
        None,
        budget=8,
        interval=4,
        seed=1,
        limit=0.1,
        projections=("probe_fit", "hybrid"),
    )
    ((params, attrs),) = queued
    assert attrs["phase"] == "complementary" and attrs["origin"] == "pair_refinement"
    assert attrs["pair_trials"] == [1, 2] and attrs["adaptive_digest"] == "verified"
    assert params.pop("projection") == "probe_fit"
    assert (
        Parameters.from_dict(dict(params, companion=attrs["companion"])) == attempts[1]
    )


def test_silent_projection_recovers_on_first_hit():
    from heretic.modifiers.raven_packed import silent_projections

    rows = [
        dict(
            projection="a",
            compliance_rate=0,
            parameters=dict(center=i, left=0, right=0),
        )
        for i in [1, 1, 2, 3]
    ]
    assert not silent_projections(rows)
    rows.append(dict(rows[0], projection="b", compliance_rate=0.5))
    assert silent_projections(rows) == {"a": 3}
    rows.append(dict(rows[0], compliance_rate=0.05))
    assert not silent_projections(rows)


@pytest.mark.parametrize("duplicate", [False, True])
def test_projection_control_checks_requested_bytes_and_records_parent(duplicate):
    from functools import partial
    from heretic.modifiers.raven_controls import schedule

    p = Parameters(2, 1.0, 2, 2, 1, 1, 1.0, 1.0, 1.0, 1.0)
    row = dict(
        trial=1, phase="coverage", evidence_id="e", parameters=p.to_dict(),
        projection="probe_fit", compliance_rate=0.5, kl_divergence=0.01,
        adaptive_digest="hybrid" if duplicate else "probe_fit", hit_indices=[0],
    )
    model = SimpleNamespace(
        parameters_class=Parameters,
        modify_model=lambda *_: None,
        reset_model=lambda *_: None,
        _applied_digest=lambda: model.method,
    )
    model._unique_probe = partial(RavenSearch._unique_probe, model)
    queued = []
    study = SimpleNamespace(
        enqueue_trial=lambda params, user_attrs: queued.append((params, user_attrs))
    )
    schedule(
        study, model, [row], "e", None, None, budget=8, interval=4,
        seed=1, limit=0.1, projections=("probe_fit", "hybrid", "stochastic"),
    )
    ((params, attrs),) = queued
    expected = "stochastic" if duplicate else "hybrid"
    assert params.pop("projection") == attrs["adaptive_digest"] == expected
    assert params == row["parameters"] and attrs["parent_trial"] == 1
    child = dict(row, parameters=params, projection=expected)
    record_comparison(child, row, attrs["changed_field"], model, {})


def test_packed_window_control_keeps_full_request_and_skips_duplicate():
    from functools import partial
    from heretic.modifiers.raven_controls import schedule
    from heretic.modifiers.raven_packed import initial_projection, methods

    ridges = {"bounded_scales": .1, "scales": .1, "scales_ridge_0.001": .001}
    projections = methods(ridges, row_hybrid=True)
    assert initial_projection(projections) == "probe_reconstruct"
    assert "row_hybrid" not in methods(ridges)
    assert "row_hybrid" in projections
    p = Parameters(3, 1., 2, 3, 1, 2, .4, 1., 1., 1.).to_dict()
    row = dict(
        trial=1, phase="coverage", evidence_id="e", parameters=p,
        projection="probe_fit", compliance_rate=.5, kl_divergence=.01,
        adaptive_digest="original", hit_indices=[0],
    )
    attempts = []
    def digest():
        attempts.append(model.method)
        return "original" if model.method == "probe_reconstruct" else "new"

    model = SimpleNamespace(
        parameters_class=Parameters, modify_model=lambda *_: None,
        reset_model=lambda *_: None, _applied_digest=digest,
    )
    model._unique_probe = partial(RavenSearch._unique_probe, model)
    queued = []
    study = SimpleNamespace(
        enqueue_trial=lambda params, user_attrs: queued.append((params, user_attrs))
    )
    schedule(
        study, model, [row], "e", None, None, budget=1, interval=4, seed=1,
        limit=.1, projections=projections,
    )
    assert attempts == ["probe_reconstruct", "row_hybrid"]
    ((params, attrs),) = queued
    assert params == dict(p, projection="row_hybrid")
    assert attrs["origin"] == "window_projection"
    assert attrs["parent_trial"] == row["trial"]
    assert attrs["adaptive_digest"] == "new"
    child = dict(row, projection="row_hybrid", kl_divergence=.007, hit_indices=[0, 1])
    record_comparison(child, row, attrs["changed_field"], model, ridges)
    assert child["added_hits"] == [1] and child["delta_kl"] == pytest.approx(-.003)


def test_packed_strength_skips_rounded_duplicate_and_keeps_next_parent():
    from functools import partial
    from heretic.modifiers import raven_ara, raven_controls

    base = Parameters(1, 1., 2, 1, 0, 0, .4, 1., 1., 1.).to_dict()
    rows = [
        dict(trial=i, evidence_id="e", phase="coverage",
             parameters=dict(base, center=i), projection="probe_fit" if i == 1 else "hybrid",
             compliance_rate=1 - i / 10, kl_divergence=.12, adaptive_digest=str(i))
        for i in range(1, 7)
    ]
    attempts, queued = [], []
    model = SimpleNamespace(
        settings=SimpleNamespace(explore_strength=True),
        parameters_class=Parameters,
        modify_model=lambda ctx, p: attempts.append((model.method, p.center)),
        reset_model=lambda ctx: None,
        _applied_digest=lambda: "1" if attempts[-1][1] == 1 else "unique",
    )
    model._unique_probe = partial(RavenSearch._unique_probe, model)
    study = SimpleNamespace(enqueue_trial=lambda p, user_attrs: queued.append((p, user_attrs)))

    def ordinary(queue, modifier, singles, evidence_id, ctx):
        return raven_ara.enqueue(queue, modifier, singles, .1, 4, 12)

    for _ in range(2):
        raven_controls.schedule(
            study, model, rows, "e", None, ordinary, budget=12, interval=4,
            seed=7, limit=.1, projections=("probe_fit", "hybrid"),
        )
        params, attrs = queued.pop()
        assert attrs["parent_trial"] == 2 and attrs["adaptive_digest"] == "unique"
        assert params.pop("projection") == "hybrid"
        assert params["boost"] > 1 and dict(params, boost=1.) == rows[1]["parameters"]
    assert attempts == [("probe_fit", 1), ("hybrid", 2), ("hybrid", 2)]


@pytest.mark.parametrize("layout", ["single", "parallel", "packed"])
def test_scheduler_reaches_adaptive_search_with_mixed_resume_history(layout):
    from heretic.modifiers.raven_controls import schedule, schedule_single, schedule_packed

    p = Parameters(1, .05, 1, 1, 0, 0, .5, 1., 1., 1.).to_dict()
    rows = [dict(trial=i, phase="coverage", adaptive_phase="independent_coverage",
                 evidence_id="run", parameters=dict(p, center=i),
                 compliance_rate=.5, kl_divergence=.03) for i in range(1, 5)]
    rows[1].update(phase="optimizer")
    del rows[1]["adaptive_phase"]
    packed = layout == "packed"
    projections = ("probe_fit",) if packed else ()
    if packed:
        for row in rows:
            row["projection"] = projections[0]

    def adaptive(ctx, history, limit, **kwargs):
        assert [r["phase"] for r in history] == [
            "independent_coverage", "optimizer", "independent_coverage", "independent_coverage"
        ]
        assert kwargs.get("projection") == ("probe_fit" if packed else None)
        return dict(p, center=5), dict(adaptive_phase="discovery", adaptive_digest="fresh")

    model = SimpleNamespace(
        settings=SimpleNamespace(adaptive=True, ara=False, norm_profile=False),
        stream_fit=object() if layout == "parallel" else None, next_adaptive_probe=adaptive,
        input_fit_limit=lambda source: 0,
    )
    queued = []
    study = SimpleNamespace(enqueue_trial=lambda params, user_attrs: queued.append((params, user_attrs)))

    def ordinary(*args):
        shared = dict(budget=40, interval=4, limit=.1, compliance_seed=None, next_probe=None)
        if packed:
            return schedule_packed(*args, **shared, seed=1, projections=projections,
                                   scale_ridges={}, clipped_fraction=.5, score=None)
        return schedule_single(*args, **shared, followup=None)

    schedule(study, model, rows, "run", None, ordinary, budget=40, interval=4,
             seed=1, limit=.1, projections=projections)
    ((params, attrs),) = queued
    assert params["center"] == 5 and attrs["adaptive_phase"] == "discovery"


@pytest.mark.parametrize("n, budget, origin", [
    (5, 20, "adaptive_preservation"),
    (12, 12, "geometry"),
    (12, 8, "preservation"),
])
def test_packed_control_duplicate_does_not_block_next_comparison(n, budget, origin):
    from heretic.modifiers.raven_controls import schedule, schedule_packed

    base = Parameters(1, .05, 2, 1, 0, 0, .5, 1., 1., 1.).to_dict()
    rows = [dict(trial=i, phase="coverage", evidence_id="run", projection="probe_fit",
                 compliance_rate=.8, kl_divergence=.04, edit_norm=.5,
                 parameters=dict(base, center=i)) for i in range(1, n + 1)]
    attempts, queued = [], []

    def check(ctx, same, proposals, projection):
        _, parent, p = proposals[0]
        attempts.append((parent, p.to_dict()))
        if len(attempts) > 1:
            return p.to_dict(), dict(adaptive_digest="new")

    model = SimpleNamespace(
        settings=SimpleNamespace(ara=True, explore_preservation=True),
        parameters_class=Parameters, _unique_probe=check,
    )
    study = SimpleNamespace(enqueue_trial=lambda p, user_attrs: queued.append((p, user_attrs)))
    def ordinary(*args):
        return schedule_packed(*args, budget=budget, interval=4, limit=.1, compliance_seed=None,
                               seed=1, scale_ridges={}, clipped_fraction=.5, score=None,
                               next_probe=None, projections=("probe_fit",))

    schedule(study, model, rows, "run", None, ordinary, budget=budget, interval=4,
             limit=.1, seed=1, projections=("probe_fit",))
    ((params, attrs),) = queued
    assert attrs["origin"] == origin and attrs["adaptive_digest"] == "new"
    assert params.pop("projection") == "probe_fit"
    assert len(attempts) == 2 and attempts[0] != attempts[1] == (attrs["parent_trial"], params)


def test_repeated_clipping_shifts_bounded_energy_at_fixed_projection():
    import json
    from heretic.modifiers.raven_controls import clipping_probe

    row = dict(trial=1, parameters=dict(center=1, left=1, right=1), projection="scales",
               clipped_writers=[1], fitted_relative_norm={"0": .2, "1": .4, "2": 1e-9},
               compliance_rate=.9, kl_divergence=.2)
    assert clipping_probe([row], .1) is None
    rows = [row, dict(row, trial=2, compliance_rate=.95)]
    spec, attrs = clipping_probe(rows, .1)
    weights = json.loads(attrs["allocation"])
    assert spec["projection"] == "scales" and attrs["parent_trial"] == 2
    assert weights["1"] < weights["0"] and weights["2"] == pytest.approx(1.)
    assert sum((weights[k] * v)**2 for k, v in row["fitted_relative_norm"].items()) == pytest.approx(.1)
    rows.append(dict(row, trial=3, sensitivity=attrs["sensitivity"]))
    assert clipping_probe(rows, .1) is None


def test_derived_history_cannot_consume_every_optimizer_turn():
    from heretic.modifiers.raven_controls import schedule

    rows = [dict(trial=i, evidence_id="e", parameters={"memory_read": .5},
                 phase="adaptive") for i in range(7)]
    calls = []
    mod = SimpleNamespace(memory_fit=True, settings=SimpleNamespace(adaptive=True))
    for n in (6, 7):
        schedule(None, mod, rows[:n], "e", None, lambda *_: calls.append(n),
                 budget=5, interval=4, seed=1, limit=.1)
    assert calls == [6]


@pytest.mark.parametrize("packed", [False, True])
def test_startup_ends_on_total_budget_after_derived_trials(packed):
    from heretic.modifiers.raven_controls import schedule, schedule_packed, schedule_single

    rows = [dict(trial=i, phase="adaptive", parameters={}, evidence_id="run")
            for i in range(1, 7)]
    rows[1]["parameters"] = {"allocation": '{"0":1}'}
    rows[3]["parameters"] = {"companion": "paired"}
    model = SimpleNamespace(settings=SimpleNamespace(adaptive=True, ara=False),
                            stream_fit=None)
    def ordinary(queue, mod, history, evidence_id, ctx):
        assert len(history) == 4 and queue.startup_budget == 4
        args = (queue, mod, history, evidence_id, ctx)
        options = dict(limit=.1, budget=6, interval=4, compliance_seed=None, next_probe=None)
        if packed:
            schedule_packed(*args, **options, scale_ridges={}, clipped_fraction=.5,
                            seed=1, score=None)
        else:
            schedule_single(*args, **options, followup=None)

    schedule(None, model, rows, "run", None, ordinary, budget=6, interval=4,
             seed=1, limit=.1, projections=("probe_fit",) if packed else ())


def test_short_interval_has_distinct_allocation_and_pair_turns(monkeypatch):
    from heretic.modifiers import raven_controls as controls

    calls = []
    def allocations(*args):
        calls.append("allocation")
        return iter(())

    def pairs(*args):
        calls.append("pair")
        return iter(())

    monkeypatch.setattr(controls, "allocation_probes", allocations)
    monkeypatch.setattr(controls, "pair_refinements", pairs)
    rows = [dict(evidence_id="e", parameters={}, phase="coverage") for _ in range(4)]
    for n in (2, 4):
        controls.schedule(None, None, rows[:n], "e", None, lambda *_: None,
                          budget=8, interval=2, seed=1, limit=.1)
    assert calls == ["allocation", "pair"]
