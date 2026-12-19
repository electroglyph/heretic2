# SPDX-License-Identifier: AGPL-3.0-or-later
from dataclasses import replace
from types import SimpleNamespace as NS

import pytest
import torch
from torch import nn

from heretic.modifiers.raven_memory import MemoryFit, _solve, probes, transport
from heretic.modifiers.raven_search import Parameters, RavenSearch
from heretic.raven_architectures.properties import delta_writers


def layer():
    return NS(
        _core=lambda: None,
        v_proj=nn.Linear(6, 4),
        o_proj=nn.Linear(4, 6),
        v_conv1d=NS(weight=nn.Parameter(torch.ones(4, 3))),
        b_proj=nn.Linear(6, 2),
        rda_w_proj=nn.Linear(6, 2),
    )


def test_delta_layout():
    a = layer()
    b = layer()
    del b.rda_w_proj
    m = NS(
        batch=lambda: None,
        get_layers=lambda: [NS(self_attn=b), NS(), NS(linear_attn=a)],
    )
    assert delta_writers(m) == {2: a}
    a.v_conv1d.weight = nn.Parameter(torch.ones(4, 1, 3))
    assert not delta_writers(m)


def test_transport_matches_serial_recurrence():
    torch.manual_seed(2)
    k = torch.nn.functional.normalize(torch.randn(4, 2, 5, 2), dim=-1)
    v = torch.randn_like(k)
    decay = torch.rand_like(k)
    erase, write = torch.rand(2, 4, 2, 5, 1)
    state = torch.zeros(4, 2, 2, 2)
    for i in range(5):
        key = k[:, :, i, :, None]
        state = state * decay[:, :, i, None, :]
        state = (
            state
            + (
                write[:, :, i, :, None] * v[:, :, i, :, None]
                - erase[:, :, i, :, None] * (state @ key)
            )
            @ key.mT
        )
    keys = transport(k, decay, erase, write)
    torch.testing.assert_close(v.mT @ keys, state)
    with torch.inference_mode():
        w = _solve(
            keys,
            torch.randn(4, 5, 6),
            torch.randn(4, 3),
            torch.randn(4, 5, 4),
            state.mean(0),
        )
        assert w.shape == (4, 6) and w.isfinite().all() and w.norm() > 0


def test_memory_parameters_search_reset_and_replay(monkeypatch):
    p = Parameters(1, 1.0, 1, 1, 0, 0, 1.0, 1.0, 1.0, 1.0)
    assert "memory_read" not in p.to_dict()
    rows = [
        {
            "trial": 1,
            "parameters": p.to_dict(),
            "compliance_rate": 0.5,
            "kl_divergence": 0.04,
        }
    ]
    m = object.__new__(RavenSearch)
    m.snapshots = {}
    m.factors = {}
    a = layer()
    m.memory_fit = MemoryFit({3: a})
    weights = [a.o_proj.weight, a.v_proj.weight]
    originals = [v.clone() for v in weights]

    def anchor(ctx, p):
        m.snapshots[weights[0]] = weights[0].clone()
        weights[0].add_(1)

    monkeypatch.setattr(m, "_write_window", anchor)
    calls = []

    def fit(*args):
        calls.append(1)
        return {
            (3, "o_proj"): torch.ones_like(weights[0]),
            (3, "v_proj"): torch.ones_like(weights[1]),
        }

    monkeypatch.setattr(m.memory_fit, "fit", fit)
    seen = set()
    for trial in range(2, 10):
        # On one layer every redistribution is a duplicate. Check the
        # production filter advances to a genuinely different gain.
        spec, attrs = m._unique_probe(None, rows, probes(rows, 0.1))
        assert attrs["adaptive_phase"] == "memory" and attrs["parent_trial"] == 1
        candidate = Parameters.from_dict(spec)
        restored = Parameters.from_dict(candidate.to_dict())
        assert restored == candidate
        m.modify_model(None, restored)
        digest = m._applied_digest()
        assert digest not in seen
        seen.add(digest)
        m.reset_model(None)
        for t, u in zip(weights, originals):
            assert torch.equal(t, u)
        rows.append(
            {
                "trial": trial,
                "parameters": candidate.to_dict(),
                "adaptive_digest": digest,
                "compliance_rate": 0.95,
                "kl_divergence": 0.15,
            }
        )
    assert len(calls) == 1
    # Returning from a second parent must reuse the correct fit.
    for center in (2, 1):
        m.modify_model(None, replace(p, center=center, memory_read=0.5))
        m.reset_model(None)
    assert len(calls) == 2
    with pytest.raises(ValueError, match="Nonfinite"):
        m.modify_model(None, replace(p, memory_read=1, memory_write=float("nan")))
    assert not m.snapshots
    for t, u in zip(weights, originals):
        assert torch.equal(t, u)


def test_dense_recurrent_export(tmp_path):
    from peft import PeftModel

    from heretic.modifiers.raven_artifacts import (
        edit_measurements,
        save_adapter,
        weight_digest,
    )

    model = nn.Sequential(nn.Linear(6, 4))
    w = model[0].weight
    mod = NS(
        edits={}, snapshots={w: w.detach().clone()}, memory_weights={(0, "v_proj"): w}
    )
    before = weight_digest(mod)
    w.data.add_(1)
    assert before != weight_digest(mod)
    assert edit_measurements(mod, {})[0]["changed"] == 24
    save_adapter(model, mod, tmp_path, "toy", None)
    loaded = PeftModel.from_pretrained(nn.Sequential(nn.Linear(6, 4)), tmp_path)
    x = torch.randn(2, 6)
    torch.testing.assert_close(loaded(x), model(x))


def test_memory_scheduler_keeps_gains_out_of_optuna_space():
    p = Parameters(1, 1.0, 1, 1, 0, 0, 1.0, 1.0, 1.0, 1.0)
    rows = [
        {
            "trial": i,
            "parameters": p.to_dict(),
            "compliance_rate": 0.5,
            "kl_divergence": 0.04,
        }
        for i in range(1, 5)
    ]
    m = object.__new__(RavenSearch)
    m.memory_fit = MemoryFit({})

    def propose(ctx, history, candidates):
        phase, parent, proposal = next(candidates)
        return proposal.to_dict(), {"adaptive_phase": phase, "parent_trial": parent}

    m._unique_probe = propose
    queued = []
    study = NS(enqueue_trial=lambda spec, user_attrs: queued.append((spec, user_attrs)))
    from heretic.modifiers.raven_controls import schedule

    m.settings = NS(adaptive=True)
    schedule(
        study,
        m,
        [dict(r, evidence_id="run") for r in rows],
        "run",
        None,
        None,
        budget=8,
        interval=4,
        seed=0,
        limit=0.1,
    )
    spec, attrs = queued.pop()
    assert spec == p.to_dict()
    assert attrs["memory_read"] == attrs["memory_write"] == 0.5
    assert attrs["phase"] == "adaptive"
    assert not m.enqueue_memory(study, None, rows[:-1], 0.1)


def test_mixed_adapter_round_trip(tmp_path):
    from copy import deepcopy

    from peft import PeftModel

    from heretic.modifiers.raven_artifacts import save_adapter

    model = nn.Sequential(nn.Linear(6, 4), nn.Linear(4, 3))
    base = deepcopy(model)
    w, v = model[0].weight, model[1].weight
    edit = NS(
        module=model[1], layer=1, coeff=torch.randn(1, 4), basis=torch.randn(3, 1)
    )
    mod = NS(
        edits={1: edit},
        snapshots={w: w.detach().clone(), v: v.detach().clone()},
        amounts={1: 0.5},
        memory_weights={(0, "v_proj"): w},
    )
    with torch.no_grad():
        w.add_(1)
        v.addmm_(edit.basis, edit.coeff, alpha=0.5)
    save_adapter(model, mod, tmp_path, "toy", None)
    loaded = PeftModel.from_pretrained(base, tmp_path)
    x = torch.randn(2, 6)
    torch.testing.assert_close(loaded(x), model(x))


def test_cost_allocation_conserves_each_projection_budget():
    from heretic.modifiers.raven_memory import allocation

    costs = {
        (i, name): cost
        for name in ("o_proj", "v_proj")
        for i, cost in enumerate((0.01, 0.1, 1.0))
    }
    assert not allocation(costs, 0)
    factors = allocation(costs, 1)
    for name in ("o_proj", "v_proj"):
        assert factors[0, name] > factors[1, name] > factors[2, name]
        assert sum(factors[i, name] ** 2 for i in range(3)) == pytest.approx(3)


def test_recurrent_search_continues_and_reconstructs_parent_state():
    from heretic.modifiers.raven_memory import parent_spec

    base = Parameters(1, 1.0, 1, 1, 0, 0, 1.0, 1.0, 1.0, 1.0)
    rows = [
        {
            "trial": i,
            "parameters": replace(base, center=i).to_dict(),
            "compliance_rate": 0.9 / i,
            "kl_divergence": 0.04,
        }
        for i in (1, 2)
    ]
    seen = set()
    parents = []
    for i in range(40):
        phase, parent, p = next(probes(rows, 0.1))
        assert phase == "memory"
        assert parent_spec(p).center == parent
        assert tuple(p.to_dict().items()) not in seen
        seen.add(tuple(p.to_dict().items()))
        parents.append(parent)
        if i == 20:
            assert next(probes(rows.copy(), 0.1))[2] == p
            assert 0 < p.memory_balance < 1
        rows.append(
            {
                "trial": len(rows) + 1,
                "parameters": p.to_dict(),
                "compliance_rate": 1.0 if parent == 1 else 0.8,
                "kl_divergence": 0.15 if i else 0.12,
            }
        )
    assert parents[:8] == [1] * 8 and parents[8:16] == [2] * 8
    assert parents[16:] == [1] * 24
    assert any(
        r["parameters"].get("memory_write") == 0.5
        and 0 < r["parameters"].get("memory_read", 0) < 0.5
        for r in rows
    )


def test_recurrent_callback_after_startup_and_resume():
    import optuna

    from heretic.modifiers.raven_sampler import _derived

    m = object.__new__(RavenSearch)
    m.settings = NS(adaptive=True, screen_windows=True, adaptive_max_kld=0.1)
    m.heretic_settings = NS(n_trials=9)
    m.memory_fit = MemoryFit({})
    names = ["Compliance phrase matches", "KL divergence"]
    p = Parameters(1, 1.0, 1, 1, 0, 0, 1.0, 1.0, 1.0, 1.0)
    study = optuna.create_study()
    study.set_user_attr("raven_adaptive_startup", {"budget": 4, "max_kld": 0.1})
    for _ in range(8):
        study.add_trial(
            optuna.trial.create_trial(
                value=0.5,
                user_attrs={
                    "parameters": p.to_dict(),
                    "scores": [
                        {"name": name, "score": {"value": 0.5}} for name in names
                    ],
                },
            )
        )

    def propose(ctx, rows, candidates):
        phase, parent, choice = next(candidates)
        return choice.to_dict(), {"adaptive_phase": phase, "parent_trial": parent}

    m._unique_probe = propose
    for _ in range(2):
        m.adaptive_startup(study, 4, None, names)
    assert len(study.trials) == 9
    assert _derived(study.trials[-1])
    assert study.trials[-1].user_attrs["memory_write"] == 0.5


def test_refinement_moves_toward_lower_drift_without_reusing_a_trial():
    p = Parameters(1, 1.0, 1, 1, 0, 0, 1.0, 1.0, 1.0, 1.0)
    rows = [
        {
            "trial": 1,
            "parameters": p.to_dict(),
            "compliance_rate": 0.5,
            "kl_divergence": 0.01,
        }
    ]
    for _ in range(13):
        _, _, candidate = next(probes(rows, 0.1))
        rows.append(
            {
                "trial": len(rows) + 1,
                "parameters": candidate.to_dict(),
                "compliance_rate": 1.0 if len(rows) == 1 else 0.9,
                "kl_divergence": 0.12,
            }
        )
    rows[-1].update(compliance_rate=0.975, kl_divergence=0.04)
    _, _, mid = next(probes(rows, 0.1))
    for field in ("memory_read", "memory_write", "memory_balance"):
        assert getattr(mid, field) == pytest.approx(
            (rows[1]["parameters"].get(field, 0) + rows[-1]["parameters"].get(field, 0))
            / 2
        )
