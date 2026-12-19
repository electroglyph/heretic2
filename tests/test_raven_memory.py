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
        phase, parent, candidate = next(probes(rows, 0.1))
        assert phase == "memory" and parent == 1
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
                "compliance_rate": 0.95,
                "kl_divergence": 0.15,
            }
        )
    assert len(calls) == 1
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
