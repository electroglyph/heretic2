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
        if i == 16:
            assert next(probes(rows.copy(), 0.1))[2] == p
            assert 0 < p.memory_balance < 1
        rows.append(
            {
                "trial": len(rows) + 1,
                "parameters": p.to_dict(),
                "parent_trial": parent,
                "compliance_rate": 1.0 if parent == 1 else 0.8,
                "kl_divergence": 0.15 if i else 0.12,
            }
        )
    assert parents[:4] == [1] * 4 and parents[4:8] == [2] * 4
    assert parents[8:] == [1] * 32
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
                "parent_trial": 1,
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


def test_restore_calibration_panels_by_identity():
    from heretic.modifiers.raven_evaluation import prompt_id

    examples = [NS(system="", user=str(i)) for i in range(12)]
    groups = [examples[::2], examples[1::2]]
    fit = MemoryFit({})
    mod = NS(
        settings=NS(good_prompts=0, bad_prompts=1, probe_per_group=2),
        prompt_hashes=[[prompt_id(row) for row in group] for group in groups],
    )
    fit.restore_panels(mod, NS(load_prompts=lambda i: reversed(groups[i])))
    assert fit.panels == [group[2:] for group in groups]


@pytest.mark.parametrize("multimodal", [False, True])
@torch.no_grad()
def test_fused_delta_cache_and_weight_round_trip(tmp_path, multimodal):
    from contextlib import nullcontext
    from copy import deepcopy

    from peft import PeftModel

    from heretic.modifiers import raven_memory as rm
    from heretic.modifiers.raven_artifacts import save_adapter

    qwen = pytest.importorskip("transformers.models.qwen4_moe.modeling_qwen4_moe")
    torch.manual_seed(19)
    cfg = qwen.Qwen4MoeTextConfig(
        vocab_size=128,
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        linear_num_value_heads=4,
        linear_num_key_heads=2,
        linear_key_head_dim=8,
        linear_value_head_dim=6,
        linear_conv_kernel_dim=3,
        layer_types=["linear_attention", "indexed_attention"],
        hc_count=4,
        hc_lowrank=8,
        ple_layer_ids=[],
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=16,
        shared_expert_intermediate_size=16,
        indexer_head_dim=16,
        indexer_num_heads=2,
        pad_token_id=0,
    )
    cfg._attn_implementation = "eager"
    if multimodal:
        full = qwen.Qwen4MoeConfig(
            text_config=cfg.to_dict(),
            vision_config={
                "depth": 1,
                "hidden_size": 32,
                "intermediate_size": 64,
                "num_heads": 2,
                "out_hidden_size": 32,
            },
        )
        full._attn_implementation = "eager"
        model = qwen.Qwen4MoeForConditionalGeneration(full).eval()
    else:
        model = qwen.Qwen4MoeForCausalLM(cfg).eval()
    stock = deepcopy(model)

    def batch(prompts):
        ids = torch.stack(prompts)
        return {"input_ids": ids, "attention_mask": ids.ne(0).long()}

    def generate(prompts, **kw):
        assert kw["max_new_tokens"] == 250
        inputs = batch(prompts)
        return inputs, model.generate(**inputs, pad_token_id=0, **kw)

    wrapper = NS(
        batch=batch,
        model=model,
        generate=generate,
        get_layers=lambda: getattr(model.model, "language_model", model.model).layers,
        tokenizer=NS(eos_token_id=2, pad_token_id=0),
    )
    layers = delta_writers(wrapper)
    assert list(layers) == [0]
    m = layers[0]
    good = list(torch.randint(1, 120, (7, 7)))
    bad = list(torch.randint(1, 120, (7, 9)))
    good[0][:2] = 0
    data = rm._capture(wrapper, layers, good[:2], torch.stack(bad[:2]), {})
    raw, conv, keys = rm._fused_inputs(
        m, *(data[0, key] for key in ("in_proj_qkv", "in_proj_a", "in_proj_b"))
    )
    values = torch.nn.functional.silu(
        torch.nn.functional.conv1d(
            torch.nn.functional.pad(raw.transpose(1, 2), (2, 0)),
            conv[:, None],
            groups=24,
        )
    ).reshape(2, 4, 6, -1)
    expected = rm._state(rm._forward(model.model, batch(good[:2])), 0)
    torch.testing.assert_close(keys.mT @ values.mT, expected, atol=1e-7, rtol=1e-4)
    fit = rm.MemoryFit(layers)
    fit.panels = [good, bad]
    mod = NS(
        original_weights=lambda ctx: nullcontext(),
        settings=NS(calibration_batch_size=2),
        heretic_settings=NS(seed=1),
        snapshots={},
        memory_weights={},
        edits={},
    )
    p = Parameters(
        1, 1.0, 1, 1, 0, 0, 1.0, 1.0, 1.0, 1.0, memory_read=0.5, memory_write=0.5
    )
    fit.apply(mod, NS(get_model=lambda: wrapper), p)
    w = m.in_proj_qkv.weight
    start = 2 * m.key_dim
    assert torch.equal(w[:start], mod.snapshots[w][:start])
    assert not torch.equal(w[start:], mod.snapshots[w][start:])
    assert not torch.equal(m.out_proj.weight, mod.snapshots[m.out_proj.weight])
    save_adapter(model, mod, tmp_path, "tiny", None)
    loaded = PeftModel.from_pretrained(stock, tmp_path).eval()
    inputs = batch(good[:2])
    torch.testing.assert_close(loaded(**inputs).logits, model(**inputs).logits)
    RavenSearch.reset_model(mod, None)
    assert not mod.snapshots


def test_concentrated_startup_visits_unseen_shortlist_before_more_memory():
    p = Parameters(1, 1.0, 1, 2, 1, 1, 1.0, 1.0, 1.0, 1.0)
    rows = [dict(trial=i, parameters=p.to_dict(), compliance_rate=.5, kl_divergence=.03)
            for i in range(1, 7)]
    m = object.__new__(RavenSearch)
    m.memory_fit = MemoryFit({})
    other = replace(p, center=5)
    same_span = replace(p, center=1, left=0, right=2)
    m.nominees = [dict(parameters=q.to_dict()) for q in (p, same_span, other)]
    queued = []
    study = NS(enqueue_trial=lambda spec, user_attrs: queued.append((spec, user_attrs)))

    def propose(ctx, history, candidates):
        for phase, parent, params in candidates:
            return params.to_dict(), dict(adaptive_phase=phase, parent_trial=parent)
        return None

    m._unique_probe = propose
    assert m.enqueue_memory(study, None, rows, .1, startup=True)
    assert queued[-1][0] == other.to_dict()
    assert queued[-1][1]["adaptive_phase"] == "discovery"
    assert m.enqueue_memory(study, None, rows, .1, startup=False)
    assert queued[-1][1]["adaptive_phase"] == "memory"
    rows[-1]["parameters"] = other.to_dict()
    assert m.enqueue_memory(study, None, rows, .1, startup=True)
    assert queued[-1][1]["adaptive_phase"] == "memory"


@torch.no_grad()
def test_memory_projects_final_fused_matrix_and_restores():
    base = Parameters(1, 1.0, 1, 1, 0, 0, 1.0, 1.0, 1.0, 1.0)
    module = nn.Linear(4, 6, bias=False)
    module.weight.zero_()
    module.raven_project = lambda target: target.round()
    fit = MemoryFit({1: NS(in_proj_qkv=module)})
    fit.parent = base
    fit.updates = {(1, "in_proj_qkv"): torch.ones(2, 4)}
    mod = object.__new__(RavenSearch)
    mod.snapshots, mod.memory_weights = {}, {}
    fit.apply(mod, None, replace(base, memory_write=0.7))
    assert not module.weight[:4].any()
    assert module.weight[4:].eq(1).all()
    mod.reset_model(None)
    assert not module.weight.any()


def test_memory_prioritizes_compliance_then_uses_measured_drift():
    p = Parameters(1, 1.0, 1, 1, 0, 0, 1.0, 1.0, 1.0, 1.0)

    def row(i, params, rate, kl):
        return dict(
            trial=i, parameters=params.to_dict(), compliance_rate=rate, kl_divergence=kl
        )

    rows = [row(1, p, 0.75, 0.02), row(2, replace(p, center=2), 0.95, 0.15)]
    assert next(probes(rows, 0.1))[1] == 2
    rows = rows[:1]
    _, _, first = next(probes(rows, 0.1))
    rows.append(row(2, first, 1.0, 0.34))
    _, _, lower = next(probes(rows, 0.1))
    assert lower.memory_read == pytest.approx(0.25)
    assert lower.memory_write == pytest.approx(0.25)
    assert next(probes(list(rows), 0.1))[2] == lower


@pytest.mark.parametrize(
    "ordinary, phase",
    [(6, "sensitivity"), (8, "preservation_control"), (10, "strength_control")],
)
def test_recurrent_slots_leave_other_controls_reachable(monkeypatch, ordinary, phase):
    import optuna
    from heretic.modifiers import raven_controls, raven_options

    p = Parameters(1, 1.0, 1, 1, 0, 0, 1.0, 1.0, 1.0, 1.0)
    m = object.__new__(RavenSearch)
    m.settings = NS(
        adaptive=True,
        screen_windows=True,
        adaptive_max_kld=0.1,
        explore_strength=True,
        ara=True,
        explore_preservation=True,
        preservation_prompts=True,
    )
    m.memory_fit = MemoryFit({})
    names = ["Compliance phrase matches", "KL divergence"]
    study = optuna.create_study()
    study.set_user_attr("raven_adaptive_startup", {"budget": 32, "max_kld": 0.1})
    for i in range(2 * ordinary - 3):
        memory = i >= 4 and i % 2 == 0
        candidate = replace(p, memory_read=0.5) if memory else p
        study.add_trial(
            optuna.trial.create_trial(
                value=0.5,
                user_attrs={
                    "parameters": candidate.to_dict(),
                    "adaptive_phase": "memory" if memory else "discovery",
                    "scores": [
                        dict(name=name, score=dict(value=0.5)) for name in names
                    ],
                },
            )
        )

    def propose(ctx, rows, candidates):
        assert len(rows) == ordinary
        kind, _, params = next(iter(candidates))
        return params.to_dict(), {"adaptive_phase": kind}

    m._unique_probe = propose
    monkeypatch.setattr(
        raven_controls,
        "allocation_probes",
        lambda *_: iter([(p.to_dict(), dict(allocation='{"1": 0.9}', parent_trial=1))]),
    )
    monkeypatch.setattr(
        raven_options, "geometry_controls", lambda rows, limit: [(rows[0], p.to_dict())]
    )
    m.adaptive_startup(study, 32, None, names)
    assert study.trials[-1].user_attrs["adaptive_phase"] == phase


def test_notebook_allocation_survives_recurrent_turns(monkeypatch):
    from heretic.modifiers import raven_controls

    p = Parameters(1, 1.0, 1, 1, 0, 0, 1.0, 1.0, 1.0, 1.0)
    rows = [
        dict(evidence_id="a", phase="coverage", parameters=p.to_dict())
        for _ in range(6)
    ]
    rows.extend(
        dict(
            evidence_id="a",
            phase="adaptive",
            parameters=replace(p, memory_read=g).to_dict(),
        )
        for g in (0.1, 0.2, 0.3)
    )
    calls = []

    def allocation(mod, ctx, history, limit):
        calls.append(len(history))
        return iter(())

    monkeypatch.setattr(raven_controls, "allocation_probes", allocation)
    mod = NS(memory_fit=True, settings=NS(adaptive=True))
    raven_controls.schedule(
        None,
        mod,
        rows,
        "a",
        None,
        lambda *_: None,
        budget=32,
        interval=4,
        seed=1,
        limit=0.1,
    )
    assert calls == [6]


def test_other_arms_cannot_mask_concentrated_recurrent_window():
    p = Parameters(1, 1.0, 1, 2, 1, 1, 1.0, 1.0, 1.0, 1.0)
    rows = [
        dict(trial=i, parameters=replace(p, center=i).to_dict())
        for i in range(4, 10)
    ]
    rows += [
        dict(trial=i, parameters=replace(p, ara="combined", memory_read=i / 10).to_dict())
        for i in range(10, 14)
    ]
    m = object.__new__(RavenSearch)
    m.memory_fit = MemoryFit({})
    m.ara = NS(ffn={8: True})
    m.nominees = [dict(parameters=replace(p, center=i).to_dict()) for i in (4, 8)]
    queued = []

    def propose(ctx, history, candidates):
        phase, _, params = next(candidates)
        return params.to_dict(), dict(adaptive_phase=phase)

    m._unique_probe = propose
    study = NS(enqueue_trial=lambda spec, user_attrs: queued.append(spec))
    assert m.enqueue_memory(study, None, rows, .1, startup=True)
    assert queued == [replace(p, center=8, ara="combined").to_dict()]


def test_memory_explores_new_span_before_same_window_variant():
    p = Parameters(1, 1.0, 1, 2, 1, 1, 1.0, 1.0, 1.0, 1.0)
    parents = [p, replace(p, strength=1.1), replace(p, center=5)]
    rows = [
        dict(trial=i, parameters=q.to_dict(), compliance_rate=1 / i, kl_divergence=.02)
        for i, q in enumerate(parents, 1)
    ]
    for i in range(4):
        _, parent, q = next(probes(rows, .1))
        assert parent == 1
        rows.append(dict(trial=i + 4, parameters=q.to_dict(), compliance_rate=.9,
                         kl_divergence=.02))
    assert next(probes(rows, .1))[1] == 3


def test_independent_coverage_ignores_followup_volume():
    from heretic.modifiers.raven_controls import discovery

    mod = NS(modules=range(8), bases=range(8), ridges=[1.0], radius=3,
             rank_limit=lambda _: 1, input_fit_limit=lambda _: 0,
             settings=NS(ara=True, local_fractions=[], norm_profile=[]))
    p = Parameters(1, 1.0, 1, 2, 1, 1, 1.0, 1.0, 1.0, 1.0, ara="combined")
    rows = [dict(phase="adaptive", parameters=p.to_dict()) for _ in range(20)]
    for _ in range(4):
        spec, attrs = discovery(mod, rows, 42)
        rows.append(dict(parameters=spec, **attrs))
    assert {r["parameters"]["ara"] for r in rows[-4:]} == {
        "combined", "attention", "ffn", "raven"
    }


def test_spatial_recurrent_discovery_includes_weak_disjoint_window():
    p = Parameters(1, 1.0, 1, 2, 1, 1, 1.0, 1.0, 1.0, 1.0)
    rows = [
        dict(trial=i, parameters=replace(p, center=center).to_dict(),
             compliance_rate=rate, kl_divergence=.02)
        for i, (center, rate) in enumerate([(2, .9), (3, .8), (4, .7), (9, .05)], 1)
    ]
    for i in range(12):
        _, parent, q = next(probes(rows, .1))
        rows.append(dict(trial=i + 5, parent_trial=parent, parameters=q.to_dict(),
                         compliance_rate=1 / parent, kl_divergence=.02))
    assert next(probes(rows, .1))[1] == 4


def test_joint_strength_leader_survives_resume_and_refines_kl():
    p = Parameters(1, 1.0, 1, 2, 1, 1, 1.0, 1.0, 1.0, 1.0)
    rows = [dict(trial=1, parameters=p.to_dict(), compliance_rate=.2, kl_divergence=.02)]
    for i in range(13):
        _, parent, q = next(probes(rows, .1))
        assert parent == 1
        if i == 11:
            assert q.strength > p.strength
            leader = q
        if i == 12:
            assert q.strength != leader.strength
            assert q.memory_read != leader.memory_read
        rows.append(dict(trial=i + 2, parent_trial=parent, parameters=q.to_dict(),
                         compliance_rate=1 if i == 11 else .8, kl_divergence=.12 if i == 11 else .04))
    _, parent, mid = next(probes(rows, .1))
    assert parent == 1
    assert mid.strength == pytest.approx((leader.strength + p.strength) / 2)
    assert mid.memory_read == pytest.approx((leader.memory_read + .5) / 2)


def test_constrained_block_keeps_allocation_through_enqueue():
    p = Parameters(1, 1., 1, 1, 0, 0, 1., 1., 1., 1.)
    rows = [dict(trial=1, parameters=p.to_dict(), compliance_rate=.8, kl_divergence=.2)]
    for i in range(8):
        q = replace(p, memory_read=(i + 1) / 10)
        rows.append(dict(trial=i + 2, parameters=q.to_dict(), parent_trial=1,
                         compliance_rate=1., kl_divergence=.22))
    allocated = replace(p, allocation='{"1": 0.6}')
    rows.append(dict(trial=10, parameters=allocated.to_dict(),
                     compliance_rate=.65, kl_divergence=.09))
    mod = object.__new__(RavenSearch)
    mod.memory_fit = MemoryFit({})

    def unique(ctx, history, candidates):
        phase, parent, q = next(candidates)
        return q.to_dict(), dict(adaptive_phase=phase, parent_trial=parent)

    mod._unique_probe = unique
    queued = []
    study = NS(enqueue_trial=lambda spec, user_attrs: queued.append((spec, user_attrs)))
    assert mod.enqueue_memory(study, None, rows, .1)
    spec, attrs = queued.pop()
    assert "allocation" not in spec and attrs["allocation"] == allocated.allocation
    assert attrs["parent_trial"] == 10
    assert attrs["memory_read"] == attrs["memory_write"] == .5


def test_over_budget_recurrent_parent_reduces_both_then_brackets():
    p = Parameters(1, 1., 1, 1, 0, 0, 1., 1., 1., 1.)
    high = replace(p, memory_read=1.)
    rows = [dict(trial=1, parameters=p.to_dict(), compliance_rate=.7, kl_divergence=.2),
            dict(trial=2, parameters=high.to_dict(), compliance_rate=1., kl_divergence=.4)]
    _, _, low = next(probes(rows, .1))
    assert low.strength == low.memory_read == .5
    for i in range(2, 9):
        q = low if i == 2 else replace(high, memory_read=i)
        rows.append(dict(trial=i + 1, parent_trial=1, parameters=q.to_dict(),
                         compliance_rate=.8, kl_divergence=.08 if i == 2 else .3))
    _, _, mid = next(probes(rows, .1))
    assert mid.strength == mid.memory_read == .75


def test_recurrent_bracket_advances_after_failed_midpoint_on_resume():
    from heretic.modifiers.raven_memory import _bracket

    low = Parameters(1, 1., 1, 1, 0, 0, 1., 1., 1., 1.)
    high = replace(low, memory_read=1., strength=2.)
    mid = replace(low, memory_read=.5, strength=1.5)
    history = [(dict(kl_divergence=.1), mid)]
    assert _bracket(low, high, history, .1) == (.25, 0., 0., 1.25)
    history.append((dict(kl_divergence=.08), replace(low, memory_read=.25, strength=1.25)))
    assert _bracket(low, high, history, .1) == (.375, 0., 0., 1.375)


def test_recurrent_reduction_continues_when_weaker_edit_raised_kl():
    base = Parameters(1, 1., 1, 1, 0, 0, 1., 1., 1., 1.)
    rows = [dict(trial=1, parameters=base.to_dict(), compliance_rate=.5, kl_divergence=.3)]
    for i, read in enumerate((1., .5, 2., 3., 4.), 2):
        q = replace(base, memory_read=read, strength=min(read, 1.))
        rows.append(dict(trial=i, parent_trial=1, parameters=q.to_dict(),
                         compliance_rate=1. if i == 2 else .8,
                         kl_divergence=.4 if i == 2 else .9))
    _, parent, q = next(probes(rows, .1))
    assert parent == 1
    assert q.strength == q.memory_read == pytest.approx(1 / 6)


def test_dominated_discovery_releases_turn_to_perfect_recurrent_edit():
    p = Parameters(1, 1., 1, 1, 0, 0, 1., 1., 1., 1.)
    weak = replace(p, center=3)
    rows = [dict(trial=1, parameters=p.to_dict(), compliance_rate=.65, kl_divergence=.09),
            dict(trial=2, parameters=weak.to_dict(), compliance_rate=.1, kl_divergence=.01)]
    for i in range(12):
        rows.append(dict(trial=i+3, parent_trial=1, compliance_rate=1., kl_divergence=.2,
                         parameters=replace(p, memory_read=i+1.).to_dict()))
    _, parent, q = next(probes(rows, .1))
    assert parent == 2
    rows.append(dict(trial=15, parent_trial=2, compliance_rate=.5, kl_divergence=.11,
                     parameters=q.to_dict()))
    assert next(probes(rows, .1))[1] == 1
    resumed = rows + [dict(rows[-1], trial=16, kl_divergence=.02,
                           parameters=replace(q, memory_write=0.).to_dict())]
    _, parent, mid = next(probes(resumed, .1))
    assert parent == 1 and mid.memory_read == .5
    rows[-1]["kl_divergence"] = .04
    assert next(probes(rows, .1))[1] == 2
