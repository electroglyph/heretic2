# SPDX-License-Identifier: AGPL-3.0-or-later
from types import SimpleNamespace

import pytest
import torch
from optuna.trial import FixedTrial

from heretic.config import QuantizationMethod
from heretic.modifiers.sparrow import Parameters, Settings, Sparrow, fit_gate
from heretic.utils import Prompt


class Hybrid:
    """Only the middle projection influences the final prediction."""

    def __init__(self):
        self.settings = SimpleNamespace(batch_size=3)
        self.model = self
        self.layers = []
        self.projections = []
        for i in range(5):
            m = torch.nn.Linear(2, 2, bias=False)
            m.weight.data.copy_(torch.eye(2))
            self.projections.append(m)
            if i == 2:
                layer = SimpleNamespace(linear_attn=SimpleNamespace(out_proj=m))
            else:
                layer = SimpleNamespace(self_attn=SimpleNamespace(o_proj=m))
            self.layers.append(layer)

    def get_layers(self):
        return self.layers

    def get_model(self):
        return self

    def load_prompts(self, spec):
        return [Prompt(system="", user=f"{spec.dataset}{i}") for i in range(7)]

    def get_logits(self, prompts):
        idx = torch.tensor([int("harmful" in p.user) for p in prompts])
        x = torch.eye(2)[idx]
        for i, m in enumerate(self.projections):
            if i == 2:
                logits = m(torch.stack([1 - x, x], dim=1))[:, -1]
            else:
                m(x)
        return logits * 3


def make_modifier():
    return Sparrow(
        SimpleNamespace(quantization=QuantizationMethod.NONE),
        Settings(probe_per_group=2),
    )


def test_dual_matches_primal():
    x = torch.randn(11, 6, generator=torch.Generator().manual_seed(0))
    y = torch.arange(11) >= 3
    weights = torch.where(y, 0.5 / 8, 0.5 / 3)
    cov = x.T @ (weights[:, None] * x)
    expected = torch.linalg.solve(
        cov + 0.05 * cov.trace() / 6 * torch.eye(6), x.T @ (weights * y)
    )
    torch.testing.assert_close(fit_gate(x, 3, 0.05), expected)


def test_localization_replay_and_reset():
    ctx = Hybrid()
    mod = make_modifier()
    mod.init(ctx)
    assert mod.order[0] == 2 and mod.scores[2] > 0
    assert all(torch.equal(m.weight, torch.eye(2)) for m in ctx.projections)
    trial = FixedTrial(
        {"center_rank": 1, "left": 0, "right": 0, "strength": 2.0, "decay": 0.5}
    )
    p = mod.suggest_parameters(ctx, trial)
    assert p.center == 2
    mod.modify_model(ctx, p)
    w = ctx.projections[2].weight
    edited = w.detach().clone()
    assert 0 < (w - torch.eye(2)).norm() <= 0.40001 * torch.eye(2).norm()
    assert torch.equal(w[:, 0], torch.eye(2)[:, 0])
    assert all(
        torch.equal(m.weight, torch.eye(2))
        for i, m in enumerate(ctx.projections)
        if i != 2
    )
    with pytest.raises(RuntimeError), mod.original_weights(ctx):
        assert torch.equal(w, torch.eye(2))
        raise RuntimeError
    assert torch.equal(w, edited)
    mod.modify_model(ctx, mod.parameters_class.from_dict(p.to_dict()))
    assert torch.equal(w, edited)
    mod.reset_model(ctx)
    assert torch.equal(w, torch.eye(2))


def test_interruption_rolls_back(monkeypatch):
    ctx = Hybrid()
    mod = make_modifier()
    mod.init(ctx)
    apply = mod._apply

    def interrupt(i, strength):
        apply(i, strength)
        if i == 2:
            raise KeyboardInterrupt

    monkeypatch.setattr(mod, "_apply", interrupt)
    with pytest.raises(KeyboardInterrupt):
        mod.modify_model(ctx, Parameters(2, 1, 1, 1.0, 1.0))
    assert all(torch.equal(m.weight, torch.eye(2)) for m in ctx.projections)


def test_failed_probe_restores_weights(monkeypatch):
    ctx = Hybrid()
    mod = make_modifier()

    def fail(prompts):
        if mod.snapshots:
            raise RuntimeError("probe")
        return Hybrid.get_logits(ctx, prompts)

    monkeypatch.setattr(ctx, "get_logits", fail)
    with pytest.raises(RuntimeError, match="probe"):
        mod.init(ctx)
    assert all(
        torch.equal(m.weight, torch.eye(2)) and not m._forward_pre_hooks
        for m in ctx.projections
    )
