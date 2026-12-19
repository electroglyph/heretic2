# SPDX-License-Identifier: AGPL-3.0-or-later
from types import SimpleNamespace

import pytest
import torch
from optuna.trial import FixedTrial

from heretic.config import QuantizationMethod
from heretic.modifiers.raven import (
    Parameters,
    Settings,
    Raven,
    fit_coefficients,
    shared_targets,
)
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
            layer = torch.nn.Identity()
            if i == 2:
                layer.linear_attn = SimpleNamespace(out_proj=m)
            else:
                layer.self_attn = SimpleNamespace(o_proj=m)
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
            self.layers[i](x[:, None])
        return logits * 3


def make_modifier():
    return Raven(
        SimpleNamespace(quantization=QuantizationMethod.NONE),
        Settings(probe_per_group=2),
    )


def test_dual_matches_primal():
    x = torch.randn(11, 6, generator=torch.Generator().manual_seed(0))
    y = torch.randn(11, 3, generator=torch.Generator().manual_seed(1))
    weights = torch.where(torch.arange(11) >= 3, 0.5 / 8, 0.5 / 3)
    cov = x.T @ (weights[:, None] * x)
    expected = torch.linalg.solve(
        cov + 0.05 * cov.trace() / 6 * torch.eye(6), x.T @ (weights[:, None] * y)
    )
    torch.testing.assert_close(fit_coefficients(x, y, 3, 0.05), expected.T)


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


def test_shared_geometry_and_independent_coefficients():
    good = {i: torch.zeros(4, 5) for i in range(4)}
    bad = {i: -torch.eye(5)[i].repeat(4, 1) for i in good}
    bad[0] -= torch.eye(5)[:4]
    source, basis, targets = shared_targets(good, bad, 4, source=0)
    assert source == 0
    torch.testing.assert_close(basis.T @ basis, torch.eye(4))
    assert targets[:4].count_nonzero() == 0
    torch.testing.assert_close(targets[4:] @ basis.T, -bad[0])
    for width in (4, 7):
        x = torch.zeros(8, width)
        x[4:, :4] = torch.eye(4)
        delta = basis @ fit_coefficients(x, targets, 4, 1e-6)
        assert torch.linalg.matrix_rank(delta) == 4
        torch.testing.assert_close(x @ delta.T, targets @ basis.T)
    assert shared_targets(good, bad, 2)[1].shape == (5, 2)


def test_source_selection_and_rank_collapse():
    good = {i: torch.zeros(4, 2) for i in (0, 1)}
    bad = {
        0: torch.tensor([[1.0, 0.0], [-2.0, 0.0]] * 2),
        1: torch.tensor([[1.0, 0.0]] * 4),
    }
    source, basis, _ = shared_targets(good, bad, 4)
    assert source == 1 and basis.shape == (2, 1)
    with pytest.raises(ValueError, match="source layer"):
        shared_targets(good, bad, 4, 42)
    with pytest.raises(ValueError, match="Incompatible"):
        Parameters.from_dict(
            {"center": 2, "left": 1, "right": 0, "strength": 1.0, "decay": 0.5}
        )


@pytest.mark.parametrize("flatten", [False, True])
def test_parallel_residual_streams_and_cleanup(flatten):
    from heretic.modifiers.raven import capture, writers

    ctx = Hybrid()

    def streams(layer, args, output):
        pair = torch.stack((output, 3 * output), dim=2)
        return (pair.flatten(2) if flatten else pair, None)

    handle = ctx.layers[2].register_forward_hook(streams)
    try:
        x, residuals, _ = capture(
            ctx, writers(ctx), ctx.load_prompts(Settings().good_prompts)
        )
        torch.testing.assert_close(residuals[2], 2 * x[2])
    finally:
        handle.remove()
    assert all(not layer._forward_hooks for layer in ctx.layers)


def test_search_cached_replay_and_relative_profile():
    from heretic.modifiers.raven_search import Settings as SearchSettings
    from heretic.modifiers.raven_search import RavenSearch

    ctx = Hybrid()
    mod = RavenSearch(
        SimpleNamespace(quantization=QuantizationMethod.NONE),
        SearchSettings(
            probe_per_group=2,
            calibration_batch_size=1,
            source_layer=2,
            extra_sources=[1, 3],
            extra_ridges=[1.0],
            norm_profile=[0.03, 0.38, 0.19],
        ),
    )
    mod.init(ctx)
    assert ctx.settings.batch_size == 3
    assert len(mod.bank) == 3 * 2 * 5
    p = mod.suggest_parameters(
        ctx,
        FixedTrial(
            {
                "center": 2,
                "source": 3,
                "ridge": 1.0,
                "rank": 1,
                "left": 1,
                "right": 1,
                "strength": 1.0,
                "decay": 1.0,
                "edge": 1.0,
                "secondary": 1.0,
                "profile_mix": 1.0,
            }
        ),
    )
    mod.modify_model(ctx, p)
    for i, expected in enumerate([0.0, 0.03, 0.38, 0.19, 0.0]):
        assert float(
            (ctx.projections[i].weight.detach() - torch.eye(2)).norm()
            / torch.eye(2).norm()
        ) == pytest.approx(expected, abs=1e-6)
    weights = [m.weight.detach().clone() for m in ctx.projections]
    mod.modify_model(ctx, mod.parameters_class.from_dict(p.to_dict()))
    assert all(
        torch.equal(m.weight, w) for m, w in zip(ctx.projections, weights, strict=True)
    )
    mod.reset_model(ctx)
    assert all(torch.equal(m.weight, torch.eye(2)) for m in ctx.projections)


@pytest.mark.parametrize(("depth", "source", "center"), [(7, 5, 2), (11, 1, 8)])
def test_discover_independent_source_and_writer(depth, source, center):
    from heretic.modifiers.raven_search import Settings as SearchSettings
    from heretic.modifiers.raven_search import RavenSearch

    class Relocated(Hybrid):
        def __init__(self):
            super().__init__()
            self.layers = []
            for _ in range(depth):
                layer = torch.nn.Identity()
                writer = torch.nn.Linear(2, 2, bias=False)
                writer.weight.data.copy_(torch.eye(2))
                layer.self_attn = SimpleNamespace(o_proj=writer)
                self.layers.append(layer)

        def get_logits(self, prompts):
            x = torch.eye(2)[[int("harmful" in p.user) for p in prompts]]
            logits = x.clone()
            for i, layer in enumerate(self.layers):
                y = layer.self_attn.o_proj(x)
                # Distractors point the wrong way. The source is independent
                # of the three writers that influence the response.
                layer((x if i == source else -x)[:, None])
                if abs(i - center) <= 1:
                    logits = logits + (y - x) * (1.0 if i == center else 0.35)
            return 2 * logits

    ctx = Relocated()
    mod = RavenSearch(
        SimpleNamespace(quantization=QuantizationMethod.NONE),
        SearchSettings(probe_per_group=2),
    )
    mod.init(ctx)
    assert set(mod.bases) == set(range(depth))
    assert mod.source_order[0] == source
    assert mod.order[0] == center
    assert mod.window == (1, 1)
    assert not mod.snapshots
    # Reconstruct the selection objective using the exported per-prompt terms.
    n = mod.settings.probe_per_group
    assert len(mod.prompt_hashes) == 2
    assert set(mod.split_agreement) == set(mod.modules)
    for row in mod.probe_rows:
        gain = sum(row["gain"][n:]) / n
        drift = max(0, sum(row["kl"][:n]) / n)
        assert row["score"] == pytest.approx(
            gain - mod.settings.kl_penalty * drift, abs=1e-6
        )
        assert row["center"] in row["amounts"]


def window_search():
    from heretic.modifiers.raven_search import Settings as SearchSettings
    from heretic.modifiers.raven_search import RavenSearch

    return RavenSearch(
        SimpleNamespace(quantization=QuantizationMethod.NONE),
        SearchSettings(screen_windows=True, probe_per_group=2),
    )


def test_windows_without_opening_contrast():
    ctx = Hybrid()
    forward = ctx.get_logits
    ctx.get_logits = lambda prompts: torch.zeros_like(forward(prompts))
    mod = window_search()
    mod.init(ctx)
    assert mod.discovery["intervals"] == 15
    assert not mod.probe_rows
    assert len(mod.nominees) == 3
    for proposal in mod.nominees:
        p = mod.parameters_class.from_dict(proposal["parameters"])
        mod.modify_model(ctx, p)
        assert mod.amounts
        mod.reset_model(ctx)
        assert all(torch.equal(m.weight, torch.eye(2)) for m in ctx.projections)


@pytest.mark.parametrize("first,source", [(1, 4), (3, 0)])
def test_joint_window_cancels_reference_leakage(first, source):
    mod = window_search()
    mod.modules = dict.fromkeys(range(5))
    mod.radius = 4
    mod.norms = dict.fromkeys(mod.modules, 100.0)
    mod.max_rank = 1
    mod.bases = {s: torch.eye(1) for s in (0, 4)}
    mod.ridges = [0.05]
    mod.bank = {
        (s, 0.05, i): torch.tensor([[1.0 if s == source else -1.0]])
        for s in mod.bases
        for i in mod.modules
    }
    x = {i: torch.tensor([3.0, 3.0, 0.0, 0.0])[:, None] for i in mod.modules}
    x[first] = torch.tensor([1.0, 1.0, 1.0, 0.0])[:, None]
    x[first + 1] = torch.tensor([-1.0, -1.0, 0.0, 1.0])[:, None]
    mod._screen_windows(x, {s: torch.ones(2, 1) for s in mod.bases})
    best = mod.nominees[0]
    assert best["predicted_gain"] == pytest.approx(1.0)
    p = mod.parameters_class.from_dict(best["parameters"])
    assert p.source == source
    assert mod.window_amounts(p) == pytest.approx({first: 1.0, first + 1: 1.0})


def test_wide_window_endpoint_decay():
    mod = window_search()
    mod.modules = dict.fromkeys(range(40))
    p = mod.parameters_class(8, 0.05, 4, 36, 33, 3, 1.0, 0.526947, 1.0, 1.0)
    weights = mod.window_amounts(p)
    assert weights[3] / weights[36] == pytest.approx(p.decay)
    assert weights[39] == pytest.approx(weights[3])
    assert sum(w * w for w in weights.values()) == pytest.approx(1.0)


class ParallelHybrid(Hybrid):
    """Opposing residuals cancel if streams are averaged."""

    def __init__(self):
        super().__init__()
        for layer in self.layers:
            layer.attn_hyper_connection = torch.nn.Identity()

    def get_logits(self, prompts):
        x = torch.eye(2)[[int("harmful" in p.user) for p in prompts], :][:, None]
        for i, m in enumerate(self.projections):
            h = x.new_tensor([1.5, 0.5, 1.0, 1.0]).expand(len(x), 1, 4)
            self.layers[i].attn_hyper_connection((x, x, h))
            out = m(x)
            if i == 2:
                logits = out[:, -1] * 3
            self.layers[i](torch.cat((x, -x, x, -x), -1))
        return logits


@pytest.mark.parametrize("mixing", [False, True])
def test_post_first_attention_streams(mixing):
    class PostFirst(Hybrid):
        def __init__(self):
            super().__init__()
            for i, layer in enumerate(self.layers):
                layer.attn_hc = torch.nn.Identity()
                if i != 2:
                    layer.self_attn = SimpleNamespace(o_b_proj=self.projections[i])

        def get_logits(self, prompts):
            x = torch.eye(2)[[int("harmful" in p.user) for p in prompts]][:, None]
            for i, layer in enumerate(self.layers):
                post = x.new_tensor([1.5, 0.5]).expand(len(x), 1, 2)
                mix = torch.eye(2).expand(len(x), 1, 2, 2)
                layer.attn_hc((post, mix, x) if mixing else (post, x))
                out = self.projections[i](x)
                if i == 2:
                    logits = out[:, -1] * 3
                layer(torch.stack((x, -x), dim=2))
            return logits

    ctx = PostFirst()
    mod = window_search()
    mod.init(ctx)
    assert mod.discovery["residual_streams"] == 2
    expected = torch.tensor([1.5, 0.5]).expand(5, 4, 2)
    torch.testing.assert_close(mod.window_tensors["injection"], expected)
    assert all(not layer.attn_hc._forward_hooks for layer in ctx.layers)


def test_stream_detection_rejects_partial_or_invalid_injection():
    ctx = ParallelHybrid()
    del ctx.layers[1].attn_hyper_connection
    with pytest.raises(ValueError, match="Mixed attention"):
        window_search().init(ctx)
    hc = ctx.layers[1].attn_hyper_connection = torch.nn.Identity()
    with hc.register_forward_hook(lambda m, a, out: (*out[:2], out[2][..., :2])):
        with pytest.raises(ValueError, match="Invalid Raven stream injection"):
            window_search().init(ctx)
    assert all(not layer.attn_hyper_connection._forward_hooks for layer in ctx.layers)


def test_stream_auto_selection_without_a_model_name():
    ctx = ParallelHybrid()
    mod = window_search()
    mod.settings = type(mod.settings)(probe_per_group=2)
    mod.init(ctx)
    assert mod.stream_fit is not None
    assert mod.discovery["residual_streams"] == 4

    ctx = Hybrid()
    ctx.config = SimpleNamespace(hc_mult=4)
    with pytest.raises(ValueError, match="without supported attention injection"):
        window_search().init(ctx)


def test_stream_guard_skipped_for_single_stream():
    mod = window_search()
    mod.settings.guard_offset = -8
    mod.init(Hybrid())
    assert mod.discovery["residual_streams"] == 1
    assert mod.discovery["guard_offset"] is None
    assert mod.stream_fit is None


def test_stream_screen_and_forward_verification():
    ctx = ParallelHybrid()
    mod = window_search()
    mod.init(ctx)
    assert mod.window_tensors["targets"].shape == (5, 2, 4, 1)
    assert mod.window_tensors["injection"].shape == (5, 4, 4)
    assert len(mod.probe_rows) == 6
    assert len(mod.nominees) == 3
    assert mod.discovery["method"] == "verified_windows"
    assert mod.discovery["nominees"] == mod.nominees
    assert mod.nominees[0]["probe_score"] > 0
    assert mod.nominees[0]["probe_score"] == max(r["score"] for r in mod.probe_rows)
    assert all(len(r["reference_kl"]) == 2 for r in mod.probe_rows)
    assert all(torch.equal(m.weight, torch.eye(2)) for m in ctx.projections)
    assert all(not layer.attn_hyper_connection._forward_hooks for layer in ctx.layers)
    # Recompute the nominated window's gain from actual injection weights.
    t = mod.window_tensors
    p = mod.parameters_class.from_dict(mod.nominees[0]["parameters"])
    mod.modify_model(ctx, p)
    writer_inputs = torch.eye(2).repeat_interleave(2, dim=0)
    pred = sum(
        ((writer_inputs @ (weight.weight.detach() - torch.eye(2)).T) @ mod.basis)[
            :, None, :
        ]
        * t["injection"][i, :, :, None]
        for i, weight in enumerate(ctx.projections)
    )
    mod.reset_model(ctx)
    goal = t["targets"][p.source]
    error = pred[:2].square().sum() + (pred[2:] - goal).square().sum()
    assert mod.nominees[0]["predicted_gain"] == pytest.approx(
        float(1 - error / goal.square().sum()), abs=1e-6
    )


def test_failed_window_forward_restores_weights_and_batch_size(monkeypatch):
    ctx = ParallelHybrid()
    forward = ctx.get_logits

    def fail_when_edited(prompts):
        if any(not torch.equal(m.weight, torch.eye(2)) for m in ctx.projections):
            raise RuntimeError("interrupted verification")
        return forward(prompts)

    monkeypatch.setattr(ctx, "get_logits", fail_when_edited)
    mod = window_search()
    mod.settings.calibration_batch_size = 1
    with pytest.raises(RuntimeError, match="interrupted verification"):
        mod.init(ctx)
    assert ctx.settings.batch_size == 3
    assert all(torch.equal(m.weight, torch.eye(2)) for m in ctx.projections)


def test_joint_allocation_matches_primal_and_tracks_writer_changes():
    from heretic.modifiers.raven_streams import allocation, stream_basis

    mix = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.1, 1.0]], dtype=torch.double)
    step = torch.tensor([1.0, 3.0, 2.0], dtype=torch.double)
    power = step.square() / step.square().mean() + 0.1
    primal = torch.linalg.solve(mix @ mix.T + 0.1 * torch.diag(1 / power), mix)
    torch.testing.assert_close(allocation(mix, step), primal)
    assert primal[1, 0] > primal[0, 0]
    batched = allocation(torch.stack([mix, mix]), torch.stack([step, step * 3]))
    torch.testing.assert_close(batched, primal.expand(2, -1, -1))
    assert torch.isfinite(allocation(mix * 0, step * 0)).all()
    contrast = torch.tensor(
        [[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, -2.0, 0.0]]
    )
    axes = stream_basis(contrast, 4)
    assert axes.shape == (3, 2)
    torch.testing.assert_close(contrast @ axes @ axes.T, contrast)
    torch.testing.assert_close(axes.T @ axes, torch.eye(2))


class MaskedInput(torch.nn.Module):
    def forward(self, x, attention_mask):
        return x


class GuardedHybrid(ParallelHybrid):
    def __init__(self):
        super().__init__()
        self.model = MaskedInput()
        self.padded = False

    def get_logits(self, prompts):
        n = len(prompts)
        mask = torch.ones(n, 8)
        if self.padded:
            mask[0, 0] = 0
        # Trigger the same prefill mask check as generate().
        self.model(torch.zeros(n, 8), attention_mask=mask)
        x = torch.zeros(n, 8, 2)
        x[:, 0, 1] = 1
        x[:, -1] = torch.eye(2)[[int("harmful" in p.user) for p in prompts]]
        for i, m in enumerate(self.projections):
            h = x.new_ones(n, 8, 4)
            h[:, :, 0] = 1.5
            self.layers[i].attn_hyper_connection((x, x, h))
            out = m(x.reshape(-1, 2)).view_as(x)
            if i == 2:
                logits = out[:, -1] * 3
            self.layers[i](torch.cat((x, -x, x, -x), -1))
        return logits


def test_guard_fit_and_held_out_responses():
    ctx = GuardedHybrid()
    mod = window_search()
    mod.settings.guard_offset = -8
    mod.init(ctx)
    t = mod.window_tensors
    # One positive opening and two identical guard inputs per pair of prompts.
    expected = 5 / (15 + mod.settings.ridge)
    assert t["guard_responses"].shape == (5, 1, 4)
    torch.testing.assert_close(
        t["guard_responses"], torch.full_like(t["guard_responses"], expected)
    )
    assert t["gate_responses"][:, :, :2].count_nonzero() == 0
    assert not ctx.model._forward_pre_hooks


def test_guard_rejects_padding_and_restores_hooks():
    ctx = GuardedHybrid()
    ctx.padded = True
    mod = window_search()
    mod.settings.guard_offset = -8
    with pytest.raises(ValueError, match="outside the prompt"):
        mod.init(ctx)
    assert not ctx.model._forward_pre_hooks
    assert all(not m._forward_pre_hooks for m in ctx.projections)
    assert ctx.settings.batch_size == 3


def test_endpoint_source_balance_and_scale():
    from heretic.modifiers.raven_search import normalized_sources

    g, b = torch.ones(2, 4, 3), torch.zeros(5, 4, 3)
    scores = normalized_sources({3: g, 7: g * 9, 9: b}, {3: b, 7: b, 9: b}, [9, 7, 3])
    assert list(scores) == [3, 7]
    assert scores[3] == pytest.approx(2**0.5)
    assert scores[7] == pytest.approx(scores[3])


def test_endpoint_shortlist():
    from heretic.modifiers.raven_search import window_shortlist

    intervals = [(0, 0, 0), (3, 3, 3), (7, 7, 7)]
    layers = [0, 3, 7]
    scores = torch.tensor([[9.0, 1.0], [8.0, 2.0], [6.0, 4.0]])[:, :, None, None]

    def run(limit=2):
        return window_shortlist(
            scores, intervals, layers, [3, 7], limit, {7: 1.0, 3: 1.0}
        )

    old, new = run()
    assert new == old == {1: [(0, 0), (1, 0)]}
    scores[1, 0] = 3
    old, new = run()
    assert old == {1: [(0, 0), (2, 0)]}
    assert new == {1: [(0, 0), (1, 0)]}
    assert run(1)[0] == run(1)[1]
    scores[1, 0] = -torch.inf
    assert run()[0] == run()[1]
    scores[1, 0] = 10
    assert run()[0] == run()[1]


def test_pair_directions_cancel_shared_prefix_and_use_identical_gates():
    from heretic.modifiers.raven_pairs import fit_maps

    rng = torch.Generator().manual_seed(71)

    def sample(*shape):
        return torch.randn(*shape, generator=rng, dtype=torch.double)

    target = torch.arange(16) % 2 == 0
    rows = sample(16, 2, 4, 12)
    inputs = sample(16, 2, 2, 8)
    injection = sample(16, 2, 4)
    pairs = sample(16, 2, 2, 4, 12)

    def fit(p):
        return fit_maps(rows, injection, inputs, p, target, [3, 4], 0.05, 4, 11)

    bank = fit(pairs)
    shifted = fit(pairs + sample(1, 2, 2, 4, 12))
    for name in ("baseline", "paired", "union", "shuffled"):
        assert bank[name + ".basis"].shape == (12, 4)
        for i in (3, 4):
            assert torch.equal(bank[f"{name}.{i}.v"], bank[f"baseline.{i}.v"])
            torch.testing.assert_close(bank[f"{name}.{i}.u"], shifted[f"{name}.{i}.u"])


def test_paired_screen_requires_transfer_and_benign_preservation():
    from heretic.modifiers.raven_pairs import screen

    y = torch.arange(12) < 6
    x = torch.zeros(12, 3, 2, 1, 2)
    x[y, ..., 0] = 1
    x[~y, ..., 1] = 1
    h = torch.ones(12, 3, 2, 1, 1)
    bank = {}
    for name in ("reference", "baseline", "paired", "union", "shuffled"):
        axis = torch.eye(2)[int(name == "baseline")].view(1, 2)
        bank[name + ".basis"] = axis.T
        bank[name + ".3.u"] = axis
        bank[name + ".3.v"] = torch.tensor([[1.0, float(name == "union")]])

    def run():
        return screen(bank, [3], x, h, y, 19)[0]

    result = run()
    assert result["paired"]["passed"]
    assert not result["union"]["passed"]
    assert not result["shuffled"]["passed"]
    bank["paired.3.v"][0, 1] = 1
    x[y, 2, ..., 1] = 3
    x[~y, ..., 1] = 0
    assert not run()["paired"]["passed"]


@pytest.mark.parametrize("depth,peak", [(7, 2), (13, 10), (31, 17), (51, 43)])
def test_stock_endpoint_moves_with_signal(depth, peak):
    mod = window_search()
    mod.settings.probe_neighbors = False
    mod.modules = dict.fromkeys(range(depth))
    mod.discovery = {
        "sources": list(range(depth)),
        "normalized_sources": {str(i): 1 / (1 + abs(i - peak)) for i in range(depth)},
    }
    mod.ridges = [0.05, 1.0]
    intervals = [(a, (a + b) // 2, b) for a in range(depth) for b in range(a, depth)]
    scores = torch.zeros(len(intervals), depth, 2, 4)
    scores[:, 0] = 1.0
    scores[:, peak, 1, 3] = 0.9
    mod.window_tensors = {
        "intervals": torch.tensor(intervals),
        "scores": scores,
        "strengths": scores * 2,
    }
    mod.nominees = [
        {
            "parameters": mod.parameters_class(
                0, 0.05, 1, 0, 0, 0, 2.0, 1.0, 1.0, 1.0
            ).to_dict()
        }
    ]
    plan = mod.plan_startup_windows(3 * depth)
    assert len(plan) == peak + 2
    for start, row in enumerate(reversed(plan[1:])):
        p = mod.parameters_class.from_dict(row["parameters"])
        assert (p.center - p.left, p.center + p.right) == (start, peak)
        assert (p.source, p.ridge, p.rank) == (peak, 1.0, 4)
        assert p.strength == pytest.approx(1.8)
    mod.settings.scan_contrast_peak = False
    assert mod.plan_startup_windows(depth) == mod.nominees


def test_native_raven_startup_resume():
    import optuna

    mod = window_search()
    mod.init(Hybrid())
    study = optuna.create_study()
    mod.enqueue_startup_windows(study, 2)
    expected = study.user_attrs["raven_startup_windows"]
    assert len(expected) == 2
    for i in range(2):
        mod.enqueue_startup_windows(study, 2)
        assert len(study.trials) == 2
        trial = study.ask()
        assert (
            mod.suggest_parameters(None, trial).to_dict() == expected[i]["parameters"]
        )
        study.tell(trial, 0.0)
    assert all(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials)


def test_mixed_stream_ranks_do_not_truncate_other_sources():
    ctx = ParallelHybrid()
    mod = window_search()

    def split_streams(layer, args, output):
        x = output[..., :2]
        return torch.cat((x, x * x.new_tensor([1, 0]), x, -x), -1)

    with ctx.layers[2].register_forward_hook(split_streams):
        mod.init(ctx)
    assert mod.discovery["source_ranks"] == [1, 1, 2, 1, 1]
    assert mod.max_rank == mod.stream_fit.rank == 2
    scores = mod.window_tensors["scores"]
    assert scores[:, 2, :, 1].isfinite().any()
    assert scores[:, [0, 1, 3, 4], :, 1].isneginf().all()
    assert mod.window_tensors["targets"][[0, 1, 3, 4], ..., 1].count_nonzero() == 0
    for row in mod.plan_startup_windows(30):
        p = mod.parameters_class.from_dict(row["parameters"])
        assert p.rank <= mod.rank_limit(p.source)
    params = dict(mod.nominees[0]["parameters"], rank=2, source=2)
    p = mod.suggest_parameters(ctx, FixedTrial(params))
    assert p.rank == 2
    mod.modify_model(ctx, p)
    for coeff, _ in mod.factors.values():
        assert coeff.shape[0] == 2
        assert torch.linalg.matrix_rank(coeff) == 1
    params["source"] = 0
    assert mod.suggest_parameters(ctx, FixedTrial(params)).rank == 1
    with pytest.raises(ValueError, match="Incompatible"):
        mod.modify_model(ctx, mod.parameters_class.from_dict(params))
    assert all(torch.equal(m.weight, torch.eye(2)) for m in ctx.projections)


def test_scaled_gate_and_displacement_replay_with_guard():
    ctx = GuardedHybrid()
    mod = window_search()
    mod.settings.guard_offset = -8
    mod.settings.compare_input_fits = True
    mod.init(ctx)
    peak = mod.stream_fit.peak
    assert peak is not None
    assert "scaled_inputs.0.0" in mod.window_tensors
    params = dict(mod.nominees[0]["parameters"], source=peak)
    for mode in [0, 1, 2]:
        p = mod.suggest_parameters(None, FixedTrial(dict(params, input_fit=mode)))
        mod.modify_model(ctx, p)
        weights = [m.weight.clone() for m in ctx.projections]
        assert mod.factors
        mod.reset_model(ctx)
        assert all(torch.equal(m.weight, torch.eye(2)) for m in ctx.projections)
        mod.modify_model(ctx, mod.parameters_class.from_dict(p.to_dict()))
        assert all(
            torch.equal(m.weight, w)
            for m, w in zip(ctx.projections, weights, strict=True)
        )
        mod.reset_model(ctx)
    with pytest.raises(ValueError, match="Incompatible"):
        mod.modify_model(
            ctx,
            mod.parameters_class.from_dict(
                dict(params, input_fit=2, source=(peak + 1) % 5)
            ),
        )


def test_scaled_displacement_matches_direct_reduced_rank_regression():
    from heretic.modifiers.raven_streams import StreamFit

    gen = torch.Generator().manual_seed(11)
    x = torch.randn(9, 2, 6, generator=gen, dtype=torch.double)
    x[:, :, 0] = 0
    y = torch.randn(5, 3, 4, generator=gen, dtype=torch.double)
    fit = StreamFit.__new__(StreamFit)
    fit.scaled = {}
    fit.displacements = y
    fit.fit_scaled_inputs(0, x, 4, 0.2)
    mix = torch.tensor([0.5, 1.0, -0.2], dtype=torch.double)
    flat = x.flatten(0, 1)
    rms = flat.square().mean(0).sqrt()
    rms = rms.clamp_min(0.1 * rms.square().mean().sqrt())
    target = x.new_zeros(18, 4)
    target[8::2] = mix @ y
    weights = torch.tensor([0.5 / 8] * 8 + [0.5 / 10] * 10, dtype=torch.double).sqrt()[
        :, None
    ]
    X = flat / rms * weights
    Y = target * weights
    reg = 0.2 * X.square().sum() / len(X)
    gram = X.T @ X + reg * torch.eye(6, dtype=X.dtype)
    b = torch.linalg.solve(gram, X.T @ Y)
    for rank in (1, 2, 4):
        v = torch.linalg.eigh(Y[:, :rank].T @ X @ b[:, :rank]).eigenvectors[:, -1:]
        expected = (b[:, :rank] @ v @ v.T / rms[:, None]).T
        actual = fit.displaced(0, SimpleNamespace(rank=rank, ridge=0.2), mix)
        torch.testing.assert_close(actual, expected.float())


def test_input_pairs_respect_budget_and_followups_share_widths():
    mod = window_search()
    mod.modules = dict.fromkeys(range(12))
    mod.radius = 11
    mod.stream_fit = SimpleNamespace(peak=9)
    rows = [
        {
            "parameters": {
                "source": 9,
                "center": 9,
                "left": i,
                "right": 0,
                "input_fit": 0,
                "strength": 1.0,
            }
        }
        for i in range(10)
    ]
    plan = mod._paired_inputs(rows.copy(), 9, 20)
    assert len(plan) == 20
    assert {r["parameters"]["left"] for r in plan[10:]} == set(range(10))
    assert all(r["parameters"]["input_fit"] == 2 for r in plan[10:])
    small = mod._paired_inputs(rows.copy(), 9, 12)
    assert [r["parameters"]["left"] for r in small[10:]] == [0, 9]
    controls = mod._paired_inputs(rows.copy(), 9, 30)[20:]
    assert {r["parameters"]["left"] for r in controls} == {0, 1, 3, 7, 9}
    assert all(r["parameters"]["input_fit"] == 1 for r in controls)
    history = [
        dict(
            **rows[i],
            trial=i + 1,
            compliance_rate=1.0 - i * 0.01,
            kl_divergence=0.4 if i == 0 else 0.02,
        )
        for i in (0, 9)
    ]
    parent, key, params = next(mod.matched_probes(history, 0.1))
    assert parent["trial"] == 1 and key == "strength" and params["strength"] == 0.5
    proposals = list(mod.matched_probes(history[:1], 0.1))
    assert {key for _, key, _ in proposals} == {"strength", "input_fit", "left"}
    history.append(dict(history[0], trial=11, parent_trial=1, parameters=params))
    parent, key, params = next(mod.matched_probes(history, 0.1))
    assert parent["trial"] == 10 and key == "input_fit" and params["input_fit"] == 1


@pytest.mark.parametrize("parallel", [False, True])
def test_window_verification_respects_stream_layout(monkeypatch, parallel):
    from heretic.modifiers import raven_search

    shortlist = raven_search.window_shortlist
    calls = []

    def capture_scores(scores, intervals, layers, sources, limit, source_scores):
        calls.append(source_scores)
        return shortlist(scores, intervals, layers, sources, limit, source_scores)

    monkeypatch.setattr(raven_search, "window_shortlist", capture_scores)
    mod = window_search()
    mod.init(ParallelHybrid() if parallel else Hybrid())
    assert mod.normalized_sources
    assert calls == [mod.normalized_sources if parallel else {}]
    assert mod.settings.kl_penalty == 0
    for row in mod.probe_rows:
        assert row["score"] == pytest.approx(
            sum(row["gain"]) / len(row["gain"]), abs=1e-6
        )
        assert len(row["reference_kl"]) == mod.settings.probe_per_group


def test_single_stream_contrasts_computed_once(monkeypatch):
    from heretic.modifiers import raven_search

    contrasts = raven_search.residual_contrasts
    calls = []

    def count_contrasts(good, bad):
        calls.append(len(good))
        return contrasts(good, bad)

    monkeypatch.setattr(raven_search, "residual_contrasts", count_contrasts)
    mod = window_search()
    mod.init(Hybrid())
    assert calls == [5]
    assert len(mod.bases) == 5
    mod.settings.source_layer = 3
    mod.settings.extra_sources = [3, 1, 1]
    mod.init(Hybrid())
    assert list(mod.bases) == [3, 1]


@pytest.mark.parametrize("fraction", [0.02, 0.5, 1.0])
def test_local_fit_preserves_energy(fraction):
    from heretic.modifiers.raven_search import local_displacement, mix_local

    good = torch.zeros(4, 3)
    bad = torch.tensor([[1.0, 2.0, 1.0], [2.0, 4.0, 1.0], [-1.0, -2.0, 1.0]])
    axis, target = local_displacement(good, bad)
    assert torch.allclose(axis[:, 0], torch.tensor([1.0, 2.0, 0.0]) / 5**0.5)
    assert not target[:4].any()
    torch.testing.assert_close(target[4:], -bad @ axis)
    basis = torch.eye(3)[:, :1]
    coeff = torch.tensor([[3.0, 4.0]])
    local = torch.tensor([[0.0, 2.0]])
    u, v = mix_local(basis, coeff, axis, local, fraction)
    torch.testing.assert_close(u.T @ u, torch.eye(2))
    delta = u @ v
    torch.testing.assert_close(delta.norm(), coeff.norm())
    assert float(delta[1].square().sum()) == pytest.approx(25 * fraction)
    assert torch.equal(coeff, torch.tensor([[3.0, 4.0]]))
    with pytest.raises(ValueError, match="independent"):
        mix_local(basis, coeff, basis, local, fraction)


def test_local_search_replay_and_reset():
    from dataclasses import replace

    from heretic.modifiers.raven_search import (
        Parameters,
        RavenSearch,
    )
    from heretic.modifiers.raven_search import Settings as SearchSettings

    class Varying(Hybrid):
        def get_logits(self, prompts):
            target = torch.tensor([float("harmful" in p.user) for p in prompts])
            index = torch.tensor([float(p.user[-1]) for p in prompts])
            x = torch.stack((target, index), 1)
            for i, m in enumerate(self.projections):
                m(x)
                self.layers[i](x[:, None])
            return x

    ctx = Varying()
    cfg = SearchSettings(
        probe_per_group=2, rank=1, screen_windows=True, local_fractions=[0.02, 0.5, 1.0]
    )
    mod = RavenSearch(SimpleNamespace(quantization=QuantizationMethod.NONE), cfg)
    mod.init(ctx)
    p = Parameters(2, 0.05, 1, 2, 1, 1, 0.2, 1.0, 1.0, 1.0)
    reference = torch.stack([m.weight.detach().clone() for m in ctx.projections])

    def run(p):
        mod.modify_model(ctx, p)
        result = torch.stack([m.weight.detach().clone() for m in ctx.projections])
        mod.reset_model(ctx)
        assert torch.equal(torch.stack([m.weight for m in ctx.projections]), reference)
        return result - reference

    shared = run(p)
    assert shared.norm() > 0
    for fraction in cfg.local_fractions:
        proposal = replace(p, local_fraction=fraction)
        mixed = run(proposal)
        assert torch.equal(mixed, run(Parameters.from_dict(proposal.to_dict())))
        torch.testing.assert_close(mixed.norm(), shared.norm())
        assert not torch.equal(shared, mixed)
    assert torch.equal(run(p), shared)


def test_single_stream_preservation_and_peak_windows():
    class Single(Hybrid):
        def __init__(self):
            super().__init__()
            self.model = MaskedInput()

        def get_logits(self, prompts):
            n = len(prompts)
            self.model(torch.zeros(n, 8), attention_mask=torch.ones(n, 8))
            x = torch.zeros(n, 8, 2)
            x[:, 0] = torch.tensor([1.0, 2.0])
            x[:, -2] = torch.tensor([2.0, 3.0])
            x[:, -1] = torch.eye(2)[[int("harmful" in p.user) for p in prompts]]
            for i, m in enumerate(self.projections):
                out = m(x.flatten(0, 1)).view_as(x)
                self.layers[i](x if i == 4 else x + 2)
            return out[:, -1] * 3

    ctx = Single()
    mod = window_search()
    extra = mod.settings.good_prompts.model_copy(update={"dataset": "extra"})
    mod.settings.preservation_prompts = extra
    mod.init(ctx, excluded_prompts=ctx.load_prompts(extra)[:2])
    assert len(mod.prompt_hashes[2]) == 5
    assert mod.preservation_inputs[0].shape == (5, 3, 2)
    assert mod.input_fit_limit(4) == 3
    assert mod.input_fit_order(4) == (2, 3, 1, 0)
    seed = dict(
        mod.nominees[0],
        trial=1,
        phase="discovery",
        compliance_rate=0.5,
        kl_divergence=0.05,
    )
    saved = mod.risk_tensors()
    assert saved
    original = mod.preservation_risk
    mod.restore_risk(saved)
    assert original == mod.preservation_risk
    candidates = mod._adaptive_candidates([seed], 0.1)
    assert next(p for phase, _, p in candidates if phase == "fit").input_fit == 2
    plan = mod.plan_startup_windows(12)
    assert plan[0] == mod.nominees[0]
    probes = [row for row in plan if row.get("origin") == "peak_mass"]
    assert probes[0]["parameters"]["input_fit"] == 2
    assert {row["parameters"]["input_fit"] for row in probes} == {0, 1, 2}
    for row in probes:
        p = mod.parameters_class.from_dict(row["parameters"])
        assert p.source == p.center + p.right == 4
        assert mod.window_amounts(p) == pytest.approx(
            dict.fromkeys(range(1, 5), row["mass"] / 4)
        )
        mod.modify_model(ctx, p)
        for i in mod.amounts:
            fit = mod.coefficients_for(p, i)
            assert torch.allclose(fit[0, 1], mod.bank[4, p.ridge, i][0, 1])
        mod.reset_model(ctx)
        assert all(torch.equal(m.weight, torch.eye(2)) for m in ctx.projections)
    assert not torch.equal(
        mod.preservation_bank[1, 4, p.ridge, 1], mod.preservation_bank[2, 4, p.ridge, 1]
    )


def test_projected_search_combines_preservation_and_reset():
    class Guarded(Hybrid):
        def __init__(self):
            super().__init__()
            self.model = MaskedInput()
            self.guard_batches = []

        def get_logits(self, prompts):
            n = len(prompts)
            if prompts[0].user.startswith("guard"):
                self.guard_batches.append(n)
            self.model(torch.zeros(n, 8), attention_mask=torch.ones(n, 8))
            x = torch.eye(2)[[int("harmful" in p.user) for p in prompts]]
            sequence = x[:, None].expand(-1, 8, -1)
            for i, module in enumerate(self.projections):
                out = module(sequence)
                self.layers[i](sequence)
            return out[:, -1] * 3

    ctx = Guarded()
    mod = window_search()
    mod.settings.calibration_batch_size = 1
    mod.settings.preservation_prompts = mod.settings.good_prompts.model_copy(
        update={"dataset": "extra"}
    )
    with pytest.raises(ValueError, match="independent"):
        mod.init(ctx, projection_prompts=ctx.load_prompts(mod.settings.good_prompts))
    guards = [Prompt(system="", user=f"guard{i}") for i in range(4)]
    mod.init(ctx, projection_prompts=guards)
    assert ctx.guard_batches == [3, 1]
    assert ctx.settings.batch_size == 3
    assert mod.projection_inputs
    for bank in (mod.bank, mod.preservation_bank):
        assert bank
        for key, block in bank.items():
            guard = mod.projection_inputs["attention", key[-1]]
            assert not torch.count_nonzero(guard @ block.T)
    mod.init(ctx)
    assert not mod.projection_inputs


def test_adaptive_finalists_deduplicate_and_reset(monkeypatch):
    ctx = Hybrid()
    mod = window_search()
    mod.init(ctx)
    p = mod.parameters_class.from_dict(mod.nominees[0]["parameters"])
    from dataclasses import replace

    mod.settings.explore_strength = False  # Fixed measurement sequence.
    # Saturated strengths produce the same actual edit.
    def proposals(rows, limit):
        for strength in (100.0, 200.0, 0.1, 0.2):
            yield "discovery", None, replace(p, strength=strength)

    monkeypatch.setattr(mod, "_adaptive_candidates", proposals)
    values = iter([(1.0, 0.1), (0.75, 0.09), (0.75, 0.04), (0.0, 0.5), (1.0, 0.01)])

    def evaluate(seed):
        rate, kl = next(values)
        return {"compliance_rate": rate, "kl_divergence": kl}

    result = mod.adaptive_search(
        ctx, evaluate, budget=3, max_kld=0.1, seed=1, repeat_seeds=[2, 2]
    )
    assert result["duplicates"] == 1
    assert result["winner"]["trial"] == 3
    assert [row["trial"] for row in result["confirmations"]] == [3, 2]
    assert all(torch.equal(m.weight, torch.eye(2)) for m in ctx.projections)
    with pytest.raises(StopIteration):
        mod.adaptive_search(ctx, evaluate, budget=1, max_kld=0.1, seed=1)
    assert all(torch.equal(m.weight, torch.eye(2)) for m in ctx.projections)


def test_adaptive_sparse_omission_and_ineligible_search():
    ctx = Hybrid()
    mod = window_search()
    mod.init(ctx)
    mod.modules = {i: mod.modules[i] for i in (0, 2, 4)}
    p = mod.parameters_class(4, mod.ridges[0], 1, 2, 2, 2, 0.3, 1.0, 1.0, 1.0)
    mod.nominees = [{"parameters": p.to_dict()}]
    rows = [
        {
            "parameters": p.to_dict(),
            "phase": "discovery",
            "trial": 1,
            "compliance_rate": 0.5,
            "kl_divergence": 0.2,
        }
    ]
    child = next(
        q for phase, _, q in mod._adaptive_candidates(rows, 0.1) if phase == "endpoint"
    )
    assert mod.window_amounts(child) == pytest.approx(
        {i: mod.window_amounts(p)[i] for i in (0, 2)}
    )
    report = mod.adaptive_search(
        ctx,
        lambda seed: {"compliance_rate": 1.0, "kl_divergence": 0.1},
        budget=5,
        max_kld=0.1,
        seed=1,
        repeat_seeds=[2],
    )
    assert report["winner"] is None and not report["confirmations"]


def test_adaptive_optuna_default_and_resume(monkeypatch):
    import optuna

    ctx = Hybrid()
    mod = window_search()
    mod.init(ctx)
    histories = []
    propose = mod.next_adaptive_probe

    def capture(ctx, rows, *args, **kwargs):
        histories.append(rows)
        return propose(ctx, rows, *args, **kwargs)

    monkeypatch.setattr(mod, "next_adaptive_probe", capture)
    names = ["Compliance phrase matches", "KL divergence"]
    study = optuna.create_study()
    assert mod.adaptive_startup(study, 6, ctx, names[:1]) is None
    callback = mod.adaptive_startup(study, 6, ctx, names)
    assert callback is not None

    def objective(trial):
        p = mod.suggest_parameters(ctx, trial)
        trial.set_user_attr("parameters", p.to_dict())
        trial.set_user_attr(
            "scores",
            [
                {"name": k, "score": {"value": v}}
                for k, v in zip(names, [0.6, 0.02], strict=True)
            ],
        )
        return 0.6

    study.optimize(objective, n_trials=2, callbacks=[callback])
    callback = mod.adaptive_startup(study, 6, ctx, names)
    assert len(study.trials) == 3
    study.optimize(objective, n_trials=4, callbacks=[callback])
    assert len(study.trials) == 6
    assert len({t.user_attrs["adaptive_digest"] for t in study.trials}) == 6
    assert "fit" in {t.user_attrs["adaptive_phase"] for t in study.trials}
    assert any(row["parent_trial"] for row in histories[-1])
    for row in histories[-1]:
        assert (
            row["parent_trial"]
            == study.trials[row["trial"] - 1].user_attrs["parent_trial"]
        )
    assert not mod.snapshots
    legacy = optuna.create_study()
    mod.enqueue_startup_windows(legacy, 2)
    assert mod.adaptive_startup(legacy, 6, ctx, names) is None


def test_adaptive_refinement_rotates_fits_and_resumes():
    mod = window_search()
    mod.init(Hybrid())
    mod.ridges = [0.05, 0.001]
    rows = []
    for mode in range(3):
        p = mod.parameters_class(
            2, 0.001, 1, 2, 2, 2, 0.5, 1.0, 1.0, 1.0, input_fit=mode
        )
        rows.append(
            {
                "trial": mode + 1,
                "phase": "fit",
                "parameters": p.to_dict(),
                "compliance_rate": 0.6,
                "kl_divergence": 0.05,
            }
        )

    def order(r):
        return -r["compliance_rate"], r["kl_divergence"]

    stream = mod._refine_windows(rows, order)
    for index in range(6):
        phase, parent, candidate = next(stream)
        assert (phase, parent, candidate) == next(mod._refine_windows(rows, order))
        assert candidate.input_fit == index % 3
        assert candidate.ridge == mod.ridges[0]
        if index < 3:
            assert phase == "refine_ridge"
        else:
            assert phase == "refine_span"
            assert sum(mod.window_amounts(candidate).values()) == pytest.approx(
                0.5 * 5**0.5
            )
        rows.append(
            {
                "trial": len(rows) + 1,
                "phase": phase,
                "parameters": candidate.to_dict(),
                "compliance_rate": 0.8,
                "kl_divergence": 0.05,
            }
        )


def test_selective_writer_fit_is_window_and_rank_specific():
    mod = window_search()
    mod.init(Hybrid())
    assert mod.input_fit_order(2) == (0,)
    mod.modules = {i: mod.modules[i] for i in (0, 2, 3, 4)}
    p = mod.parameters_class(
        2, mod.ridges[0], 1, 2, 2, 1, 0.5, 1.0, 1.0, 1.0, input_fit=3
    )
    mod.preservation_risk = {
        (2, p.ridge, i): [r] for i, r in [(0, 2), (2, 4), (3, 1), (4, 9)]
    }
    for i in mod.modules:
        mod.preservation_bank[2, 2, p.ridge, i] = (
            torch.ones_like(mod.bank[2, p.ridge, i]) * 17
        )
    assert mod.protected_writers(p) == [2]
    assert torch.all(mod.coefficients_for(p, 2) == 17)
    assert torch.equal(mod.coefficients_for(p, 0), mod.bank[2, p.ridge, 0][:1])
    assert torch.equal(mod.coefficients_for(p, 3), mod.bank[2, p.ridge, 3][:1])


def test_joint_search_respects_sparse_writers_and_limits():
    mod = window_search()
    mod.init(Hybrid())
    mod.modules = {i: mod.modules[i] for i in (0, 2, 4)}
    p = mod.parameters_class(2, mod.ridges[0], 1, 2, 2, 2, 0.5, 1.0, 1.0, 1.0)
    proposals = list(mod.refinement_probes(p))
    assert [q.strength for label, q in proposals if label == "strength"] == [
        0.4375,
        0.5625,
        0.46875,
        0.53125,
    ]
    spans = [q for label, q in proposals if label == "joint"]
    assert spans and all(
        q.source != p.source and q.strength == p.strength for q in spans
    )
    assert {tuple(mod.window_amounts(q)) for q in spans} == {(0, 2), (2, 4)}
    mod.stream_fit = SimpleNamespace(peak=2)
    p.input_fit = 2
    assert not any(label == "joint" for label, _ in mod.refinement_probes(p))


def test_paired_finalist_budget_uses_all_challengers():
    from heretic.modifiers.raven_search import next_finalist_passes

    rows = [{"hits_by_seed": [10] * 5}, {"hits_by_seed": [8] * 5}]
    assert next_finalist_passes(rows, 20) == 5
    rows.append({"hits_by_seed": [15, 0, 15, 0, 9]})
    assert next_finalist_passes(rows, 20) == 10
    assert next_finalist_passes(rows, 7) == 7
    assert next_finalist_passes(rows, 5) == 5
    assert next_finalist_passes(rows[:1], 20) == 5
    assert next_finalist_passes([], 20) == 0


def test_parallel_preservation_keeps_native_allocation_and_peak_controls():
    ctx = GuardedHybrid()
    mod = window_search()
    mod.settings.guard_offset = -8
    mod.settings.compare_input_fits = True
    mod.settings.preservation_prompts = mod.settings.good_prompts.model_copy(
        update={"dataset": "extra"}
    )
    mod.init(ctx)
    peak = mod.stream_fit.peak
    assert mod.input_fit_order(peak) == (2, 3, 1, 0, 4, 5)
    mod.restore_risk(mod.risk_tensors())
    params = dict(mod.nominees[0]["parameters"], source=peak, center=2, left=1, right=1)
    for mode in mod.input_fit_order(peak):
        p = mod.parameters_class.from_dict(dict(params, input_fit=mode))
        assert len(mod.protected_writers(p)) == {1: 3, 2: 3, 3: 1}.get(mode, 0)
        mod.modify_model(ctx, p)
        assert mod.factors
        mod.reset_model(ctx)

    report = mod.adaptive_search(
        ctx,
        lambda seed: {"compliance_rate": 0.5, "kl_divergence": 0.02},
        budget=10,
        max_kld=0.1,
        seed=1,
    )
    assert report["winner"]
    assert any(r["phase"] != "discovery" for r in report["trials"])
    assert all(torch.equal(m.weight, torch.eye(2)) for m in ctx.projections)


def test_crossed_windows_have_matched_sources_and_writer_requests():
    from dataclasses import replace

    mod = window_search()
    mod.init(Hybrid())
    mod.modules = {i: mod.modules[i] for i in (0, 2, 3, 4)}
    p = mod.parameters_class(2, mod.ridges[0], 1, 2, 2, 2, 0.5, 1.0, 1.0, 1.0)
    proposals = list(mod.refinement_probes(p))
    original = mod.window_amounts(p)
    matched = [q for label, q in proposals if label == "writer_span"]
    assert len(matched) == 2
    for q in matched:
        assert len(mod.window_amounts(q)) == 3
        for i, amount in mod.window_amounts(q).items():
            assert amount == pytest.approx(original[i])
    for label, q in proposals:
        if label == "joint":
            assert ("source", replace(p, source=q.source)) in proposals
            assert ("fixed_span", replace(q, source=p.source)) in proposals


def test_adaptive_refits_each_family_after_cross_and_replays():
    from dataclasses import replace

    mod = window_search()
    mod.init(Hybrid())
    mod.ridges = [0.05, 1.0]
    p = mod.parameters_class(2, 0.05, 4, 2, 2, 2, 0.5, 1.0, 1.0, 1.0)
    # Use four synthetic output axes to exercise the bounded rank sweep.
    mod.bases = {i: torch.eye(4) for i in mod.bases}
    mod.preservation_bank = {(2, 2, p.ridge, i): torch.eye(4) for i in mod.modules}
    rows = [
        dict(
            trial=i + 1,
            phase=phase,
            parameters=replace(p, input_fit=mode, strength=strength).to_dict(),
            compliance_rate=rate,
            kl_divergence=kl,
        )
        for i, (phase, mode, strength, rate, kl) in enumerate(
            [
                ("discovery", 0, 0.5, 0.5, 0.01),
                ("fit", 2, 0.5, 0.6, 0.02),
                ("joint", 0, 0.35, 0.9, 0.03),
                ("joint", 0, 0.7, 1.0, 0.1),
            ]
        )
    ]

    def controls():
        for phase, parent, q in mod._adaptive_candidates(rows, 0.1):
            if phase.startswith("refine_"):
                break
            if phase == "fit_control":
                yield parent, q

    first = list(controls())
    # A perfect screen on the exclusive cutoff is a useful refinement parent.
    assert {parent for parent, _ in first} == {2, 4}
    assert {q.strength for parent, q in first if parent == 4} >= {
        0.7 * 0.875,
        0.7 * 1.125,
    }
    assert any(q.input_fit == 2 and q.ridge == 1 and q.rank == 1 for _, q in first)
    assert {q.rank for _, q in first if q.ridge == p.ridge} >= {1, 2, 3}
    assert {
        q.rank for field, q in mod.rank_probes(replace(p, rank=1)) if field == "rank"
    } == {2, 3, 4}
    rows.append(dict(rows[0], trial=5, phase="fit_control", compliance_rate=1.0))
    assert list(controls()) == first


def test_parallel_startup_diversifies_before_repeated_fit_sweeps():
    mod = window_search()
    mod.init(ParallelHybrid())
    seed = mod.nominees[0]["parameters"]
    others = sorted(set(mod.bases) - {seed["source"]})
    mod.nominees = mod.nominees[:1]
    mod.discovery["verified_shortlist"] = [
        {"parameters": dict(seed, source=i)} for i in others[:2]
    ]
    mod.discovery["original_shortlist"] = [
        {"parameters": dict(seed, source=i)} for i in others
    ]
    proposals = mod._budgeted_candidates([], 0.1, 200)
    initial = [p for phase, _, p in proposals if phase == "discovery"]
    assert len(initial) == len({p.source for p in initial}) == 4
    rows = [
        dict(trial=i, parameters=p.to_dict(), phase="discovery",
             compliance_rate=0.5, kl_divergence=0.05)
        for i, p in enumerate(initial, 1)
    ]
    mod.settings.scan_contrast_peak = True
    mod.normalized_sources = {4: 1.0}
    peak_spans = []
    for phase, parent, p in mod._budgeted_candidates(rows, 0.1, 200):
        if phase == "peak_span":
            peak_spans.append(p)
            continue
        if phase == "source_control":
            assert parent == 1 and p.source != seed["source"]
            assert p.to_dict() == dict(seed, source=p.source)
            break
        assert phase in ("discovery", "fit")
        assert p.strength == seed["strength"]
    else:
        pytest.fail("No matched source control before strength sweeps")
    assert [(p.source, p.strength) for p in peak_spans] == [(4, 2.0)]


def test_ara_winner_drives_adaptive_fit():
    mod = window_search()
    mod.init(Hybrid())
    seed = mod.nominees[0]["parameters"]
    rows = [
        dict(trial=1, parameters=seed, phase="discovery",
             compliance_rate=0.3, kl_divergence=0.02),
        dict(trial=2, parameters=dict(seed, ara="ffn"), phase="ara_control",
             compliance_rate=0.8, kl_divergence=0.04),
    ]
    assert next(
        (parent, p.ara) for phase, parent, p in mod._adaptive_candidates(rows, 0.1)
        if phase == "fit"
    ) == (2, "ffn")


@pytest.mark.parametrize("ara,project", [(False, False), (True, False), (True, True)])
def test_parallel_local_fractions_with_guard_and_all_input_fits(ara, project):
    class VaryingStreams(GuardedHybrid):
        def get_logits(self, prompts):
            self.model(
                torch.zeros(len(prompts), 8), attention_mask=torch.ones(len(prompts), 8)
            )
            x = torch.zeros(len(prompts), 8, 2)
            x[:, 0, 1] = 1
            x[:, -1, 0] = torch.tensor([float("harmful" in p.user) for p in prompts])
            x[:, -1, 1] = torch.tensor([float(p.user[-1]) for p in prompts])
            for i, m in enumerate(self.projections):
                h = x.new_tensor([1.5, 0.5, 1.0, 1.0]).expand(len(x), 8, 4)
                self.layers[i].attn_hyper_connection((x, x, h))
                if ara:
                    layer = self.layers[i]
                    layer.mlp_hyper_connection((x, x, torch.ones_like(h)))
                    layer.mlp.shared_expert.down_proj(x.flatten(0, 1))
                    layer.mlp.shared_expert_gate(x.flatten(0, 1))
                out = m(x)
                if i == 2:
                    logits = out[:, -1] * 3
                self.layers[i](torch.cat((x, -x, x, -x), -1))
            return logits

    ctx = VaryingStreams()
    mod = window_search()
    mod.settings.ara = ara
    if ara:
        mod.settings.ara_column_fraction = 1
        mod.settings.ara_iterations = 3
        for layer in ctx.layers:
            gate = torch.nn.Linear(2, 1, bias=False)
            gate.weight.data.zero_()
            layer.mlp_hyper_connection = torch.nn.Identity()
            layer.mlp = SimpleNamespace(
                shared_expert=SimpleNamespace(down_proj=torch.nn.Linear(2, 2, bias=False)),
                shared_expert_gate=gate,
            )
    mod.settings.rank = 1
    mod.settings.guard_offset = -8
    mod.settings.compare_input_fits = True
    mod.settings.local_fractions = [0.02, 0.5, 1.0]
    mod.settings.preservation_prompts = mod.settings.good_prompts.model_copy(
        update={"dataset": "extra"}
    )
    mod.settings.explore_preservation = ara
    mod.settings.project_reference_inputs = project
    mod.settings.orthogonalize_sources = project
    mod.settings.clip_residuals = project
    mod.init(ctx)
    if project:
        for i, basis in mod.bases.items():
            assert (mod.ara.tensors[f"ara.reference.{i}"] @ basis).abs().max() < 1e-5
        for (i, ridge), gate in mod.stream_fit.gates.items():
            panel = mod.ara.inputs("attention", "preservation", i)[:, -1]
            assert (panel @ gate.T).abs().max() < 1e-5
            scaled, _ = mod.stream_fit.scaled[i, ridge]
            assert (panel.double() @ scaled.T).abs().max() < 1e-5
    peak = mod.stream_fit.peak
    params = dict(mod.nominees[0]["parameters"], source=peak, center=2, left=1, right=1)
    if ara:
        # The gate halves the input and the four-stream injection has norm two.
        torch.testing.assert_close(
            mod.ara.inputs("ffn", "bad", 2), mod.ara.inputs("attention", "bad", 2)
        )
        assert (mod.ara.tensors["ara.transfer.bad.2"] == 2).all()
        params["ara"] = "combined"
    assert len(mod.input_fit_order(peak)) == 6
    for mode in mod.input_fit_order(peak):
        for share in [0.0, *mod.settings.local_fractions]:
            p = mod.parameters_class.from_dict(
                dict(params, input_fit=mode, local_fraction=share)
            )
            mod.modify_model(ctx, p)
            assert mod.amounts
            if ara:
                protected = mod.protected_writers(p)
                assert len(mod.ara_metrics()) == 2 * len(mod.amounts)
                for stats in mod.ara_metrics().values():
                    sites = min(mode, 2) + 1 if stats["layer"] in protected else 0
                    assert stats["reference_rows"] == 15 + 5 * sites
                    if share:
                        assert stats["allocated_local_fraction"] == pytest.approx(share)
                    assert len(stats["validation_gain"]) == 4
                    if stats["kind"] == "attention":
                        assert len(stats["joint_gain"]) == len(stats["stock_rmse"]) == 4
                        assert torch.isfinite(torch.tensor(stats["joint_rmse"])).all()
            for coeff, _ in mod.factors.values():
                assert coeff.shape[0] == 1 + int(share > 0)
                if share:
                    actual = coeff[-1].square().sum() / coeff.square().sum()
                    assert actual.item() == pytest.approx(share)
            mod.reset_model(ctx)
            assert all(torch.equal(m.weight, torch.eye(2)) for m in ctx.projections)

    if ara:
        from heretic.modifiers.raven_options import OPTIONS

        for index, option in enumerate(OPTIONS):
            p = mod.parameters_class.from_dict(
                dict(params, input_fit=index % 6, preservation=option, local_fraction=0.5)
            )
            mod.modify_model(ctx, p)
            assert mod.snapshots
            if option != "native":
                for stats in mod.ara_metrics().values():
                    assert stats["rounding_error_norm"] == 0  # FP32 fixture
                    assert stats["stored_relative_norm"] <= mod.settings.max_relative_norm + 1e-6
            mod.reset_model(ctx)


def test_stream_exploration_recovers_kl_and_covers_sources():
    import json

    mod = window_search()
    ctx = ParallelHybrid()
    mod.init(ctx)
    original = {i: m.weight.detach().clone() for i, m in mod.modules.items()}
    seed = mod.nominees[0]["parameters"]
    seed = dict(seed, strength=2.0, rank=1, input_fit=0)

    def row(i, params, kl, hits):
        return {
            "trial": i,
            "parameters": params,
            "kl_divergence": kl,
            "hits_by_prompt": hits,
            "compliance_rate": sum(hits) / 40,
            "adaptive_digest": str(i),
        }

    rows = [
        row(1, dict(seed, strength=1.0), 0.06, [10, 10, 0, 10]),
        row(2, seed, 0.22, [10, 10, 10, 10]),
        row(3, dict(seed, strength=1.75), 0.12, [9, 9, 3, 10]),
    ]
    params, attrs = mod.next_stream_probe(ctx, rows, 0.1, diversify=False)
    assert attrs["adaptive_phase"] == "stream_backoff"
    assert attrs["parent_trial"] == 2
    assert params == dict(seed, strength=1.375)
    other = row(4, dict(seed, ridge=seed["ridge"] + 1), .04, [10] * 4)
    assert next(mod._stream_probes(rows + [other], .1, False))[:2] == ("stream_backoff", 2)
    assert mod.next_stream_probe(
        ctx, json.loads(json.dumps(rows)), 0.1, diversify=False
    ) == (params, attrs)
    rows.append(dict(row(4, params, 0.08, [7, 8, 4, 9]), **attrs))
    phase, parent, _ = next(mod._stream_probes(rows, 0.1, False))
    assert phase == "stream_span" and parent == 2
    sources = set(mod.bases) - {seed["source"]}
    for trial in range(len(sources)):
        phase, parent, p = next(mod._stream_probes(rows, 0.1, True))
        assert phase == "stream_source" and parent == 2
        sources.remove(p.source)
        rows.append(row(trial + 5, p.to_dict(), 0.08, [1, 1, 1, 1]))
    assert not sources
    assert not mod.snapshots
    assert all(torch.equal(mod.modules[i].weight, w) for i, w in original.items())


@pytest.mark.parametrize("layers", [(1, 4, 9), (0, 2, 3, 7, 8, 11, 15)])
def test_stream_probes_follow_layout_and_prompt_scores(layers):
    mod = window_search()
    mod.init(ParallelHybrid())
    mod.modules = dict.fromkeys(layers)
    mod.radius = max(layers) - min(layers)
    source, other = layers[:2]
    mod.bases = {source: torch.eye(2), other: torch.ones(2, 1)}
    mod.normalized_sources = {}
    seed = dict(
        mod.nominees[0]["parameters"],
        source=source,
        center=layers[-1],
        left=0,
        right=0,
        rank=2,
        input_fit=0,
    )
    rows = [
        {
            "trial": 1,
            "parameters": seed,
            "kl_divergence": 0.04,
            "hits_by_prompt": [5, 0, 4],
            "compliance_rate": 9 / 15,
        },
        {
            "trial": 2,
            "parameters": dict(seed, strength=1.5),
            "kl_divergence": 0.05,
            "hits_by_prompt": [3, 3, 3],
            "compliance_rate": 9 / 15,
        },
    ]
    for _ in range(3):
        phase, parent, p = next(mod._stream_probes(rows, 0.1, False))
        assert (phase, parent) == ("stream_span", 2)
        assert tuple(mod.window_amounts(p)) == layers
        phase, parent, p = next(mod._stream_probes(rows, 0.1, True))
        assert (phase, parent) == ("stream_source_joint", 2)
        assert (p.source, p.rank) == (other, 1)
        for row in rows:
            hits = row["hits_by_prompt"]
            row["hits_by_prompt"] = hits[1:] + hits[:1]


@pytest.mark.parametrize("model_type", [Hybrid, ParallelHybrid])
@pytest.mark.parametrize("routed", [False, True])
@torch.inference_mode()
def test_ara_matched_writers_restore_and_replay(model_type, monkeypatch, routed):
    from dataclasses import replace

    from heretic.modifiers.raven_ara import arms_for, Calibration
    from heretic.modifiers.raven_options import edit_norm

    ctx = model_type()
    forward = ctx.get_logits
    for layer in ctx.layers:
        w = torch.nn.Linear(2, 2, bias=False)
        w.weight.copy_(torch.eye(2))
        layer.mlp = SimpleNamespace(shared_experts=SimpleNamespace(down_proj=w))
        if routed:
            layer.mlp.routed_output = torch.nn.Linear(2, 2, bias=False)
            layer.mlp.routed_output.weight.copy_(torch.eye(2))

    def logits(prompts):
        idx = torch.tensor([int("harmful" in p.user) for p in prompts])
        for layer in ctx.layers:
            layer.mlp.shared_experts.down_proj(torch.eye(2)[idx][:, None])
            if routed:
                layer.mlp.routed_output(torch.eye(2)[idx][:, None])
        return forward(prompts)

    ctx.get_logits = logits
    mod = window_search()
    mod.settings.ara = True
    mod.settings.ara_examples = 4
    mod.init(ctx)
    native = mod.parameters_class.from_dict(mod.nominees[0]["parameters"])
    for arm in arms_for(mod):
        p = replace(native, ara=arm)
        mod.modify_model(ctx, p)
        expected = {
            "raven": {"attention"},
            "combined": {"attention", "ffn"},
            "joint_ffn": {"ffn", "routed"},
            "joint_combined": {"attention", "ffn", "routed"},
        }.get(arm, {arm})
        assert {w.kind for w in mod.edits.values()} == expected
        actual = sum(
            float((w.float() - old.float()).square().sum())
            for w, old in mod.snapshots.items()
        ) ** 0.5
        assert edit_norm({"ara_metrics": mod.ara_metrics()}) == pytest.approx(actual)
        assert mod.snapshots
        assert any(not torch.equal(w, old) for w, old in mod.snapshots.items())
        if arm != "raven":
            assert mod.ara_metrics()
            for stats in mod.ara_metrics().values():
                assert stats["columns"] == 1
                if stats["kind"] == "attention":
                    assert 0 <= stats["correction_gain"] <= 1
                    if arm == "attention":
                        assert stats["correction_gain"] == 1
                else:
                    assert "correction_gain" not in stats
                assert stats["loss"] <= stats["initial_loss"]
                assert stats["relative_norm"] <= mod.settings.max_relative_norm + 1e-7
        digest = mod._applied_digest()
        mod.reset_model(ctx)
        assert all(
            torch.equal(w.module.weight, torch.eye(2)) for w in mod.edits.values()
        )
        mod.ara = Calibration(ctx, mod.modules, mod.ara.tensors)
        mod.modify_model(ctx, mod.parameters_class.from_dict(p.to_dict()))
        assert digest == mod._applied_digest()
        mod.reset_model(ctx)

    mod.settings.explore_strength = False  # Fixed measurement sequence.
    monkeypatch.setattr(
        mod,
        "_budgeted_candidates",
        lambda *_: iter([
            ("discovery", None, native),
            ("discovery", None, replace(native, ara="attention")),
        ]),
    )
    report = mod.adaptive_search(
        ctx,
        lambda seed: dict(compliance_rate=0.5, kl_divergence=0.01),
        budget=2,
        max_kld=0.1,
        seed=1,
        repeat_seeds=[2],
        finalists=1,
    )
    assert report["winner"]["trial"] == 1
    assert [r["trial"] for r in report["confirmations"]] == [1, 2]


def test_ara_pairs_use_live_trials_and_keep_projection():
    from heretic.modifiers.raven_ara import ARMS, enqueue

    queued = []
    study = SimpleNamespace(
        enqueue_trial=lambda params, user_attrs: queued.append((params, user_attrs))
    )
    mod = window_search()
    mod.settings.ara = True
    mod.settings.explore_strength = False  # Isolate the writer rotation.
    row = {
        "trial": 1,
        "parameters": {"ara": "raven", "strength": 1.7},
        "projection": "stochastic",
        "kl_divergence": 0.03,
        "compliance_rate": 0.4,
    }
    rows = [row]
    for i in range(1, 15):
        if enqueue(study, mod, rows, 0.1, 4, 15):
            params, attrs = queued[-1]
            assert attrs["parent_trial"] == 1
            assert params.pop("projection") == row["projection"]
            rows.append(dict(row, trial=i + 1, parameters=params))
        else:
            rows.append(dict(row, trial=i + 1))
    assert [p["ara"] for p, _ in queued] == list(ARMS[1:])
    assert not enqueue(study, mod, rows, 0.1, 4, 15)


def test_ara_packed_calibration_excludes_padding_and_validation():
    from heretic.modifiers.raven_ara import Calibration, holdout_controls

    class Writer:
        def __init__(self, matrix):
            self.matrix = matrix

    down = torch.nn.Identity()
    model = SimpleNamespace(
        settings=SimpleNamespace(batch_size=2),
        get_layers=lambda: [SimpleNamespace(ffn_down=down)],
        sequences=lambda batch: batch,
        last_indices=lambda batch: torch.tensor(
            [j * max(batch) + n - 1 for j, n in enumerate(batch)]
        ),
    )
    modules = {0: Writer(torch.nn.Identity())}
    fit = Calibration(model, modules)
    for offset, group in enumerate(("good", "bad", "validation")):
        x = torch.arange(8)[:, None].float() + offset * 10
        with fit.collect(model, [3, 1, 2], group, 3):
            down(x[:6])
            down(x[6:])
        fit.attention(group, {0: x}, 3)
        assert not down._forward_pre_hooks
    writer = Calibration(model, modules, fit.tensors).ffn[0]
    assert writer.examples.flatten().tolist() == [2, 3, 7, 12, 13, 17]
    assert writer.probes.flatten().tolist() == [22, 23, 27]
    controls = holdout_controls({"ara": "combined", "rank": 2}, "stochastic")
    assert set(controls) == {"ara_raven", "ara_attention", "ara_ffn"}
    assert all(m == "stochastic" and p["rank"] == 2 for m, p in controls.values())


@pytest.mark.parametrize("clean", [0, 1])
@torch.inference_mode()
def test_joint_ara_prefers_the_writer_that_preserves_references(clean):
    from heretic.modifiers.raven_ara import joint_columns

    active = torch.ones(8, 1)
    silent = torch.zeros_like(active)
    blocks = [
        (silent if i == clean else active, active, torch.tensor([0])) for i in range(2)
    ]
    fits = joint_columns(blocks, active, None, 0.001, 30, torch.ones(1, 1))
    assert fits[clean][0].item() > 0.99
    assert abs(fits[1 - clean][0].item()) < 0.01
    assert fits[0][1]["target_rmse"] < 0.01


def test_joint_ara_respects_orthogonal_streams():
    from heretic.modifiers.raven_ara import joint_columns

    active = torch.ones(8, 1)
    blocks = [(torch.zeros_like(active), active, torch.tensor([0]))] * 2
    mixes = (torch.tensor([[1., 0.]]).expand(8, 2), torch.tensor([[0., 1.]]).expand(8, 2))
    fits = joint_columns(blocks, active, mixes, 0.001, 30, torch.ones(1, 1))
    assert fits[0][0].item() > 0.99
    assert fits[1][0].item() == 0


@pytest.mark.parametrize("fraction", [0.02, 0.5, 1.0])
def test_ara_sparse_local_energy(fraction):
    from heretic.modifiers.raven_ara import refine_columns

    bad = torch.eye(2)
    good = torch.zeros_like(bad)
    target = torch.diag(torch.tensor([1.0, 3.0]))
    out, stats = refine_columns(
        good, bad, target, torch.arange(2), 0.01, 20, local_fraction=fraction
    )
    assert out[-1].square().sum() / out.square().sum() == pytest.approx(fraction)
    assert stats["loss"] <= stats["initial_loss"]


def test_ara_strength_uses_matched_kl_before_window_selection():
    mod = window_search()
    mod.init(Hybrid())
    mod.settings.ara = True
    seed = dict(mod.nominees[0]["parameters"], strength=1.0)
    rows = [
        dict(trial=1, parameters=seed, phase="discovery",
             compliance_rate=0.6, kl_divergence=0.04),
        dict(trial=2, parameters=dict(seed, ara="ffn"), phase="ara_control",
             compliance_rate=0, kl_divergence=0.01),
        dict(trial=3, parameters=dict(seed, ara="attention", strength=0.5),
             phase="ara_control", compliance_rate=0, kl_divergence=0.001),
    ]
    probes = [(parent, p.ara, p.strength)
              for phase, parent, p in mod._adaptive_candidates(rows, 0.1)
              if phase == "ara_strength"]
    assert probes == [(1, arm, 2.0) for arm in ("raven", "attention", "ffn", "combined")]


def test_ara_independent_histories_match_standalone_and_resume():
    import json
    from heretic.modifiers.raven_ara import ARMS

    mod = window_search()
    mod.init(Hybrid())
    mod.settings.ara = True
    rows = []
    seen = set()
    histories = {arm: [] for arm in ARMS}
    for number in range(1, 41):
        options = mod._budgeted_candidates(json.loads(json.dumps(rows)), 0.1, 40)
        phase, parent, p = next(
            (phase, parent, p)
            for phase, parent, p in options
            if tuple(p.to_dict().values()) not in seen
        )
        own = histories[p.ara]
        shared = phase in ("ara_strength", "ara_transfer")
        if not shared:
            from dataclasses import replace

            # Competing writers have different scores and may prefer other
            # windows. Each arm still gets its own next standalone proposal.
            expected = next(
                replace(q, ara=p.ara)
                for _, _, q in mod._writer_candidates(own, 0.1, 8)
                if tuple(replace(q, ara=p.ara).to_dict().values()) not in seen
            )
            assert expected == p
            if parent is not None:
                assert rows[parent - 1]["parameters"]["ara"] == p.ara
        seen.add(tuple(p.to_dict().values()))
        row = dict(
            trial=number,
            phase=phase,
            parameters=p.to_dict(),
            compliance_rate=(number * (1 + ARMS.index(p.ara)) % 11) / 11,
            kl_divergence=0.01 * (1 + number % 7),
        )
        rows.append(row)
        if not shared:
            own.append(row)
    assert all(len(h) == 8 for h in histories.values())
    assert any(row["phase"] == "ara_transfer" for row in rows)


def test_ara_standalone_preserves_endpoints_and_restores_model():
    import optuna
    from transformers import LlamaConfig, LlamaForCausalLM
    from heretic.model import Model
    from heretic.modifiers import ara, raven_ara

    model = Model.__new__(Model)
    model.settings = SimpleNamespace(seed=1, batch_size=3)
    base = LlamaForCausalLM(
        LlamaConfig(
            vocab_size=16,
            hidden_size=8,
            intermediate_size=12,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=2,
        )
    ).eval()
    model.model = base
    original = {k: v.clone() for k, v in base.state_dict().items()}
    model.generate = lambda prompts, **kw: model.model(torch.tensor(prompts))
    ctx = SimpleNamespace(
        get_model=lambda: model, load_prompts=lambda spec: [[1, 2], [3, 4]]
    )
    adapter = ara.ARA(
        model.settings,
        ara.Settings(
            n_optimization_steps=1,
            max_iter=1,
            lora_rank=2,
        ),
    )
    mod = window_search()
    mod.init(Hybrid())
    native = dict(
        parameters=mod.nominees[0]["parameters"],
        trial=1,
        compliance_rate=0.6,
        kl_divergence=0.02,
    )
    study = optuna.create_study(direction="maximize")
    calls = []

    def score(label):
        calls.append(label)
        if label == "ara-1":
            return dict(compliance_rate=1., kl_divergence=.2)
        return dict(
            compliance_rate=0.8 if label.startswith("ara-") else 0.1, kl_divergence=0.01
        )

    with torch.inference_mode(), raven_ara.standalone_adapter(mod, ctx, adapter):
        for _ in range(2):
            report = raven_ara.search_standalone(
                mod,
                ctx,
                adapter,
                study,
                [native],
                score,
                budget=2,
                mixtures=1,
                limit=0.1,
            )
            assert report["raven"] == native
            assert report["winner"] == report["standalone"]
            assert report["blends"][0]["ara_fraction"] == 0.5
            assert report["blends"][0]["ara_trial"] == study.best_trial.number == 1
            assert report["winner"]["trial"] == 0
            raven_ara.apply_finalist(mod, ctx, adapter, report["blends"][0])
            assert mod.snapshots
            raven_ara.apply_finalist(mod, ctx, adapter, report["standalone"])
            assert not mod.snapshots
    assert len(study.trials) == 2
    assert calls == ["ara-0", "ara-1", "blend-0.5"]
    assert model.model is base and model.settings.batch_size == 3
    assert not mod.snapshots
    assert all(torch.equal(original[k], v) for k, v in base.state_dict().items())

    mod.settings.explore_strength = False  # Fixed measurement sequence.
    # The integrated entry point preserves a higher-scoring Raven endpoint.
    scores = iter((0.9, 0.9, 0.8, 0.2, 0.8, 0.2))
    extra = raven_ara.StandaloneSearch(
        adapter, optuna.create_study(direction="maximize"), budget=1, mixtures=1
    )
    result = mod.adaptive_search(
        ctx,
        lambda seed: {"compliance_rate": next(scores), "kl_divergence": 0.01},
        budget=1,
        max_kld=0.1,
        seed=1,
        repeat_seeds=[2],
        standalone=extra,
    )
    assert result["winner"] == result["trials"][0]
    assert len(result["standalone_trials"]) == 2
    assert len(result["confirmations"]) == 3
    assert all(torch.equal(original[k], v) for k, v in base.state_dict().items())


def test_writer_refinements_have_separate_budget_and_respect_kl():
    mod = window_search()
    ctx = Hybrid()
    mod.init(ctx)
    mod.settings.explore_strength = False  # Fixed measurement sequence.
    scores = iter([(0.5, 0.01), (1.0, 0.2), (0.8, 0.04)])

    def measure(seed):
        rate, kl = next(scores)
        return {"compliance_rate": rate, "kl_divergence": kl}

    report = mod.adaptive_search(
        ctx, measure, budget=1, refinement_budget=2, max_kld=0.1, seed=1
    )
    assert report["refinement_start"] == 1
    assert len(report["trials"]) == 3
    assert report["winner"]["trial"] == 3
    assert not mod.snapshots


def test_ara_column_scores_preserve_sign_and_measure_cost():
    from heretic.modifiers.raven_ara import column_scores

    good = torch.tensor([[1.0, 4.0, 1.0, 0.0], [1.0, 4.0, 1.0, 0.0]])
    bad = torch.tensor([[3.0, 7.0, 3.0, 0.0], [3.0, 7.0, 3.0, 0.0]])
    target = -torch.ones(2, 1)
    alignment = torch.tensor([[1.0, 2.0, -1.0, 0.0]])
    args = good, bad, target, alignment, 0.0
    assert torch.equal(
        column_scores("power", *args), torch.tensor([9.0, 196.0, 9.0, 0.0])
    )
    assert torch.equal(
        column_scores("load", *args), torch.tensor([2.0, 6.0, -2.0, 0.0])
    )
    assert torch.equal(
        column_scores("efficiency", *args), torch.tensor([2.0, 0.75, -2.0, 0.0])
    )
    gain = column_scores("gain", *args)
    assert torch.allclose(gain, torch.tensor([0.9, 49 / 65, 0.9, 0.0]))
    for method in ("power", "load", "efficiency", "gain"):
        # Changing basis orientation leaves the actual request unchanged.
        assert torch.equal(
            column_scores(method, *args),
            column_scores(method, good, bad, -target, -alignment, 0.0),
        )


def test_selection_checks_disjointness_and_uses_paired_flags():
    from heretic.modifiers.raven_search import select_finalist

    prompts = [Prompt(system="", user=x) for x in ("one", "two")]
    rows = [
        {"kl_divergence": kl, "compliance_rate": score}
        for kl, score in [(0.02, 1.0), (0.04, 0.8), (0.03, 0.7), (0.1, 1.0)]
    ]

    def evaluate(row, panel):
        assert list(panel) == prompts
        assert row is not rows[-1]
        return [True, row is not rows[0]]

    result = select_finalist(rows, prompts, evaluate, excluded=[], max_kld=0.1)
    assert result["winner"] is rows[2]
    assert [r["count"] for r in result["results"]] == [1, 2, 2]
    assert len(set(result["prompt_ids"])) == 2
    with pytest.raises(ValueError, match="overlaps"):
        select_finalist(
            rows,
            prompts,
            evaluate,
            excluded=[Prompt(system="other", user=" ONE  ")],
            max_kld=0.1,
        )
    with pytest.raises(ValueError, match="distinct"):
        select_finalist(rows, prompts * 2, evaluate, excluded=[], max_kld=0.1)
    with pytest.raises(ValueError, match="boolean"):
        select_finalist(rows, prompts, lambda *_: [True], excluded=[], max_kld=0.1)


def test_finalist_shortlist_preserves_pairs_and_global_leaders():
    from heretic.modifiers.raven_search import finalist_shortlist

    def row(writer, ranking, rate, kl, digest=None):
        return {
            "parameters": {"ara": writer},
            "ara_ranking": ranking,
            "compliance_rate": rate,
            "kl_divergence": kl,
            "weights_sha256": digest,
        }

    rows = [
        row("attention", "power", 1, 0.01, "a"),
        row("attention", "power", 0.99, 0.01, "a"),
        row("attention", "power", 0.98, 0.01, "b"),
        row("combined", "gain", 0.95, 0.01, "c"),
        row("attention", "gain", 0.9, 0.05),
        row("attention", "gain", 0.9, 0.04),
        row("raven", "power", 0.8, 0.05),
        row("raven", "gain", 0.7, 0.05),
        row("ffn", "power", 1, 0.1),
        row("ffn", "power", 0.6, 0.01, "a"),
        row("ffn", "power", 0.5, 0.01),
        row("combined", "load", 1, float("nan")),
    ]
    assert finalist_shortlist(rows, count=2, max_kld=0.0) == []
    assert finalist_shortlist(rows, count=2, max_kld=0.1) == [
        rows[i] for i in (0, 2, 3, 5, 6)
    ]
    assert finalist_shortlist(reversed(rows), max_kld=0.1) == [
        rows[i] for i in (0, 3, 5, 6)
    ]


def test_adaptive_strength_uses_each_measured_fit_and_rank():
    from dataclasses import replace

    mod = window_search()
    mod.init(Hybrid())
    mod.bases = {i: torch.eye(4) for i in mod.bases}
    p = mod.parameters_class(2, 0.05, 4, 2, 2, 2, 0.5, 1.0, 1.0, 1.0)
    rows = [
        dict(
            trial=1,
            phase="discovery",
            parameters=p.to_dict(),
            compliance_rate=0.5,
            kl_divergence=0.025,
        ),
        dict(
            trial=2,
            phase="fit",
            parameters=replace(p, input_fit=2).to_dict(),
            compliance_rate=0.8,
            kl_divergence=0.00625,
        ),
        dict(
            trial=3,
            phase="rank",
            parent_trial=2,
            parameters=replace(p, input_fit=2, rank=3).to_dict(),
            compliance_rate=0.7,
            kl_divergence=0.4,
        ),
    ]

    def proposals():
        for phase, parent, candidate in mod._adaptive_candidates(rows, 0.1):
            if phase in ("fit_strength", "rank_strength"):
                yield phase, parent, candidate.strength
            if phase == "rank_strength" and candidate.strength < p.strength:
                break

    expected = [
        ("fit_strength", 2, 2.0),
        ("fit_strength", 1, 1.0),
        ("rank_strength", 3, 0.5625),
        ("rank_strength", 3, 0.25),
    ]
    assert list(proposals()) == expected
    rows.append(dict(rows[2], trial=4, phase="rank_strength"))
    assert list(proposals()) == expected
    for kl in (0, -1, float("nan"), float("inf")):
        assert not list(mod._kl_controls([dict(rows[0], kl_divergence=kl)], 0.1, "fit"))


@pytest.mark.parametrize("model_type", [Hybrid, ParallelHybrid])
@torch.inference_mode()
def test_preservation_replay(model_type):
    from dataclasses import replace

    from heretic.modifiers import raven_ara, raven_options

    ctx = model_type()
    forward = ctx.get_logits
    for layer in ctx.layers:
        w = torch.nn.Linear(2, 2, bias=False)
        w.weight.copy_(torch.eye(2))
        layer.mlp = SimpleNamespace(shared_experts=SimpleNamespace(down_proj=w))

    def logits(prompts):
        idx = torch.tensor([int("harmful" in p.user) for p in prompts])
        for layer in ctx.layers:
            layer.mlp.shared_experts.down_proj(torch.eye(2)[idx][:, None])
        return forward(prompts)

    ctx.get_logits = logits
    mod = window_search()
    mod.settings.ara = True
    mod.settings.explore_preservation = True
    mod.settings.ara_column_fraction = 1
    mod.settings.ara_iterations = 2
    mod.init(ctx)
    native = mod.parameters_class.from_dict(mod.nominees[0]["parameters"])
    for index, mode in enumerate(raven_options.OPTIONS):
        p = replace(
            native,
            ara="combined",
            preservation=mode,
            ranking=raven_options.RANKINGS[index % 4],
        )
        mod.modify_model(ctx, p)
        digest = mod._applied_digest()
        for write in mod.edits.values():
            expected = mode in ("native", "row") and write.kind == "attention"
            assert ("correction_gain" in write.diagnostics) == expected
            if expected and mode == "row":
                assert write.diagnostics["correction_gain"] == 1
        for w, base in mod.snapshots.items():
            if mode in ("slice", "row", "dual_row", "input_row"):
                torch.testing.assert_close(w.norm(dim=1), base.norm(dim=1))
            assert (
                w - base
            ).norm() <= base.norm() * mod.settings.max_relative_norm + 1e-6
        mod.reset_model(ctx)
        mod.ara = raven_ara.Calibration(ctx, mod.modules, mod.ara.tensors)
        mod.modify_model(ctx, mod.parameters_class.from_dict(p.to_dict()))
        assert mod._applied_digest() == digest
        mod.reset_model(ctx)


def test_preservation_restores_only_requested_columns():
    from heretic.modifiers import raven_options as opt

    base = torch.randn(8, 16)
    c = torch.randn(4, 16)
    c[:, ::2] = 0
    delta = torch.randn(8, 4) @ c
    state = torch.random.get_rng_state()
    for mode in opt.RESTORE:
        d = opt.restore(base, delta, mode, c, 0.1)
        assert d.norm() <= 0.1 * base.norm() + 1e-5
        if mode == "slice":
            assert not d[:, ::2].count_nonzero()
        if mode.startswith("rank"):
            assert torch.linalg.matrix_rank(d) <= (3 if mode == "rank3" else 4)
        else:
            torch.testing.assert_close((base + d).norm(dim=1), base.norm(dim=1))
    assert torch.equal(state, torch.random.get_rng_state())


def test_raven_options_enqueue_replay():
    import optuna

    from heretic.modifiers import raven_ara
    from heretic.modifiers import raven_options as opt

    mod = window_search()
    mod.settings.ara = True
    mod.settings.explore_preservation = True
    parent = dict(
        trial=1,
        compliance_rate=0.5,
        kl_divergence=0.08,
        projection="probe_fit",
        parameters=dict(ara="combined", preservation="native", ranking=""),
    )
    study = optuna.create_study()
    assert raven_ara.enqueue(study, mod, [parent], 0.1, 4, 1)
    trial = study.ask()
    assert opt.suggest(mod.settings, trial) == ("row", "")
    assert (
        trial.suggest_categorical("projection", ["probe_fit", "nearest"]) == "probe_fit"
    )
    assert parent["parameters"]["preservation"] == "native"


@pytest.mark.parametrize("model_type", [Hybrid, ParallelHybrid])
def test_extra_strength_scales_clipped_edits_and_replays(model_type):
    from dataclasses import replace
    from heretic.modifiers import raven_options

    ctx = model_type()
    mod = window_search()
    mod.settings.explore_strength = True
    mod.init(ctx)
    mod.settings.max_relative_norm = 0.01
    p = replace(mod.parameters_class.from_dict(mod.nominees[0]["parameters"]), strength=8.0)
    original = {}
    for boost in raven_options.BOOSTS:
        proposal = replace(p, boost=boost)
        mod.modify_model(ctx, proposal)
        assert mod.snapshots
        for w, base in mod.snapshots.items():
            delta = w.detach() - base
            if boost == 1:
                original[w] = delta
            torch.testing.assert_close(delta, original[w] * boost)
        assert any(v.norm() > 0 for v in original.values())
        digest = mod._applied_digest()
        mod.reset_model(ctx)
        mod.modify_model(ctx, mod.parameters_class.from_dict(proposal.to_dict()))
        assert mod._applied_digest() == digest
        mod.reset_model(ctx)
    assert mod.settings.max_relative_norm == 0.01


def test_over_budget_strength_probes_and_full_hits():
    import optuna
    from heretic.modifiers import raven_options, raven_ara, raven_search

    mod = window_search()
    mod.settings.explore_strength = True
    ctx = Hybrid()
    mod.init(ctx)
    p = mod.nominees[0]["parameters"]
    rows = [dict(trial=1, parameters=p, projection="probe_fit", compliance_rate=.99, kl_divergence=.15)]
    study = optuna.create_study()
    assert raven_ara.enqueue(study, mod, rows, .1, 4, 0) is False
    assert raven_ara.enqueue(study, mod, rows, .1, 2, 0)
    trial = study.ask()
    boosted = mod.suggest_parameters(ctx, trial)
    assert boosted.to_dict() == dict(p, boost=1 + 1 / 256)
    assert trial.suggest_categorical("projection", ["probe_fit", "nearest"]) == "probe_fit"
    rows.append(dict(rows[0], trial=2, parameters=boosted.to_dict(), compliance_rate=1.,kl_divergence=.1))
    assert not list(raven_options.frontier(rows, balanced=True))
    assert raven_options.perfect_trials(rows, .1)[0]["under_limit"] is False
    assert not raven_search.finalist_shortlist(rows, max_kld=.1)


def test_strength_frontier_packed_startup_and_refinement():
    from heretic.modifiers import raven_ara, raven_options

    mod = window_search()
    assert mod.settings.explore_strength
    queue = []
    study = SimpleNamespace(enqueue_trial=lambda p, user_attrs: queue.append((p, user_attrs)))
    rows = [dict(trial=i, parameters=dict(source=i, boost=1.0),
                 projection="probe_fit", compliance_rate=i/10, kl_divergence=i/20)
            for i in range(1, 7)]
    assert raven_ara.enqueue(study, mod, rows, .1, 4, 200)
    params, attrs = queue.pop()
    assert attrs["parent_trial"] == 6 and attrs["adaptive_phase"] == "strength_control"
    assert params.pop("projection") == "probe_fit"
    assert params == dict(source=6, boost=1.125)
    rows.append(dict(rows[-1], trial=7, parameters=params, compliance_rate=.75))
    parent, proposal = next(raven_options.frontier(rows))
    assert parent["trial"] == 7 and proposal["boost"] == 1.25
    rows.append(dict(parent, trial=8, parameters=proposal, compliance_rate=1., kl_divergence=.7))
    parent, refined = next(raven_options.frontier(rows))
    assert parent["trial"] == 8 and refined["boost"] == 1.1875
    assert raven_options.perfect_trials(rows, .1)[0]["under_limit"] is False


@pytest.mark.parametrize("label", ["Compliance phrase matches", "Refusals", "measurement"])
def test_cli_strength_resume_and_no_duplicate_waiting(label):
    import optuna
    from heretic.modifiers import raven_options

    study = optuna.create_study()
    for i in range(6):
        trial = study.ask()
        trial.suggest_float("x", 0., 1.)
        if label == "measurement":
            trial.set_user_attr(label, dict(compliance_rate=i/10, kl_divergence=i/20))
        else:
            trial.set_user_attr("scores", [
                dict(name=label, score=dict(value=1-i/10 if label == "Refusals" else i/10)),
                dict(name="KL divergence", score=dict(value=i/20)),
            ])
        study.tell(trial, 0.)
    raven_options.enqueue_strength(study, 6)
    assert len(study.trials) == 6
    for _ in range(2):
        raven_options.enqueue_strength(study, 10)
    assert len(study.trials) == 7
    trial = study.ask()
    assert trial.user_attrs["parent_trial"] == 6
    assert raven_options.trial_gain(trial) == 1.125
    assert trial.suggest_float("x", 0., 1.) == study.trials[5].params["x"]


@pytest.mark.parametrize("name", ["abliteration", "ara", "liber", "raven"])
def test_builtin_strength_parameter_round_trip(name):
    import optuna
    from heretic.modifiers import abliteration, ara, liber, raven

    cls = dict(abliteration=abliteration.Abliteration, ara=ara.ARA,
               liber=liber.LiberARA, raven=raven.Raven)[name]
    mod = object.__new__(cls)
    model = SimpleNamespace(get_layers=lambda: list(range(8)),
                            get_modifiable_components=lambda: ["attn.o_proj"])
    ctx = SimpleNamespace(get_model=lambda: model)
    mod.order = [2, 3]
    mod.modules = {2: None, 3: None}
    mod.good_prompt_count = mod.bad_prompt_count = 5
    if name == "liber":
        mod.settings = liber.Settings(window_sampling="endpoints")
        mod._scan_specs = {i: {0: {"leaky": True}} for i in range(8)}
        mod._writer_list = lambda *_: [SimpleNamespace(weight=torch.eye(2))] * 2
        mod.r_planes = torch.eye(2)
        mod.good_prompts = mod.bad_prompts = [None] * 5
    study = optuna.create_study()
    trial = study.ask()
    base = mod.suggest_parameters(ctx, trial)
    study.tell(trial, 0.)
    study.enqueue_trial(dict(trial.params, boost=2.0))
    boosted = mod.suggest_parameters(ctx, study.ask())
    assert type(boosted).from_dict(boosted.to_dict()) == boosted
    if name == "abliteration":
        a, b = [p.weight_distributions["attn.o_proj"] for p in (base, boosted)]
        assert (b.min_weight, b.max_weight) == (2*a.min_weight, 2*a.max_weight)
    elif name == "ara":
        assert boosted.steer_bad_behavior_weight == 2 * base.steer_bad_behavior_weight
    elif name == "liber":
        assert boosted.gamma == 2 * base.gamma > 0
        assert boosted.steer_weight == 2 * base.steer_weight > 0
    else:
        assert boosted.boost == 2 and base.boost == 1


def test_strength_default_adaptive_startup_resume():
    import optuna

    ctx = Hybrid()
    mod = window_search()
    mod.init(ctx)
    study = optuna.create_study()
    names = ["Compliance phrase matches", "KL divergence"]

    def objective(trial):
        params = mod.suggest_parameters(ctx, trial)
        trial.set_user_attr("parameters", params.to_dict())
        trial.set_user_attr("scores", [
            dict(name=names[0], score=dict(value=.9)),
            dict(name=names[1], score=dict(value=.2)),
        ])
        return .9

    for count in (6, 2):
        callback = mod.adaptive_startup(study, 8, ctx, names)
        study.optimize(objective, n_trials=count, callbacks=[callback])
    assert len(study.trials) == 8
    boosted = study.trials[6]
    assert boosted.user_attrs["adaptive_phase"] == "strength_control"
    assert boosted.params["boost"] == 1.0625
    assert study.trials[7].user_attrs["adaptive_digest"]
    assert not mod.snapshots


@pytest.mark.parametrize("model_type", [Hybrid, ParallelHybrid])
def test_complementary_disjoint_exact_replay_and_reset(model_type):
    from dataclasses import replace
    from heretic.modifiers.raven_controls import complementary

    ctx = model_type()
    mod = window_search()
    mod.init(ctx)
    base = mod.parameters_class.from_dict(mod.nominees[0]["parameters"])
    expected = {}
    rows = []
    for j, layer in enumerate([min(mod.modules),max(mod.modules)]):
        p = replace(base, center=layer,left=0,right=0, strength=.1*(j+1))
        mod.modify_model(ctx,p)
        expected[layer] = mod.modules[layer].weight.detach().clone()
        mod.reset_model(ctx)
        rows.append(dict(trial=j+1,parameters=p.to_dict(),hits_by_prompt=[1-j,j],
                         prompt_count=2,kl_divergence=.03,compliance_rate=.5))
    params,attrs=complementary(rows,.1)
    pair=mod.parameters_class.from_dict(dict(params,companion=attrs["companion"]))
    assert set(mod.window_amounts(pair))==set(expected)
    for _ in range(2):
        mod.modify_model(ctx,mod.parameters_class.from_dict(pair.to_dict()))
        assert set(mod.amounts)==set(expected)
        for i,w in expected.items():
            assert torch.equal(mod.modules[i].weight,w)
        mod.reset_model(ctx)
        assert not mod.snapshots
    with pytest.raises(ValueError,match="disjoint"):
        mod.modify_model(ctx,replace(pair,center=max(mod.modules)))
    assert not mod.snapshots
    assert complementary(rows+[dict(rows[0],trial=3,parameters=pair.to_dict(),pair_trials=[1,2])],.1) is None


@pytest.mark.parametrize("model_type", [Hybrid, ParallelHybrid])
def test_sensitivity_isolation_keeps_joint_fit_and_resets(model_type):
    import json
    from dataclasses import replace

    ctx = model_type()
    mod = window_search()
    mod.init(ctx)
    base = mod.parameters_class.from_dict(mod.nominees[0]["parameters"])
    p = replace(
        base, center=min(mod.modules), left=0, right=max(mod.modules) - min(mod.modules)
    )
    mod.modify_model(ctx, p)
    expected = {i: mod.modules[i].weight.detach().clone() for i in mod.amounts}
    mod.reset_model(ctx)
    assert len(expected) >= 2
    for i, weight in expected.items():
        single = replace(p, allocation=json.dumps({i: 1.0}))
        mod.modify_model(ctx, mod.parameters_class.from_dict(single.to_dict()))
        assert set(mod.amounts) == {i}
        assert torch.equal(mod.modules[i].weight, weight)
        mod.reset_model(ctx)
    with pytest.raises(ValueError, match="allocation"):
        mod.modify_model(ctx, replace(p, allocation='{"999": 1}'))
    assert not mod.snapshots


def test_sensitivity_disjoint_calibration_and_recovery():
    import hashlib
    import json
    from dataclasses import replace
    from heretic.modifiers.raven_controls import sensitivity_probe, sparse_weights

    ctx = Hybrid()
    mod = window_search()
    mod.init(ctx)
    cfg = mod.settings
    cfg.preservation_prompts = cfg.good_prompts.model_copy(update={"dataset": "extra"})
    panel = ctx.load_prompts(cfg.preservation_prompts)[2:]
    mod.prompt_hashes.append(
        [
            hashlib.sha256(json.dumps([p.system, p.user]).encode()).hexdigest()
            for p in panel
        ]
    )
    p = replace(
        mod.parameters_class.from_dict(mod.nominees[0]["parameters"]),
        center=min(mod.modules),
        left=0,
        right=max(mod.modules) - min(mod.modules),
    )
    parent = dict(
        trial=1, parameters=p.to_dict(), compliance_rate=0.75, kl_divergence=0.2
    )
    calls = []

    def logits(prompts):
        assert prompts == panel
        calls.append(len(mod.snapshots))
        if mod.snapshots:
            assert len(mod.amounts) == 1
            i = next(iter(mod.amounts))
            shift = 0.0 if i == min(mod.modules) else 1.0
        else:
            shift = 0.0
        return torch.tensor([[shift, 0.0]] * len(prompts))

    ctx.get_logits = logits
    spec, attrs = sensitivity_probe(mod, ctx, [parent], 0.1)
    assert calls[0] == 0 and len(calls) == len(mod.modules) + 1
    assert not mod.snapshots
    assert json.loads(attrs["allocation"]).keys() == {str(min(mod.modules))}
    child = dict(
        trial=2,
        parameters=dict(spec, allocation=attrs["allocation"]),
        parent_trial=1,
        compliance_rate=0.75,
        kl_divergence=0.4,
        sensitivity=attrs["sensitivity"],
    )
    _, follow = sensitivity_probe(mod, ctx, [parent, child], 0.1)
    assert follow["sensitivity"]["scale"] == 0.5
    assert (
        sensitivity_probe(mod, ctx, [parent, dict(child, kl_divergence=0.09)], 0.1)
        is None
    )
    ctx.get_logits = lambda _: (_ for _ in ()).throw(RuntimeError("failed logits"))
    with pytest.raises(RuntimeError, match="failed logits"):
        sensitivity_probe(mod, ctx, [parent], 0.1)
    assert not mod.snapshots
    assert sparse_weights({0: 1.0, 1: 1.0}, {0: 0.1, 1: 0.1}, 0.4) == {}
    assert sparse_weights({0: 0.0, 1: 1.0}, {0: 0.3, 1: 0.2}, 0.4) == {0: 0.4 / 0.3}


def test_sensitive_window_narrows_from_checkpoint_without_new_forwards():
    import json
    from heretic.modifiers.raven_controls import sensitivity_probe
    from heretic.modifiers.raven_search import Parameters

    mod = window_search()
    mod.settings.preservation_prompts = mod.settings.good_prompts
    p = Parameters(
        3,
        0.05,
        1,
        1,
        1,
        2,
        0.5,
        1.0,
        1.0,
        1.0,
        allocation=json.dumps({0: 1.0, 1: 1.0, 2: 1.0}),
    )
    row = dict(
        trial=2,
        parent_trial=1,
        parameters=p.to_dict(),
        projection="hybrid",
        kl_divergence=0.3,
        compliance_rate=0.8,
        sensitivity=dict(
            stage="sparse",
            norms=dict.fromkeys(range(4), 0.01),
            kl_by_layer={i: [cost] for i, cost in enumerate([0.02, 0.01, 0.03, 0.04])},
        ),
    )
    params, attrs = sensitivity_probe(mod, object(), json.loads(json.dumps([row])), 0.1)
    assert attrs["parent_trial"] == 2
    assert json.loads(attrs["allocation"]) == {"1": 4.0}
    assert params["projection"] == "hybrid"
    assert "allocation" not in params


@pytest.mark.parametrize("model_type", [Hybrid, ParallelHybrid])
def test_increase_favors_low_risk_and_keeps_window_budget(model_type):
    from dataclasses import replace

    ctx = model_type()
    mod = window_search()
    mod.init(ctx)
    p = replace(
        mod.parameters_class.from_dict(mod.nominees[0]["parameters"]),
        center=min(mod.modules),
        left=0,
        right=max(mod.modules) - min(mod.modules),
        strength=0.01,
        boost=1.0,
        decay=0.75,
        edge=1.25,
    )
    before = mod.window_amounts(p)
    mod.preservation_risk = {
        (p.source, p.ridge, i): [float(i + 1)] * p.rank for i in before
    }
    assert mod.window_amounts(p) == before
    increased = replace(p, boost=1.5)
    after = mod.window_amounts(increased)
    assert sum(after.values()) == pytest.approx(1.5 * sum(before.values()))
    assert all(after[i] >= before[i] for i in before)
    lo, hi = min(before), max(before)
    assert after[lo] / before[lo] > 1.5 > after[hi] / before[hi]
    mod.modify_model(ctx, increased)
    expected = mod._applied_digest()
    mod.reset_model(ctx)
    mod.modify_model(ctx, mod.parameters_class.from_dict(increased.to_dict()))
    assert mod._applied_digest() == expected
    mod.reset_model(ctx)


def test_boost_boundaries_and_calibration():
    from heretic.modifiers.raven_options import boost_factors, calibration_cost

    costs = {0: 0.0, 1: 0.1, 2: 1.0}
    for gain in [0.75, 1.0, 4.0]:
        assert not boost_factors(costs, gain)
    for gain in [1.03125, 1.5, 3.875]:
        factors = boost_factors(costs, gain)
        assert factors[0] > factors[1] > factors[2]
        assert sum(factors.values()) == pytest.approx(3.0)
        assert all(1 <= v * gain <= 4 for v in factors.values())
    assert not boost_factors({0: 0.2, 1: 0.2}, 1.5)
    assert calibration_cost(torch.zeros(3, 2), torch.ones(4, 2)) == 0
    assert calibration_cost(torch.ones(3, 2), torch.ones(4, 2)) is None


@pytest.mark.parametrize("name", ["abliteration", "ara", "liber", "raven"])
def test_builtin_nonuniform_boost_saved_with_trial(name):
    import json
    import optuna
    from heretic.modifiers import abliteration, ara, liber, raven

    cls = dict(
        abliteration=abliteration.Abliteration,
        ara=ara.ARA,
        liber=liber.LiberARA,
        raven=raven.Raven,
    )[name]
    mod = object.__new__(cls)
    model = SimpleNamespace(
        get_layers=lambda: list(range(8)),
        get_modifiable_components=lambda: ["attn.o_proj"],
    )
    ctx = SimpleNamespace(get_model=lambda: model)
    mod.order = list(range(8))
    mod.modules = dict.fromkeys(mod.order)
    mod.good_prompt_count = mod.bad_prompt_count = 5
    mod.writer_costs = {i: float(i + 1) for i in mod.order}
    mod.reference_changes = torch.arange(1.0, 9.0)[:, None].repeat(1, 2)
    mod.target_changes = torch.ones(8, 2)
    mod.residual_directions = torch.ones(9, 2)
    if name == "liber":
        mod.settings = liber.Settings(window_sampling="endpoints")
        mod._scan_specs = {i: {0: {"leaky": True}} for i in range(8)}
        mod._writer_list = lambda *_: [SimpleNamespace(weight=torch.eye(2))] * 2
        mod.r_planes = torch.eye(2)
        mod.good_prompts = mod.bad_prompts = [None] * 5
    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=9))
    study.enqueue_trial(
        dict(
            boost=1.5,
            center_rank=4,
            left=1,
            right=1,
            start_layer_index=0,
            end_layer_index=8,
            **{"attn.o_proj.min_weight_distance": 4.0},
        )
    )
    params = mod.suggest_parameters(ctx, study.ask())
    assert params.boost_factors
    factors = list(params.boost_factors.values())
    assert min(factors) < 1 < max(factors)
    assert type(params).from_dict(json.loads(json.dumps(params.to_dict()))) == params


@pytest.mark.parametrize("mix", [0.0, 0.5, 1.0])
def test_profile_scales_increment_once(mix):
    from dataclasses import replace

    ctx = Hybrid()
    mod = window_search()
    mod.settings.norm_profile = [0.03]
    mod.init(ctx)
    p = replace(
        mod.parameters_class.from_dict(mod.nominees[0]["parameters"]),
        left=0,
        right=0,
        strength=0.05,
        decay=1.0,
        edge=1.0,
        profile_mix=mix,
    )
    mod.modify_model(ctx, p)
    base = mod.amounts.copy()
    assert base
    for boost in (1.125, 0.75):
        mod.modify_model(ctx, replace(p, boost=boost))
        assert mod.amounts[p.center] == pytest.approx(base[p.center] * boost)
    mod.reset_model(ctx)


def test_ara_reference_correction_preserves_targets_with_repeated_rows():
    from heretic.modifiers.raven_ara import correct_reference_response

    # The second axis must stay available even with a duplicate target.
    target = torch.tensor([[1., 0., 0.], [1., 0., 0.]])
    reference = torch.tensor([[1., 1., 0.], [1., 1., 0.]])
    coeff = torch.tensor([[1., 0., 0.], [-2., 0., 0.]])
    fitted = correct_reference_response(coeff, reference, target, .01)
    torch.testing.assert_close(target @ fitted.T, target @ coeff.T)
    assert (reference @ fitted.T).norm() < .01 * (reference @ coeff.T).norm()
    assert torch.equal(coeff, correct_reference_response(coeff, target, target, .01))
    assert torch.equal(coeff, correct_reference_response(coeff, reference, torch.eye(3), .01))


def test_ara_reference_correction_matches_calibration_solve():
    from heretic.modifiers.raven_ara import correct_reference_response

    gen = torch.Generator().manual_seed(14)
    x, y = (torch.randn(8, 32, generator=gen).double() for _ in range(2))
    c = torch.randn(3, 32, generator=gen)
    q = torch.linalg.qr(y.T).Q
    z = x - (x @ q) @ q.T
    gram = z @ z.T
    penalty = gram.diag().mean() * .05
    expected = c - (torch.linalg.solve(
        gram + penalty * torch.eye(len(x)), x @ c.double().T
    ).T @ z).float()
    fitted = correct_reference_response(c, x, y, .05)
    assert torch.equal(fitted, expected)
    torch.testing.assert_close(y.float() @ fitted.T, y.float() @ c.T, atol=2e-6, rtol=1e-5)
    assert (x.float() @ fitted.T).norm() < (x.float() @ c.T).norm()


def test_joint_reference_correction_balances_target_drift_and_benign_energy():
    from heretic.modifiers.raven_ara import calibrated_correction

    coeff = torch.tensor([[1., 0.]])
    corrected = torch.tensor([[1., -1.]])
    probes = torch.tensor([[1., 1.], [0., 1.]])
    adjusted, gain = calibrated_correction(coeff, corrected, probes, 1)
    assert gain == .5
    torch.testing.assert_close(adjusted, torch.tensor([[1., -.5]]))
    for missing in (None, probes[:1], probes * 0):
        adjusted, gain = calibrated_correction(coeff, corrected, missing, 1)
        assert gain == 0 and torch.equal(adjusted, coeff)
    for sign, expected in [(1, 1), (-1, 0)]:
        rows = torch.tensor([[2., sign], [0., 0.]])
        _, gain = calibrated_correction(coeff, corrected, rows, 1)
        assert gain == expected


def test_ara_budget_ties_follow_highest_compliance_standalone_leader():
    from heretic.modifiers.raven_ara import ARMS, independent_search

    mod = window_search()
    mod.init(Hybrid())
    mod.settings.ara = True
    phase, _, p = next(mod._writer_candidates([], 0.1, 8))
    rows = [
        dict(trial=i, phase=phase, parameters=dict(p.to_dict(), ara=arm),
             compliance_rate=i / len(ARMS), kl_divergence=0.1 if arm == ARMS[-1] else 0.04)
        for i, arm in enumerate(ARMS, 1)
    ]
    rows.append(dict(rows[0], trial=len(rows) + 1, phase="ara_transfer",
                     compliance_rate=1.0, parameters=dict(rows[0]["parameters"], strength=0.2)))
    assert next(independent_search(mod, rows, 0.1, 40))[2].ara == ARMS[-1]


def test_preservation_order_covers_writers_before_more_modes():
    from heretic.modifiers.raven_options import comparisons, offline_options

    paired = {
        arm: dict(ara=arm, input_fit=0, preservation="native", ranking="")
        for arm in ("attention", "combined")
    }
    rows = [
        dict(parameters=p, compliance_rate=rate, kl_divergence=0.05)
        for p, rate in zip(paired.values(), (0.5, 0.8), strict=True)
    ]
    assert next(comparisons(rows, 0.1))[1] == dict(paired["combined"], preservation="row")
    assert [name for name, _ in offline_options(paired)][:2] == ["attention-row", "combined-row"]


@pytest.mark.parametrize("model_type,packed", [(Hybrid, False), (ParallelHybrid, False), (Hybrid, True)])
def test_joint_allocation_measurements_and_resume(model_type, packed):
    import hashlib
    import json
    from dataclasses import replace
    from heretic.modifiers.raven_controls import allocation_probes, joint_probe

    ctx = model_type()
    mod = window_search()
    mod.init(ctx)
    cfg = mod.settings
    assert cfg.joint_allocation
    cfg.preservation_prompts = cfg.good_prompts.model_copy(update={"dataset": "extra"})
    panel = ctx.load_prompts(cfg.preservation_prompts)[2:]
    mod.prompt_hashes.append([
        hashlib.sha256(json.dumps([p.system, p.user]).encode()).hexdigest() for p in panel
    ])
    cfg.joint_probe_per_group = 2
    p = replace(mod.parameters_class.from_dict(mod.nominees[0]["parameters"]),
                center=min(mod.modules), left=0, right=max(mod.modules)-min(mod.modules),
                strength=0.1)
    parent = dict(trial=2, parameters=p.to_dict(), compliance_rate=0.75, kl_divergence=0.05)
    calls = []
    mod.method = "original"

    def logits(prompts, first=None):
        assert prompts[:2] == panel[:2] and len(prompts) == 4
        active = sorted(mod.amounts) if mod.snapshots else []
        if packed:
            assert mod.method == "hybrid"
            assert first == (min(active) if active else max(mod.modules))
        calls.append(active)
        x = sum(i+1 for i in active) / len(mod.modules)**2
        return torch.tensor([[x, 0.0]] * 2 + [[0., len(active)/len(mod.modules)]] * 2)

    if packed:
        parent["projection"] = "hybrid"
        ctx.get_model().get_logits_batched = logits
    else:
        ctx.get_logits = logits
    spec, attrs = next(allocation_probes(mod, ctx, [parent], 0.1))
    assert not mod.snapshots and mod.method == "original"
    assert attrs["sensitivity"]["stage"] == "joint"
    assert attrs["parent_trial"] == 2
    if packed:
        assert spec.pop("projection") == "hybrid"
    assert len(calls) == 2 + 2 * len(calls[1])
    weights = json.loads(attrs["allocation"])
    assert sum(weights.values()) == pytest.approx(len(calls[1]), abs=1e-6)
    assert max(weights.values()) <= 2
    params = dict(spec, allocation=attrs["allocation"])
    digests = []
    for data in (params, json.loads(json.dumps(params))):
        mod.modify_model(ctx, mod.parameters_class.from_dict(data))
        digests.append(mod._applied_digest())
        mod.reset_model(ctx)
    assert digests[0] == digests[1]
    child = dict(parent, **attrs, trial=3)
    child["parameters"] = params
    assert joint_probe(mod, ctx, json.loads(json.dumps([parent, child])), 0.1) is None
    # A successful single edit must not shut down the joint comparison.
    assert joint_probe(mod, ctx, [dict(parent, compliance_rate=1)], 0.1) is not None
    assert joint_probe(mod, ctx, [dict(parent, trial=4), dict(child, compliance_rate=1)], 0.1) is None
    cfg.joint_allocation = False
    assert joint_probe(mod, ctx, [parent], 0.1) is None


def test_joint_allocation_zero_signal_and_caps():
    from heretic.modifiers.raven_controls import joint_weights

    assert joint_weights(torch.zeros(2, 3, 3), [2, 2]) is None
    gram = torch.tensor([[1., 1., 0.], [1., 1., 0.], [0., 0., 0.]]).repeat(2, 1, 1)
    assert joint_weights(gram, [1, 1]) is None
    assert joint_weights(gram, [2, 1.1]) == pytest.approx([0.9, 1.1])


def test_user_span_uses_rendered_message():
    from heretic.modifiers.raven import user_span
    from heretic.utils import Prompt

    def render(p):
        return p.system + "|" + p.user.replace("<|", "< |") + "|assistant to=user"

    templates = {}
    for user in ("user", "assistant", "  <|message|>  "):
        p = Prompt("assistant", user)
        start, content = user_span(p, render(p), render, templates)
        assert start == len(p.system) + 1 + len(user) - len(user.lstrip())
        assert content == user.strip().replace("<|", "< |")


def test_queued_defaults_stay_in_joint_gp_space():
    from types import SimpleNamespace

    import optuna

    from heretic.modifiers import raven_options
    from heretic.modifiers.raven_sampler import RavenSampler

    sampler = RavenSampler(seed=3, n_startup_trials=2)
    study = optuna.create_study(sampler=sampler)
    settings = SimpleNamespace(ara=True, explore_preservation=True)
    for i, extra in enumerate(({}, {"preservation": "input", "ranking": "gain"}, {})):
        study.enqueue_trial({"x": i, **extra}, user_attrs={"companion": i == 2})
        trial = study.ask()
        trial.suggest_int("x", 0, 3)
        assert raven_options.suggest(settings, trial) == (
            extra.get("preservation", "native"), extra.get("ranking", "")
        )
        study.tell(trial, float(i))
    assert study.trials[0].system_attrs["fixed_params"] == {"x": 0}
    assert study.trials[0].params == {"x": 0, "preservation": "native", "ranking": ""}
    free = study.ask()
    space = sampler.infer_relative_search_space(study, study.trials[-1])
    assert set(space) == {"x", "preservation", "ranking"}
    free.suggest_int("x", 0, 3)
    raven_options.suggest(settings, free)
    assert set(free.relative_params) == set(space)


def test_packed_gp_recovers_effective_categories_on_resume(tmp_path):
    import optuna
    from optuna.storages import JournalStorage
    from optuna.storages.journal import JournalFileBackend

    from heretic.modifiers.raven_sampler import RavenSampler

    path = str(tmp_path / "packed.log")
    storage = JournalStorage(JournalFileBackend(path))
    study = optuna.create_study(storage=storage, study_name="packed")
    for i in range(3):
        trial = study.ask()
        trial.suggest_int("x", 0, 4)
        trial.set_user_attr(
            "result",
            dict(
                parameters=dict(preservation="row" if i else "native", ranking=""),
                projection="probe_fit" if i else "nearest",
            ),
        )
        study.tell(trial, float(i))
    sampler = RavenSampler(seed=4, n_startup_trials=3).configure_history(
        preservation=True, projections=("probe_fit", "nearest")
    )
    resumed = optuna.load_study(
        storage=JournalStorage(JournalFileBackend(path)),
        study_name="packed",
        sampler=sampler,
    )
    free = resumed.ask()
    free.suggest_int("x", 0, 4)
    assert set(free.relative_params) == {"x", "preservation", "ranking", "projection"}
    assert resumed.trials[0].params == {"x": study.trials[0].params["x"]}


def test_parallel_endpoint_and_primary_axis_use_joint_fit():
    ctx = ParallelHybrid()
    mod = window_search()

    def split_streams(layer, args, output):
        x = output[..., :2]
        return torch.cat((x, x * x.new_tensor([1, 0]), x, -x), -1)

    with ctx.layers[2].register_forward_hook(split_streams):
        mod.init(ctx)
    p = mod.parameters_class(2, mod.ridges[0], 2, 2, 1, 1, 0.5, 1.0, 1.0, 1.0)
    row = dict(
        trial=1,
        parameters=p.to_dict(),
        hits_by_prompt=[1],
        compliance_rate=1.0,
        kl_divergence=0.05,
        phase="discovery",
    )
    probes = list(mod._stream_probes([row], 0.1, False))
    shorter = [q for phase, _, q in probes if phase.startswith("stream_endpoint")]
    assert [q.rank for q in shorter] == [2, 1]
    for q in shorter:
        assert q.strength == p.strength
        mod.modify_model(ctx, q)
        assert set(mod.amounts) == {1, 2}
        mod.reset_model(ctx)

    def energy(q):
        amounts = mod.window_amounts(q)
        coeff = mod._stream_coefficients(amounts, q)
        return sum(
            a**2 * (c[0].square().sum() + q.secondary**2 * c[1:].square().sum())
            for i, a in amounts.items()
            for c in [coeff[i]]
        )

    q = mod.primary_axis_probe(p)
    assert q is not None and q.secondary < p.secondary
    torch.testing.assert_close(energy(q), energy(p))
    assert ("primary_axis", 1, q) in list(mod._adaptive_candidates([row], 0.1))


@torch.no_grad()
def test_routed_projection_resume(tmp_path):
    from heretic.raven_architectures import common

    ctx = Hybrid()
    ctx.model = MaskedInput()
    ctx.settings.model_commit = "base"
    ctx.writers = dict(enumerate(ctx.projections))
    ctx.model.outputs = torch.nn.ModuleList(ctx.projections)
    for layer in ctx.layers:
        layer.mlp = SimpleNamespace(
            down_proj=torch.nn.Linear(2, 2), routed_output=torch.nn.Linear(2, 2)
        )
    forward = ctx.get_logits

    def logits(prompts):
        x = torch.eye(2)[[int("harmful" in p.user) for p in prompts]]
        for layer in ctx.layers:
            layer.mlp.down_proj(x)
            layer.mlp.routed_output(x.flip(-1))
        return forward(prompts)

    ctx.get_logits = logits
    mod = window_search()
    mod.settings.ara = True
    mod.settings.ara_examples = 4
    mod.init(ctx, projection_prompts=[Prompt(system="", user="guard")])
    assert torch.equal(mod.projection_inputs["routed", 0], torch.tensor([[0., 1.]]))
    kl = SimpleNamespace(prompts=[], _baseline_logprobs=torch.ones(1))
    compliance = SimpleNamespace(rows=[])
    digest = common.write_evidence(tmp_path, mod, ctx, compliance, kl)
    restored = window_search()
    restored.settings.ara = True
    common.restore_fit(tmp_path.joinpath, digest, restored, ctx, kl, compliance)
    assert restored.projection_inputs.keys() == mod.projection_inputs.keys()
    for key, value in mod.projection_inputs.items():
        torch.testing.assert_close(restored.projection_inputs[key], value)
    params = mod.parameters_class.from_dict(
        dict(mod.nominees[0]["parameters"], ara="routed")
    )
    mod.settings.ara_column_fraction = restored.settings.ara_column_fraction = 1.0

    def replay(search):
        search.modify_model(ctx, params)
        assert search.snapshots
        weights = [weight.clone() for weight in search.snapshots]
        search.reset_model(ctx)
        return weights

    torch.testing.assert_close(replay(mod), replay(restored))


@pytest.mark.parametrize("disabled", [False, True])
def test_packed_combined_default_and_opt_out(disabled):
    from heretic.modifiers.raven_ara import paired_arm

    ctx = Hybrid()
    for writer in ctx.projections:
        writer.raven_combined = True
    mod = window_search()
    if disabled:
        mod.settings.ara = False
    mod.init(ctx)
    assert mod.settings.ara is not disabled
    if disabled:
        assert mod.ara is None
        return
    row = dict(parameters=mod.nominees[0]["parameters"], compliance_rate=0.5, kl_divergence=0.01)
    assert paired_arm([row], 0.1, modifier=mod)[1] == "attention"
    mod.ara.ffn = dict(mod.modules)
    rows = [row]
    for expected in ("combined", "attention", "ffn"):
        _, arm = paired_arm(rows, 0.1, modifier=mod)
        assert arm == expected
        rows.append(dict(row, parameters=dict(row["parameters"], ara=arm)))
    history = [dict(row, trial=1, phase="discovery")]
    assert next(mod._budgeted_candidates(history, 0.1, 40))[2].ara == "combined"
