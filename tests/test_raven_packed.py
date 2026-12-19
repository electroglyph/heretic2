# SPDX-License-Identifier: AGPL-3.0-or-later
from types import SimpleNamespace

import torch

from heretic.modifiers.raven_ara import paired_arm
from heretic.modifiers.raven_packed import (
    methods,
    project,
    project_pair,
    projection_control,
    transfer_error,
)

RIDGES = {"balanced_scales": 0.1, "scales": 0.1, "other": 0.01}


def test_packed_selection_matches_actual_binary16_writes():
    generator = torch.Generator().manual_seed(23)

    def random(*shape):
        return torch.randn(*shape, generator=generator)

    writer = SimpleNamespace(
        matrix=SimpleNamespace(rotate=lambda x: x),
        examples=random(24, 512),
        probes=random(9, 512),
    )
    codes = random(12, 4, 128).sign()
    scales = random(12, 4).abs().half().float()
    base = codes * scales[..., None]
    u, v = random(12, 2), random(2, 512) * 0.01
    delta = (u @ v).view_as(base)
    target = writer.probes @ delta.flatten(1).T

    def fit(name):
        return project(writer, base, scales, delta, u, v, name, RIDGES, 0.4, 41)

    a, d, stats = fit("probe_fit")
    assert set(stats["candidates"]) == set(methods(RIDGES)[1:])
    losses = {}
    for name in stats["candidates"]:
        trits, scale, _ = fit(name)
        assert scale.dtype == torch.float16
        actual = trits * scale[..., None] - base
        assert actual.norm() <= 0.4 * base.norm()
        observed = writer.probes @ actual.flatten(1).T
        gains = (observed * target).sum(1) / target.square().sum(1)
        losses[name] = transfer_error(gains.tolist())
        assert losses[name] == stats["candidates"][name]["median_gain_error"]
        if name == "hybrid":
            assert not torch.equal(trits, codes)
            assert not torch.equal(scale, scales)
            assert torch.equal(trits, fit("stochastic")[0])
        if name == stats["selected"]:
            assert torch.equal(trits, a) and torch.equal(scale, d)
    assert stats["selected"] == min(losses, key=losses.get)

    # A different encoded candidate exactly fills the residual left by attention.
    alternative = next(name for name in losses if losses[name] != min(losses.values()))
    trits, scale, _ = fit(alternative)
    residual = writer.probes @ (trits * scale[..., None] - base).flatten(1).T
    _, _, joint = project(
        writer,
        base,
        scales,
        delta,
        u,
        v,
        "probe_fit",
        RIDGES,
        0.4,
        41,
        probe_residual=residual,
    )
    assert joint["candidates"][joint["selected"]]["relative_mse"] == 0


def test_silent_controls_prefer_transfer_and_respect_kl():
    def row(i, kl, gain):
        return {
            "trial": i,
            "projection": "probe_fit",
            "parameters": {"ara": "raven", "source": i},
            "compliance_rate": 0,
            "kl_divergence": kl,
            "projection_stats": {"0": {"probe_gain": [gain, gain, 12]}},
        }

    rows = [row(1, 0.001, 0.03), row(2, 0.05, 0.92), row(3, 0.2, 1)]
    parent, _ = paired_arm(rows, 0.1)
    assert parent["trial"] == 2
    for name in ("hybrid", "stochastic", *RIDGES):
        params, attrs = projection_control(rows, RIDGES, 0.1)
        assert params.pop("projection") == name
        assert attrs["parent_trial"] == 2 and params == parent["parameters"]
        rows.append(dict(parent, projection=name))
    assert projection_control(rows, RIDGES, 0.1) is None


def test_joint_projection_accounts_for_error_perpendicular_to_target():
    options = [
        {"a": torch.tensor([[1.0, 0.0]]), "b": torch.tensor([[0.5, -1.0]])},
        {"a": torch.tensor([[1.0, 2.0]]), "b": torch.tensor([[1.5, 1.0]])},
    ]

    def encode(module, basis, coeff, amount, method, slot, *, combined, responses=None):
        assert combined
        if method == "probe_fit":
            responses.update(options[slot])
            method = "a"
        return method, {"selected": method, "candidates": {}}, options[slot][method]

    writes = [SimpleNamespace(module=None, basis=None, coeff=None)] * 2
    target = torch.tensor([[2.0, 0.0]])
    pair = project_pair(encode, [0, 1], writes, 1.0, target)
    assert [r[0] for r in pair] == ["b", "b"]
    assert pair[0][1]["pair_mse"]["b"]["b"] == 0
    assert pair[0][1]["pair_mse"]["a"]["a"] == 2
    assert pair[0][1]["pair_mse"]["stock"]["stock"] == 2
    assert pair[1][1]["independent_selection"] == "a"

    # When both fitted edits point the wrong way, preserve the original bytes.
    for table in options:
        table["stock"] = torch.zeros_like(target)
    unchanged = project_pair(encode, [0, 1], writes, 1.0, -target)
    assert [r[0] for r in unchanged] == ["stock", "stock"]


def test_joint_scale_interpolation_scores_the_encoded_bytes():
    writer = SimpleNamespace(
        matrix=SimpleNamespace(rotate=lambda x: x),
        examples=torch.ones(2, 128),
        probes=torch.eye(128)[:2],
    )
    base = torch.ones(1, 1, 128)
    scales = torch.ones(1, 1)
    u = torch.ones(1, 1)
    v = torch.full((1, 128), 0.1)
    v[:, :2] = 0.01
    args = writer, base, scales, v.view_as(base), u, v
    responses = {}
    _, _, stats = project(*args, "probe_fit", RIDGES, 0.4, 41, responses=responses)
    fraction = stats["scale_fractions"]["scales/shrink"]
    assert 0 < fraction < 1
    codes, updated, _ = project(
        *args, "scales", RIDGES, 0.4, 41, scale_fraction=fraction
    )
    actual = writer.probes @ (codes * updated[..., None] - base).flatten(1).T
    assert torch.equal(actual, responses["scales/shrink"])
    assert (actual - 0.01).norm() < (responses["scales"] - 0.01).norm()


def test_bounded_fit_and_reconstruction_replay():
    rng = torch.Generator().manual_seed(712)
    rand = lambda *shape: torch.randn(*shape, generator=rng)
    ridges = {**RIDGES, "bounded_scales": 0.1}
    scales = rand(10, 6).abs().half().float()
    codes = rand(10, 6, 128).round().clamp(-1, 1)
    base = codes * scales[..., None]
    writer = SimpleNamespace(
        matrix=SimpleNamespace(rotate=lambda x: x),
        examples=rand(8, 768),
        probes=rand(14, 768),
    )
    delta = rand(*base.shape) * 0.012

    def run(method, cap=0.4, target=delta):
        return project(writer, base, scales, target, None, None, method, ridges, cap, 1)

    for cap in (0.4, 0.003):
        trits, d, _ = run("bounded_scales", cap)
        update = trits * d.float()[..., None] - base
        assert 0 < update.norm() <= min(delta.norm(), base.norm() * cap)
        assert torch.equal(trits, codes)
    assert torch.equal(run("bounded_scales", target=delta * 0)[1], scales.half())
    trits, d, stats = run("probe_reconstruct")
    selected = stats["selected"]
    assert selected == min(
        stats["candidates"], key=lambda k: stats["candidates"][k]["relative_mse"]
    )
    assert torch.equal(trits, run(selected)[0])
    assert torch.equal(d, run(selected)[1])
    assert "probe_reconstruct" in methods(ridges)
    assert "probe_reconstruct" not in stats["candidates"]


def test_adaptive_guards_survive_packing_regression():
    from heretic.modifiers.raven_options import protect

    writer = SimpleNamespace(
        matrix=SimpleNamespace(rotate=lambda x: x), preservation="adaptive"
    )
    rows = torch.eye(128)[:3]
    panel = rows[:, None].clone()
    panel[0] *= 20
    cal = SimpleNamespace(tensors={"ara.attention.preservation.1": panel})
    coeff = torch.zeros(1, 128)
    coeff[0, :3] = 1
    write = SimpleNamespace(
        layer=1,
        kind="attention",
        coeff=coeff,
        basis=torch.ones(1, 1),
        module=writer,
        diagnostics={},
    )
    protect(cal, SimpleNamespace(preservation="adaptive"), write)
    assert write.diagnostics["adaptive_rank"] == 1
    assert write.coeff[0, 0] == 0 and torch.equal(write.coeff[:, 1:], coeff[:, 1:])
    assert coeff[0, 0] == 1
    writer.examples = rows[1:]
    base = torch.ones(1, 1, 128)

    def displacement():
        codes, d, _ = project(
            writer,
            base,
            torch.ones(1, 1),
            write.coeff.view_as(base),
            None,
            None,
            "scales",
            RIDGES,
            0.4,
            1,
        )
        return (codes * d[..., None] - base).norm()

    guarded = displacement()
    writer.preservation = "native"
    assert guarded < displacement()


def test_hybrid_cap_accounts_for_cross_term_and_half_rounding():
    from heretic.modifiers.raven_packed import _hybrid_scales

    codes = torch.ones(1, 1, 128)
    offset = torch.zeros_like(codes)
    offset[..., :8] = 1
    scales = torch.ones(1, 1)
    limit = torch.tensor(3.01)
    for sign in (-1, 1):
        update = _hybrid_scales(codes, scales, offset, sign * scales, limit)
        step = update.float() - scales
        norm = (offset + codes * step[..., None]).norm()
        assert update.dtype == torch.float16
        assert 0.98 * limit < norm <= limit
        assert step.sign() == sign
        assert (codes * step[..., None]).norm() > limit - offset.norm()


def test_hybrid_ridge_uses_validation_and_replays_without_selector():
    from heretic.modifiers.raven_packed import _fit

    gen = torch.Generator().manual_seed(93)
    codes = torch.ones(2, 1, 128)
    scales = torch.ones(2, 1)
    x = torch.randn(8, 128, generator=gen)
    probe = torch.randn(4, 128, generator=gen)
    delta = codes * 0.1
    args = (codes, scales, codes, delta, x, delta.flatten(1) @ x.T)
    limit = torch.tensor(5.0)
    for ridge in (0.01, 4.0):
        expected = _fit(*args, ridge, limit, "hybrid")
        target = probe @ (codes * expected[..., None] - codes).flatten(1).T
        stats = {}
        fitted = _fit(
            *args, 0.1, limit, "hybrid", validation=(probe, target), stats=stats
        )
        assert stats["hybrid_ridge"] == ridge
        assert torch.equal(fitted, expected)


def test_response_hybrid_compares_decoded_writes_to_original_request():
    gen = torch.Generator().manual_seed(42)

    def rand(*shape):
        return torch.randn(*shape, generator=gen)

    writer = SimpleNamespace(matrix=SimpleNamespace(rotate=lambda x: x),
                             examples=rand(24, 512), probes=rand(8, 512))
    base = rand(12, 4, 128).sign()
    scales = torch.ones(12, 4)
    u, v = rand(12, 2), rand(2, 512)
    delta = (u @ v).view_as(base)
    ridges = dict(RIDGES, bounded_scales=.1)
    assert "response_hybrid" in methods(ridges)

    def fit(name, factor=1.0):
        return project(writer, base, scales, delta * factor, u * factor, v,
                       name, ridges, .4, 7)

    for size, factors in [(.2, [1., .9, 1.1, 1.2]), (.39, [1., .9])]:
        u *= size * base.norm() / delta.norm()
        delta = (u @ v).view_as(base)
        goal = writer.probes @ delta.flatten(1).T
        choices = {}
        for factor in factors:
            t, d, _ = fit("hybrid", factor)
            out = writer.probes @ (t * d[..., None] - base).flatten(1).T
            choices[factor] = float((out - goal).square().sum()), t, d
        best = min(choices, key=lambda k: choices[k][0])
        t, d, stats = fit("response_hybrid")
        assert stats["response_factor"] == best
        assert set(stats["response_errors"]) == set(map(str, factors))
        assert torch.equal(t, choices[best][1]) and torch.equal(d, choices[best][2])
        assert (t * d[..., None] - base).norm() <= .4 * base.norm()


def test_response_hybrid_scheduled_after_ordinary_hybrid():
    ridges = dict(RIDGES, bounded_scales=.1)
    rows = [
        dict(trial=i, parameters={"source": 1}, projection=method,
             compliance_rate=.5, kl_divergence=.05)
        for i, method in enumerate(("probe_fit", "probe_reconstruct", "hybrid"))
    ]
    params, attrs = projection_control(rows, ridges, .1)
    assert params == dict(source=1, projection="response_hybrid")
    assert attrs["parent_trial"] == 0


def test_row_hybrid_replay_and_cap():
    from heretic.modifiers.raven_packed import _round, _row_round

    rng = torch.Generator().manual_seed(31)
    rand = lambda *shape: torch.randn(*shape, generator=rng)
    scales = rand(12, 4).abs().half().float()
    codes = rand(12, 4, 128).round().clamp(-1, 1)
    base = codes * scales[..., None]
    delta = rand(*base.shape) * 0.04
    x = rand(9, 512)
    desired = delta.flatten(1) @ x.T
    limit = base.norm() * 0.4
    rounded, fallback = _row_round(codes, scales, base + delta, limit, 31, x, desired)
    assert not fallback
    def loss(t):
        return (((t - codes) * scales[..., None]).flatten(1) @ x.T - desired).square().sum(1)

    trials = [_round(codes, scales, base + delta, limit, 31 + 1000*i, False) for i in range(4)]
    torch.testing.assert_close(loss(rounded), torch.stack(list(map(loss, trials))).amin(0))
    writer = SimpleNamespace(matrix=SimpleNamespace(rotate=lambda x: x), examples=x, probes=rand(5, 512))
    for cap in (0.4, 0.01):
        args = writer, base, scales, delta, None, None, "row_hybrid", RIDGES, cap, 31
        t, d, stats = project(*args)
        t2, d2, _ = project(*args)
        assert torch.equal(t, t2) and torch.equal(d, d2)
        assert stats["selected"] == "row_hybrid"
        assert (t * d[..., None] - base).norm() <= cap * base.norm()


def test_row_round_falls_back_when_individually_best_rows_exceed_cap(monkeypatch):
    from heretic.modifiers import raven_packed

    base = torch.zeros(2, 1, 128)
    a, b = base.clone(), base.clone()
    a[0, 0, 0] = b[1, 0, 0] = 1
    draws = iter((a, b, a, b))
    monkeypatch.setattr(raven_packed, "_round", lambda *args: next(draws))
    t, fallback = raven_packed._row_round(
        base, torch.ones(2, 1), a+b, torch.tensor(1.), 0, torch.ones(1, 128), torch.ones(2, 1)
    )
    assert fallback and torch.equal(t, a)
