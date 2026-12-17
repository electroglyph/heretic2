# SPDX-License-Identifier: AGPL-3.0-or-later
from types import SimpleNamespace

import torch

from heretic.modifiers.raven_ara import paired_arm
from heretic.modifiers.raven_packed import (
    methods,
    project,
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
    for name in ("stochastic", "hybrid", *RIDGES):
        params, attrs = projection_control(rows, RIDGES, 0.1)
        assert params.pop("projection") == name
        assert attrs["parent_trial"] == 2 and params == parent["parameters"]
        rows.append(dict(parent, projection=name))
    assert projection_control(rows, RIDGES, 0.1) is None
