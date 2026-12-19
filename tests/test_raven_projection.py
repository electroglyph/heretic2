# SPDX-License-Identifier: AGPL-3.0-or-later
from types import SimpleNamespace

import pytest
import torch

from heretic.modifiers.raven_ara import Calibration
from heretic.modifiers.raven_projection import InputProjection, projected_fit


def test_projection_preserves_span_and_rejects_full_rank():
    guard = torch.tensor([[1.0, 2.0, 0.0], [2.0, 4.0, 0.0]])
    project = InputProjection(guard)
    assert len(project.axes) == 1
    inputs = torch.eye(3)
    for extra in (None, inputs[:1]):
        y = torch.tensor([[0.0], [0.0], [1.0]])
        w = projected_fit(project, inputs[:2], inputs[2:], y, 0.1, extra)
        assert w[0, 2] > 0
        torch.testing.assert_close(guard @ w.T, torch.zeros(2, 1))
        torch.testing.assert_close(w, project(w))
    with pytest.raises(ValueError, match="No unprotected"):
        InputProjection(torch.eye(3))


@pytest.mark.parametrize("kind, expected", [
    ("attention", {"attention"}),
    ("ffn", {"ffn"}),
    ("combined", {"attention", "ffn"}),
    ("routed", {"routed"}),
    ("joint_ffn", {"ffn", "routed"}),
    ("joint_combined", {"attention", "ffn", "routed"}),
])
def test_ara_projection_keeps_column_support(kind, expected):
    cal = object.__new__(Calibration)
    module = torch.nn.Linear(6, 2, bias=False)
    cal.ffn = {0: module}
    cal.routed = {0: module} if "routed" in expected else {}
    cal.connections = {}
    x = torch.eye(6)
    cal.references = lambda *_: x
    cal.inputs = lambda *_: x
    cal.goal = lambda *_: torch.arange(6.0).reshape(6, 1)
    guard = torch.ones(1, 6)
    columns = {}

    def project(k, i, c):
        columns[k] = c
        return InputProjection(guard, c)

    p = SimpleNamespace(ara=kind, ridge=0.1, local_fraction=0.0)
    cfg = SimpleNamespace(ara_ranking="gain", ara_column_fraction=0.5, ara_iterations=5)
    writes = list(
        cal.refine(
            0,
            module,
            torch.eye(2)[:, :1],
            torch.ones(1, 6),
            p,
            cfg,
            projections=project,
        )
    )
    assert len(writes) == len(expected)
    assert {w.kind for w in writes} == expected
    for w in writes:
        assert w.coeff.norm() > 0
        assert torch.count_nonzero(w.coeff) == torch.count_nonzero(
            w.coeff[:, columns[w.kind]]
        )
        torch.testing.assert_close(guard @ w.coeff.T, torch.zeros(1, 1))


def test_measured_strength_uses_only_matching_edits():
    from heretic.modifiers.raven_search import Parameters, RavenSearch

    def row(strength, kl):
        p = Parameters(1, 0.05, 2, 1, 0, 1, strength, 1, 1, 1)
        return {
            "parameters": p.to_dict(),
            "kl_divergence": kl,
            "method": "both",
            "ara_ranking": "gain",
        }

    estimate = RavenSearch.measured_strength
    a, b = row(0.5, 0.02), row(1.0, 0.04)
    assert estimate(a, b, 0.03).strength == pytest.approx(0.75)
    assert estimate(b, a, 0.06).strength == pytest.approx(1.5)
    assert estimate(a, b, 0.1).strength == pytest.approx(2)
    assert estimate(a, b, 0.04) is None
    for other in (
        row(1, 0.01),
        row(1, 0),
        row(1, float("nan")),
        row(1, 0.02),
        {**b, "method": "ordinary"},
        {**b, "evidence_id": "different"},
        {**b, "scale_ridge": .05},
        {**b, "ara_ranking": "power"},
        {**b, "parameters": {**b["parameters"], "rank": 1}},
    ):
        assert estimate(a, other, 0.03) is None


def test_primary_axis_bisector_preserves_requested_norm():
    from dataclasses import replace

    from heretic.modifiers.raven_search import Parameters, RavenSearch

    p = Parameters(1, 0.05, 2, 1, 0, 1, 1.0, 1.0, 1.0, 1.0)
    x = torch.tensor([[3.0, 0.0], [0.0, 4.0]], dtype=torch.float64)
    model = SimpleNamespace(
        stream_fit=None,
        window_amounts=lambda p: {1: p.strength},
        coefficients_for=lambda p, i: x,
    )
    q = RavenSearch.primary_axis_probe(model, p)
    y = q.strength * torch.stack([x[0], x[1] * q.secondary])
    z = x.clone()
    z[1].zero_()
    torch.testing.assert_close(x.norm(), y.norm())
    torch.testing.assert_close((x * y).sum() / x.norm(), (y * z).sum() / z.norm())
    assert q.strength > p.strength
    assert RavenSearch.primary_axis_probe(model, replace(p, rank=1)) is None
    assert RavenSearch.primary_axis_probe(model, replace(p, strength=8.0)) is None


@pytest.mark.parametrize("method", ["translation", "covariance", "quantile"])
def test_distribution_targets(method):
    from heretic.modifiers.raven import transport_targets

    x = torch.tensor(
        [[1.0, 0.0], [2.0, 4.0], [3.0, -2.0], [5.0, 3.0]], dtype=torch.double
    )
    y = torch.tensor(
        [[6.0, 9.0], [2.0, 0.0], [4.0, 3.0], [5.0, 6.0]], dtype=torch.double
    )
    z = x + transport_targets(y, x, method)
    torch.testing.assert_close(z.mean(0), y.mean(0))
    if method == "translation":
        torch.testing.assert_close(z - z.mean(0), x - x.mean(0))
    elif method == "covariance":
        torch.testing.assert_close(z.T @ z, y.T @ y)
    else:
        torch.testing.assert_close(z.sort(0).values, y.sort(0).values)
        assert torch.equal(z.argsort(0), x.argsort(0))
    singular = torch.ones_like(x)
    out = transport_targets(y, singular, method)
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out[0], out[-1])


def test_excess_transport_does_not_expand_low_variance_axes():
    from heretic.modifiers.raven import transport_targets

    x = torch.tensor([[2.0, 1.0], [2.0, -1.0], [-2.0, 1.0], [-2.0, -1.0]])
    y = x * torch.tensor([0.5, 2.0]) + 3
    z = x + transport_targets(y, x, "excess")
    torch.testing.assert_close(z[:, 0], y[:, 0])
    torch.testing.assert_close(z[:, 1], x[:, 1] + 3)
    torch.testing.assert_close(transport_targets(x, x, "excess"), torch.zeros_like(x))
