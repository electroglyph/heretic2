# SPDX-License-Identifier: AGPL-3.0-or-later
import json
from types import SimpleNamespace

import pytest
import torch

from heretic.modifiers.raven_native import METHODS, exchange, project
from heretic.modifiers.raven_packed import methods, projection_control


def test_native_controls_and_legacy_space():
    ridges = {"scales": 0.1, "bounded_scales": 0.1}
    old = methods(ridges, row_hybrid=True)
    space = methods(ridges, row_hybrid=True, native=True)
    assert space == (*old, *METHODS)
    rows = [
        {
            "projection": m,
            "trial": i,
            "compliance_rate": 0.5,
            "kl_divergence": 0.07,
            "parameters": {"ara": "raven"},
        }
        for i, m in enumerate(old)
    ]
    for m in METHODS:
        params, _ = projection_control(rows, ridges, 0.1, projections=space)
        assert params["projection"] == m
        rows.append(dict(rows[0], projection=m))


def test_exchange_preserves_reference_and_budget():
    codes = torch.zeros(2, 1, 128)
    x = torch.zeros(2, 128)
    x[0, :2] = 3
    x[1, :2] = torch.tensor([1.0, -1.0])
    for cap, expected in [(1.0, 0), (1.5, 1), (2.0, 2)]:
        out, count = exchange(
            codes,
            torch.ones(2, 1),
            x,
            torch.tensor([[0.0, 2.0]]).repeat(2, 1),
            torch.tensor(cap),
        )
        assert count == expected
        assert (out - codes).norm() <= cap
        assert not (out.flatten(1) @ x[0]).any()
        assert (out.flatten(1) @ x[1]).sum() == 2 * expected


def test_native_replay_and_guard_refit():
    g = torch.Generator().manual_seed(491)
    x = torch.randn(32, 512, generator=g)
    x[16:] += 0.5
    w = SimpleNamespace(matrix=SimpleNamespace(rotate=lambda t: t), examples=x)
    base = torch.randint(-1, 2, (12, 4, 128), generator=g).float()
    delta = torch.randn(base.shape, generator=g) * 0.3
    extra = torch.randn(4, 3, 512, generator=g)
    for method in METHODS:
        carry = torch.ones(12, 32) if method == "block_carry" else None

        def run():
            return project(
                w,
                base,
                torch.ones(12, 4),
                delta,
                method,
                0.1,
                0.3 * base.norm(),
                carry,
                extra,
            )

        q, d, stats = run()
        assert stats == run()[2]
        json.dumps(stats, allow_nan=False)
        assert d.dtype == torch.float16 and d.min() >= 0
        assert (q * d[..., None] - base).norm() <= 0.3 * base.norm()
        if method != "block_contrast":
            weights = torch.tensor(stats["attempts"][-1]["weights"])
            assert len(weights) == 44 and weights[:16].max() > 1
            assert (weights[16:32] == 1).all()
            losses = [weights @ torch.tensor(a["errors"]) for a in stats["attempts"]]
            assert losses[stats["selected_attempt"]] == min(losses)


def test_reachability_retains_continuous_control(monkeypatch):
    from heretic.modifiers import raven_native
    from heretic.raven_architectures.bonsai import new_search

    mod = new_search(
        SimpleNamespace(),
        {"modifier": {"RavenSearch": {"probe_per_group": 2}}},
        scale_projections={"scales": 0.1},
        max_relative_norm=0.4,
        seed=1,
        native=True,
    )
    mod.modules = {i: i for i in range(3)}
    mod.radius = 2
    mod.norms = dict.fromkeys(mod.modules, 100.0)
    mod.max_rank = 1
    mod.bases = {0: torch.eye(1)}
    mod.ridges = [0.05]
    mod.bank = {(0, 0.05, i): torch.ones(1, 1) for i in mod.modules}
    x = {i: torch.tensor([i * 0.1, i * 0.1, 1.0, 1.0])[:, None] for i in mod.modules}
    monkeypatch.setattr(
        raven_native, "reachability", lambda i, _: {"quality": [0.1, 0.8, 0.9][i]}
    )
    mod._screen_windows(x, {0: torch.ones(2, 1)}, shortlist=2)
    singles = [c["parameters"]["center"] for c in mod.nominees if c["bucket"] == 1]
    assert singles == [2, 0]
    assert len(mod.discovery["block_windows"]) == 6
    json.dumps(mod.discovery, allow_nan=False)


def test_exchange_skips_unaffordable_pairs():
    x = torch.zeros(1, 128)
    x[0, :2] = torch.tensor([1.0, -1.0])
    result, count = exchange(
        torch.zeros(3, 1, 128),
        torch.tensor([[1.0], [2.0], [1.0]]),
        x,
        torch.tensor([[10.0], [12.0], [2.0]]),
        torch.tensor(3.0),
    )
    assert count == 2
    assert result.abs().sum((1, 2)).tolist() == [2, 0, 2]


@pytest.mark.parametrize("preserve", [False, True])
def test_bonsai_cold_rebuild_and_warm_restore(tmp_path, monkeypatch, preserve):
    from heretic.raven_architectures import bonsai

    monkeypatch.setattr(
        bonsai, "fit_cache", lambda key: tmp_path / "cached.safetensors"
    )
    writer = SimpleNamespace(
        matrix=SimpleNamespace(tensor=SimpleNamespace(name="out")),
        examples=torch.ones(4, 1),
        probes=torch.ones(4, 1),
    )
    model = SimpleNamespace(
        writers={0: writer},
        model=SimpleNamespace(source=SimpleNamespace(digest=lambda: "stock")),
    )
    ctx = SimpleNamespace(get_model=lambda: model)
    kl = SimpleNamespace(prompts=[], _baseline_logprobs=torch.ones(1))
    compliance = SimpleNamespace(rows=[])

    def search():
        return bonsai.new_search(
            SimpleNamespace(),
            {"modifier": {"RavenSearch": {"probe_per_group": 2, "ara": False}}},
            scale_projections={"scales": 0.1},
            max_relative_norm=0.4,
            seed=1,
        )

    def calibrate(mod):
        mod.modules = model.writers
        mod.radius = 0
        mod.norms = {0: 100.0}
        mod.max_rank = 1
        mod.bases = {0: torch.eye(1)}
        mod.ridges = [0.05]
        mod.bank = {(0, 0.05, 0): torch.ones(1, 1)}
        mod.local_axes, mod.preservation_bank, mod.preservation_risk = {}, {}, {}
        if preserve:
            mod.preservation_bank = {
                (mode, 0, 0.05, 0): torch.full((1, 1), float(mode)) for mode in (1, 2)
            }
        mod.preservation_inputs, mod.split_agreement = {}, {}
        mod.probe_rows, mod.prompt_hashes = [], []
        mod._screen_windows(
            {0: torch.tensor([[0.0], [0.0], [1.0], [1.0]])}, {0: torch.ones(2, 1)}
        )
        mod.discovery["startup_windows"] = []

    for legacy in (True, False):
        original = search()
        calibrate(original)
        if legacy:
            original.discovery.pop("preservation_modes")
        digest = bonsai.write_evidence(tmp_path, original, ctx, compliance, kl)

        def restore(mod):
            return bonsai.restore_fit(
                tmp_path.joinpath, digest, mod, model, kl, compliance
            )

        rebuilt = search()
        info = restore(rebuilt)
        assert info is None
        torch.testing.assert_close(
            rebuilt.preservation_bank, original.preservation_bank
        )
        (tmp_path / "cached.safetensors").unlink()
        cold = search()
        info = restore(cold)
        calibrate(cold)
        assert json.loads(json.dumps(cold.discovery)) == info["discovery"]
        bonsai.validate_rebuild(cold, dict(info, discovery=dict(info["discovery"], strength=9)))
        with pytest.raises(RuntimeError, match="prompt order"):
            bonsai.validate_rebuild(cold, dict(info, calibration_prompt_ids=[["changed"]]))
        with pytest.raises(RuntimeError, match="writer mismatch"):
            bonsai.validate_rebuild(cold, dict(info, writers={}))
        with pytest.raises(RuntimeError, match="search space"):
            bonsai.validate_rebuild(cold, dict(info, radius=1))
        assert bonsai.write_evidence(tmp_path, cold, ctx, compliance, kl) == digest
