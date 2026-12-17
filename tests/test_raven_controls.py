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
