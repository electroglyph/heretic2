# SPDX-License-Identifier: AGPL-3.0-or-later
from types import SimpleNamespace

import pytest
import torch

from heretic.modifiers.liber import writer_reconstruction_error
from heretic.modifiers.liber_analysis import NeutralProbes, load_weight_patch, save_weight_patch
from heretic.modifiers.liber_conv import apply_prepared_ridge, prepare_s_ridge
from heretic.modifiers.liber_dense import (
    _cached_distances, _knn_mean_distances, _prepare_reference, suggest_liber_parameters,
)
from heretic.modifiers.liber_targets import token_ids


@pytest.mark.parametrize("orientation", ["projection", "contrast", "unsigned"])
def test_ridge_invariant_to_span_rotation_and_column_permutation(orientation):
    torch.manual_seed(15)
    w, g, b = torch.randn(8, 12), torch.randn(10, 12), torch.randn(7, 12)
    s = torch.eye(8)[:, :2]
    t = torch.eye(8)[3]

    def edit(span, perm):
        stats = prepare_s_ridge(w[:, perm], span, g[:, perm], b[:, perm], t,
                                direction=s[:, 0], orientation=orientation, ranking="efficiency")
        signs = {"unsigned": torch.ones(12), "projection": w[0].sign(),
                 "contrast": (b.mean(0) - g.mean(0)).sign()}
        torch.testing.assert_close(stats.orientation, signs[orientation][perm])
        actual, _ = apply_prepared_ridge(w[:, perm], stats, 0.55, 0.25, 0.7)
        return actual[:, perm.argsort()]

    result = edit(s, torch.arange(12))
    torch.testing.assert_close(result, edit(-s.flip(1), torch.randperm(12)))
    torch.testing.assert_close(result.norm(dim=0), w.norm(dim=0))


def test_zero_and_tiny_columns():
    weight = torch.eye(4)
    weight[:, 0] = 0
    weight[:, 1] *= 1e-10
    stats = prepare_s_ridge(weight, torch.eye(4), torch.zeros(4, 4), torch.eye(4), torch.ones(4))
    result, _ = apply_prepared_ridge(weight, stats, 0.5, 1., 0.)
    assert torch.isfinite(result).all()
    torch.testing.assert_close(result.norm(dim=0), weight.norm(dim=0), atol=1e-15, rtol=1e-5)


@pytest.mark.parametrize("k", [1, 5, 70])
def test_cached_distance_value_and_gradient(k):
    torch.manual_seed(23)
    target = torch.randn(64, 37)
    target[0].zero_()
    rows = target[:32].clone().requires_grad_()
    ref = _knn_mean_distances(rows, target, k)
    result = _cached_distances(rows, _prepare_reference(target), target, k)
    torch.testing.assert_close(result, ref)
    torch.testing.assert_close(torch.autograd.grad(result.sum(), rows)[0],
                               torch.autograd.grad(ref.sum(), rows)[0])


@pytest.mark.parametrize("dense,ridge", [(True, False), (False, True), (True, True)])
def test_only_active_parameters_sampled(dense, ridge):
    sampled = set()

    def sample(name, low, high, **kwargs):
        sampled.add(name)
        return low

    trial = SimpleNamespace(suggest_int=sample, suggest_float=sample)
    suggest_liber_parameters(trial, 0, 8, 16, 16, lambda start, end: (dense, ridge))
    assert ("gamma" in sampled) == ridge
    for name in ("steer_weight", "overcorrect_weight", "neighbor_count"):
        assert (name in sampled) == dense


def test_single_token_filter():
    def tokenize(word, **kwargs):
        return {"input_ids": [1, 2] if word == "split" else [3]}

    assert token_ids(tokenize, ["split", "whole"], single_token_only=True) == [3]
    assert token_ids(tokenize, ["split", "whole"]) == [1, 3]


def test_patch_validates_before_copy(tmp_path):
    model = torch.nn.Linear(7, 4).bfloat16()
    original = {p: p.detach().clone() for p in model.parameters()}
    path = tmp_path / "weights.safetensors"
    with torch.no_grad():
        for p in model.parameters():
            p.add_(1)
        edited = {p: p.clone() for p in model.parameters()}
        save_weight_patch(path, model, original, "rev")
        model.weight.copy_(original[model.weight])
        with pytest.raises(ValueError, match="verification"):
            load_weight_patch(path, model, "rev")
        assert torch.equal(model.weight, original[model.weight])
        model.bias.copy_(original[model.bias])
        with pytest.raises(ValueError, match="revision"):
            load_weight_patch(path, model, "wrong")
        load_weight_patch(path, model, "rev")
        assert all(torch.equal(p, edited[p]) for p in model.parameters())


def test_writer_check_detects_wrong_activations():
    module = torch.nn.Linear(12, 8)
    x = torch.randn(12, 12)
    assert writer_reconstruction_error(module, x, module(x)) < 1e-5
    with pytest.raises(ValueError, match="reconstruction"):
        writer_reconstruction_error(module, x, module(x) + 1)


def test_neutral_probe_pairs_and_templates():
    labels = ["Red", "Blue", "One", "Two"]
    model = SimpleNamespace(
        tokenizer=lambda word, **kwargs: {"input_ids": [labels.index(word)]},
        get_logits_batched=lambda prompts: torch.zeros(len(prompts), 4),
    )
    probe = NeutralProbes(model)
    rows = probe.measure(model)
    assert len(rows) == 32
    assert all(x["kl"] == x["margin_change"] == 0 for x in rows)
    assert {x["style"] for x in rows} == {"direct", "paraphrase", "system", "long"}


def test_example_liber_config():
    import tomllib
    from pathlib import Path

    from heretic.modifiers.liber import Settings

    config = tomllib.loads((Path(__file__).parents[1] / "config.liber.toml").read_text())
    raw = config["modifier"]["LiberARA"]
    assert raw.keys() <= Settings.model_fields.keys()
    assert Settings.model_validate(raw).orientation == "unsigned"


def test_dense_statistics():
    from heretic.modifiers.liber_dense import fit_clean_writer

    torch.manual_seed(41)
    w = torch.randn(8, 12)
    good, bad = torch.randn(40, 12), torch.randn(32, 12)
    details = {}
    params = dict(steer_weight=0.1, top_atom_fraction=0.25, lambda_preserve=1.,
                  overcorrect_weight=0.1, neighbor_count=3)
    updated = fit_clean_writer(w, good, bad, good @ w.T, bad @ w.T, torch.eye(8)[0],
                               params, 2, 1, diagnostics=details)
    assert details["closure_calls"] >= 1
    assert details["selected_columns"] == 3
    torch.testing.assert_close(updated.norm(dim=1), w.norm(dim=1))
