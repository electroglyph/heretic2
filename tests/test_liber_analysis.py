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


@pytest.mark.parametrize("first,stop", [(0, 1), (0, 2), (3, 10), (0, 24)])
def test_width_first_preserves_all_windows(first, stop):
    from heretic.modifiers.liber_dense import _suggest_window

    middle = (first + stop) // 2
    expected = {(i, j) for i in range(first, middle + 1)
                for j in range(middle + 1, stop + 1)}
    actual = set()
    for width in range(1, stop - first + 1):
        starts = []
        for index in range(101):
            trial = SimpleNamespace(suggest_int=lambda *args: width,
                                    suggest_float=lambda *args: index / 100)
            start, end = _suggest_window(trial, first, stop, True)
            assert end - start == width
            actual.add((start, end))
            starts.append(start)
        assert starts == sorted(starts)
    assert actual == expected


@pytest.mark.parametrize("model_type,mode,width_first", [
    ("lfm3", "auto", True), ("other", "auto", False),
    ("lfm3", "endpoints", False), ("other", "width_first", True),
])
def test_liber_window_sampling_and_replay(model_type, mode, width_first):
    from optuna.trial import FixedTrial
    from heretic.modifiers.liber import LiberARA, LiberParameters, Settings

    model = SimpleNamespace(get_layers=lambda: range(24),
                            model=SimpleNamespace(config=SimpleNamespace(model_type="renamed",
                                layer_types=["conv", "sliding_attention"] if model_type=="lfm3" else ["full_attention"])))
    modifier = object.__new__(LiberARA)
    modifier.settings = Settings(window_sampling=mode)
    modifier.good_prompts = modifier.bad_prompts = [None]
    modifier.r_planes = torch.empty(25, 4)
    modifier._scan_specs = {12: {0: {"leaky": True}}}
    modifier._writer_list = lambda model, layers, li: [torch.nn.Linear(4, 4)] if li == 12 else []
    params = (dict(window_width=5, window_position=0.5) if width_first
              else dict(start_layer_index=8, end_layer_index=13))
    trial = FixedTrial(dict(**params, gamma=0.5, lambda_preserve=0.7, top_atom_fraction=0.1))
    result = modifier.suggest_parameters(SimpleNamespace(get_model=lambda: model), trial)
    assert (result.start_layer_index, result.end_layer_index) == ((11, 16) if width_first else (8, 13))
    assert LiberParameters.from_dict(result.to_dict()) == result


def test_dense_sampling_and_legacy_replay():
    from heretic.modifiers.liber import LiberParameters
    from heretic.modifiers.liber_dense import MAX_DENSE_OVERCORRECTION

    def maximum(name, low, high, **kwargs):
        return high

    trial = SimpleNamespace(suggest_int=maximum, suggest_float=maximum)
    params = suggest_liber_parameters(trial, 0, 24, 16, 16)
    assert params["overcorrect_weight"] == MAX_DENSE_OVERCORRECTION < 1
    assert LiberParameters.from_dict(params).slice_norm
    params.pop("slice_norm")
    params["overcorrect_weight"] = 1.2
    old = LiberParameters.from_dict(params)
    assert not old.slice_norm and old.overcorrect_weight == 1.2


@pytest.mark.parametrize("batch", [8, 32])
def test_slice_norm_keeps_other_columns_and_matches_projected_loss(batch):
    from heretic.modifiers.liber_dense import optimize_sliced_matching, _knn_mean_distances

    torch.manual_seed(13)
    w = torch.randn(16, 32)
    idx = torch.tensor([1, 3, 4, 11, 23, 29])
    w[0, idx] = 0
    mask = torch.ones(32, dtype=torch.bool)
    mask[idx] = False
    good, bad = torch.randn(2, batch, 32)
    bias = torch.randn(16)
    yg, yb = good @ w.T + bias, bad @ w.T + bias
    details = {}
    updated = optimize_sliced_matching(w, good, bad, yg, yb, idx, .8, .4, .65,
                                       3, 4, 2, bias=bias, diagnostics=details, slice_norm=True)
    assert torch.equal(w[:, mask], updated[:, mask])
    assert torch.equal(w[0], updated[0])
    assert not torch.equal(w, updated)
    torch.testing.assert_close(updated.norm(dim=1), w.norm(dim=1))
    torch.testing.assert_close(updated[:, idx].norm(dim=1), w[:, idx].norm(dim=1))
    pred_g, pred_b = good @ updated.T + bias, bad @ updated.T + bias
    loss = .8 * (pred_g - yg).square().mean() + .4 * (
        _knn_mean_distances(pred_b, yg, 3).mean() - .65 * _knn_mean_distances(pred_b, yb, 3).mean())
    assert float(loss) < details["initial_loss"]


def test_dense_budget_replay_and_projection():
    from heretic.modifiers.liber import LiberParameters
    from heretic.modifiers.liber_dense import _limit_slice

    def maximum(name, low, high, **kwargs):
        return high

    trial = SimpleNamespace(suggest_int=maximum, suggest_float=maximum)
    for dense in (True, False):
        args = suggest_liber_parameters(trial, 0, 24, 16, 16, lambda *_: (dense, True))
        assert LiberParameters.from_dict(args).to_dict() == args
        for key in ("limit_displacement", "overcorrect_decay", "displacement_penalty"):
            assert bool(args.pop(key)) == dense
        legacy = LiberParameters.from_dict(args)
        assert not (legacy.limit_displacement or legacy.overcorrect_decay or legacy.displacement_penalty)

    base = torch.tensor([[3., 0.], [0., 0.], [1., 0.], [1., 0.]])
    proposal = torch.tensor([[0., 3.], [0., 0.], [-1., 0.], [1., 0.]])
    norms = base.norm(dim=1, keepdim=True)
    limited = _limit_slice(base, proposal, norms, torch.tensor(.4))
    torch.testing.assert_close(limited.norm(dim=1, keepdim=True), norms)
    torch.testing.assert_close(limited[1:], base[1:])
    torch.testing.assert_close((limited[0] - base[0]).norm(), .4 * (proposal[0] - base[0]).norm())


def test_dense_budget_measures_accepted_edit():
    from heretic.modifiers.liber_dense import optimize_sliced_matching

    torch.manual_seed(71)
    w = torch.randn(16, 32)
    xg, xb = torch.randn(2, 32, 32)
    idx = torch.arange(12)
    args = (w, xg, xb, xg @ w.T, xb @ w.T, idx, .5, 1., .9, 3, 4, 1)
    opts = dict(slice_norm=True, window_width=40, displacement_penalty=.02, overcorrect_decay=.2)
    details = {}
    proposal = optimize_sliced_matching(*args, **opts, diagnostics=details)
    change = float((proposal - w).norm() / w.norm())
    assert details["proposed_relative_change"] == pytest.approx(change)
    assert details["effective_overcorrect"] == pytest.approx(.9 / (1 + .2 * (change / details["relative_budget"])**2))
    assert details["displacement_cost"] > 0
    for key in ("displacement_penalty", "overcorrect_decay"):
        assert not torch.equal(proposal, optimize_sliced_matching(*args, **{**opts, key: 0.}))
    opts.update(window_width=400, limit_displacement=True, displacement_penalty=0., overcorrect_decay=0.)
    limited = optimize_sliced_matching(*args, **opts, diagnostics=details)
    assert details["proposed_relative_change"] > details["relative_budget"]
    assert float((limited - w).norm() / w.norm()) == pytest.approx(details["relative_budget"], rel=1e-5)
    torch.testing.assert_close(limited.norm(dim=1), w.norm(dim=1))
    assert torch.equal(limited[:, 12:], w[:, 12:])
    assert torch.equal(limited, optimize_sliced_matching(*args, **opts))


def test_projected_router_kl_and_gradient():
    from heretic.modifiers.liber_routing import router_kl

    torch.manual_seed(15)
    delta, gain, weight, logits = [torch.randn(*size, dtype=torch.double)
                                   for size in [(5, 7), (5, 7), (13, 7), (5, 13)]]
    delta.requires_grad_()
    logp = logits.log_softmax(-1)
    result = router_kl(delta, gain, weight, logp, logp.exp())
    shifted = logits + (delta * gain) @ weight.T
    expected = torch.nn.functional.kl_div(shifted.log_softmax(-1), logp.exp(), reduction="batchmean")
    torch.testing.assert_close(result, expected)
    torch.testing.assert_close(torch.autograd.grad(result, delta)[0],
                               torch.autograd.grad(expected, delta)[0])


def test_multi_position_preservation_and_router_control():
    from heretic.modifiers.liber_dense import optimize_sliced_matching
    from heretic.modifiers.liber_routing import RouterReference

    torch.manual_seed(71)
    w = torch.randn(16, 32)
    xg, xb = torch.randn(2, 32, 32)
    idx = torch.arange(12)
    inputs = torch.randn(18, 32)
    mask = torch.arange(18) >= 6
    gate = torch.randn(12, 16, requires_grad=True)
    ref = RouterReference(inputs, mask, 2, torch.rand(18, 16), torch.randn(18, 12), gate)
    args = (w, xg, xb, xg @ w.T, xb @ w.T, idx, .5, 1., .9, 3, 4, 1)
    plain = optimize_sliced_matching(*args, slice_norm=True)
    metrics, control = {}, {}
    multi = optimize_sliced_matching(*args, slice_norm=True, routing=ref, diagnostics=control)
    edited = optimize_sliced_matching(*args, slice_norm=True, routing=ref, router_weight=10., diagnostics=metrics)
    assert not torch.equal(plain, multi)
    assert metrics["projected_router_kl"] < control["projected_router_kl"]
    assert gate.grad is None
    assert torch.equal(edited[:, 12:], w[:, 12:])
    assert metrics["interior_mse"] == pytest.approx(float((inputs[mask] @ (edited - w).T).square().mean()))
    final = RouterReference(inputs, mask, None, None, None, None)
    assert torch.equal(multi, optimize_sliced_matching(*args, slice_norm=True, routing=final, router_weight=10.))
    with pytest.raises(ValueError, match="calibration"):
        optimize_sliced_matching(*args, slice_norm=True, router_weight=10.)


def test_dense_stall_retry_bfloat16():
    from heretic.modifiers.liber_dense import optimize_sliced_matching

    torch.manual_seed(0)
    w = (torch.randn(256, 256) / 16).bfloat16().float()
    g, b = torch.randn(1000, 256) * .15, torch.randn(520, 256) * .15
    args = (w, g, b, (g @ w.T).bfloat16().float(), (b @ w.T).bfloat16().float(), torch.arange(24))
    opts = dict(slice_norm=True, window_width=10, displacement_penalty=.02,
                limit_displacement=True, overcorrect_decay=.2, deployment_dtype=torch.bfloat16)

    def fit(strength, retry):
        info = {}
        result = optimize_sliced_matching(*args, .75, strength, .2, 8, 8, 5,
                                          diagnostics=info, retry_stalled=retry, **opts)
        return result, info

    assert torch.equal(fit(.00012, False)[0], w)
    result, info = fit(.00012, True)
    assert info["retry_attempted"] and info["retry_accepted"] and info["retry_loss_delta"] < 0
    assert torch.equal(result[:, 24:], w[:, 24:])
    result = result.bfloat16().float()
    assert 0 < (result - w).norm() <= info["relative_budget"] * w.norm()
    moving, info = fit(.1, True)
    assert not info["retry_attempted"] and torch.equal(moving, fit(.1, False)[0])
    args = (w, g, b, g @ w.T, b @ w.T, torch.arange(24))
    stationary, info = fit(0., True)
    assert torch.equal(stationary, w) and info["retry_attempted"] and not info["retry_accepted"]


@pytest.mark.parametrize("step", [1e-6, float("nan"), float("inf")])
def test_retry_rejects_rounded_noop_and_nonfinite(monkeypatch, step):
    from heretic.modifiers import liber_dense

    attempts = []

    class ForcedStep:
        def __init__(self, factors, **kwargs):
            self.b = factors[1]
            attempts.append(self)

        def zero_grad(self, **kwargs):
            pass

        def step(self, closure):
            with torch.enable_grad():
                closure()
            if len(attempts) == 2:
                self.b.fill_(step)

    monkeypatch.setattr(liber_dense, "LBFGS", ForcedStep)
    w = torch.ones(4, 4)
    g, b = torch.eye(4), torch.eye(4) * 2
    info = {}
    result = liber_dense.optimize_sliced_matching(
        w, g, b, g @ w.T, b @ w.T, torch.arange(3), .75, .001, .2, 2, 2, 1,
        slice_norm=True, limit_displacement=True, retry_stalled=True,
        deployment_dtype=torch.bfloat16, diagnostics=info)
    assert len(attempts) == 2 and torch.equal(w, result)
    assert info["retry_attempted"] and not info["retry_accepted"]
    assert info["retry_loss_delta"] in (None, 0.)
