# SPDX-License-Identifier: AGPL-3.0-or-later
from types import SimpleNamespace

import pytest
import torch

from heretic.modifiers.liber import LiberParameters
from heretic.modifiers.liber_joint import JointResiduals, JointSlice, preserve_window


def test_joint_window_measures_combined_edits_and_cleans_hooks():
    layers = torch.nn.ModuleList([torch.nn.Linear(2, 2, bias=False) for _ in range(3)])

    class Raw(torch.nn.Module):
        def get_input_embeddings(self):
            return layers[0]

        def forward(self, input_ids, **kwargs):
            x = input_ids
            for layer in layers:
                x = layer(x)
            return x

    ref = JointResiduals.__new__(JointResiduals)
    ref.raw, ref.layers = Raw(), layers
    ref.batches = [({"input_ids": torch.eye(2)[None], "attention_mask": torch.ones(1, 2)},
                    (torch.tensor([0, 0]), torch.tensor([0, -1])))]
    with torch.no_grad():
        for layer in layers:
            layer.weight.copy_(torch.eye(2))
        ref.base = ref._capture(range(3))
        layers[0].weight.mul_(2)
        layers[1].weight.mul_(.5)
        layers[2].weight.mul_(3)
        assert ref.drift(1) == 1
        assert ref.drift(2) == 0
        assert ref.drift(3) == 2
        layers[1].weight.fill_(float("nan"))
        with pytest.raises(FloatingPointError):
            ref.drift(2)
        assert all(not layer._forward_hooks for layer in layers)


@pytest.mark.parametrize("drifts, expected", [([.1], 1.), ([.6, .4, .5], .5), ([.6, .7, .8], 1.)])
def test_joint_scale_replays_best_verified_candidate(drifts, expected):
    base = torch.tensor([[3., 4., 8.]])
    proposal = torch.tensor([[4., 3., 8.]])
    weight = proposal.clone()
    item = JointSlice(weight, base, torch.tensor([0, 1]), proposal, None)
    params = LiberParameters(0, 2, 0., 1., .1, .5, slice_norm=True, joint_scale=None)
    values = iter(drifts)
    info = preserve_window([item], params, SimpleNamespace(drift=lambda end: next(values)), .3)
    assert len(info["measurements"]) == len(drifts)
    assert params.joint_scale == expected
    assert weight[0, 2] == base[0, 2]
    torch.testing.assert_close(weight.norm(), base.norm())
    assert (weight - base).norm() <= (proposal - base).norm()
    saved = weight.clone()
    weight.copy_(proposal)
    preserve_window([item], LiberParameters.from_dict(params.to_dict()), None, .3)
    assert torch.equal(weight, saved)
    old = params.to_dict()
    old.pop("joint_scale")
    assert LiberParameters.from_dict(old).joint_scale == 1.


def test_selective_attenuation_measures_cancellation_and_replays_json():
    import json

    layers = torch.nn.ModuleList([torch.nn.Linear(2, 2, bias=False) for _ in range(3)])

    class Raw(torch.nn.Module):
        def get_input_embeddings(self):
            return layers[0]

        def forward(self, input_ids, **kwargs):
            for layer in layers:
                input_ids = layer(input_ids)
            return input_ids

    ref = JointResiduals.__new__(JointResiduals)
    ref.raw, ref.layers = Raw(), layers
    ref.batches = [({"input_ids": torch.eye(2)[None], "attention_mask": torch.ones(1, 2)},
                    (torch.tensor([0, 0]), torch.tensor([0, -1])))]
    base = torch.eye(2)
    with torch.no_grad():
        for layer in layers:
            layer.weight.copy_(base)
        ref.base = ref._capture(range(3))
        slices = []
        for i, angle in enumerate([.32, -.05], 1):
            c, s = torch.tensor(angle).cos(), torch.tensor(angle).sin()
            layers[i].weight.copy_(torch.tensor([[c, -s], [s, c]]))
            slices.append(JointSlice(layers[i].weight, base, torch.arange(2),
                                     layers[i].weight, None, layer=i))
    params = LiberParameters(1, 3, 0., 1., .1, .5, slice_norm=True, joint_scale=None)
    info = preserve_window(slices, params, ref, .35, .18)
    assert .18 < info["layer_drift"][1] < info["layer_drift"][0] < .35
    assert 0 < params.joint_scale["1"] < 1 and params.joint_scale["2"] == 1
    assert ref.drift(3) == info["measurements"][1][1] < info["measurements"][0][1]
    saved = [item.weight.clone() for item in slices]
    for item in slices:
        item.apply(1.)
    replay = LiberParameters.from_dict(json.loads(json.dumps(params.to_dict())))
    preserve_window(slices, replay, None, .35, .18)
    for item, expected in zip(slices, saved, strict=True):
        assert torch.equal(item.weight, expected)
        torch.testing.assert_close(item.weight.norm(dim=1), torch.ones(2))
    assert all(not layer._forward_hooks for layer in layers)


@pytest.mark.parametrize("profile, checks, winner", [
    ([.1, .15], [], 0),
    ([.2, .3], [.31], 0),
    ([.2, .7], [.5, .6], 1),
    ([.2, .7], [.8, .3], 2),
    ([.2, .7], [.8, .9], 0),
])
def test_selective_retains_best_measured_weights(profile, checks, winner):
    base = torch.tensor([[3., 4., 8.]])
    proposal = torch.tensor([[4., 3., 8.]])
    slices = [JointSlice(proposal.clone(), base, torch.arange(2), proposal, None, layer=i)
              for i in (4, 4, 5)]
    params = LiberParameters(4, 6, 0., 1., .1, .5, slice_norm=True, joint_scale=None)
    saved = [torch.stack([item.weight for item in slices])]

    def measure(end):
        assert end == 6
        saved.append(torch.stack([item.weight for item in slices]))
        return checks[len(saved) - 2]

    ref = SimpleNamespace(profile=lambda start, end: profile, drift=measure)
    info = preserve_window(slices, params, ref, .35, .18)
    assert len(info["measurements"]) == 1 + len(checks)
    assert params.joint_scale == info["measurements"][winner][0]
    assert torch.equal(torch.stack([item.weight for item in slices]), saved[winner])
    if checks:
        assert torch.equal(saved[1][0], saved[1][1])
        assert not torch.equal(saved[1][0], saved[1][2])
