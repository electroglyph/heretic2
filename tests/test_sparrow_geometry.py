# SPDX-License-Identifier: AGPL-3.0-or-later
import json

import pytest
import torch

from heretic.modifiers.sparrow_geometry import audit_window


def test_aligned_axes_can_write_opposite_outputs():
    changes = {
        5: torch.tensor([[2.0, 0.0], [0.0, 0.0]]),
        2: torch.tensor([[-1.0], [0.0]]),
    }
    inputs = {5: torch.eye(2), 2: torch.tensor([[1.0], [0.0]])}
    audit = audit_window(changes, inputs)
    assert audit["layers"] == [2, 5]
    assert audit["spectrum"]["singular_values"] == pytest.approx([5**0.5, 0])
    assert audit["writers"][5]["axis_alignment"] == pytest.approx(1.0)
    assert audit["writers"][5]["write_norms"] == [2.0, 0.0]
    assert audit["write_cosines"][0][1] == pytest.approx(-1.0)


@pytest.mark.parametrize("width", [1, 4, 8])
def test_window_budget_and_off_axis_noise(width):
    wanted = {
        i: torch.diag(torch.tensor([2.0, 0.0])) / width**0.5 for i in range(width)
    }
    actual = {
        i: v + torch.diag(torch.tensor([0.0, 1.0])) / width**0.5
        for i, v in wanted.items()
    }
    probes = {i: torch.eye(2) for i in wanted}
    result = audit_window(actual, probes, requested=wanted)
    assert result["requested_spectrum"]["singular_values"][0] == pytest.approx(2.0)
    assert result["norm_ratio"] == pytest.approx(5**0.5 / 2)
    assert result["requested_axis_energy"] == pytest.approx([0.8])
    assert result["writers"][0]["write_cosine"] == pytest.approx(0.8**0.5)


def test_erased_change_and_tied_axes():
    eye = {0: torch.eye(2)}
    zero = {0: torch.zeros(2, 2)}
    r = audit_window(zero, eye, requested=eye)
    assert r["norm_ratio"] == 0
    assert r["writers"][0]["weight_cosine"] is None
    assert r["write_cosines"] == [[None]]
    json.dumps(r, allow_nan=False)
    assert audit_window(eye, eye)["writers"][0]["axis_alignment"] is None
    with pytest.raises(ValueError):
        audit_window(eye, {0: torch.zeros(5, 3)})
    with pytest.raises(ValueError):
        audit_window(eye, {0: torch.full((1, 2), torch.nan)})


def test_packed_scale_and_trit_changes():
    import numpy as np

    from heretic.modifiers.ternary_geometry import packed_delta

    pack = pytest.importorskip("bonsai_trainer.codec").pack
    codes = np.ones((2, 2, 128), dtype=np.int8)
    scales = np.array([[0.25, 0], [0.5, 1]], dtype="<f2")
    original = pack(codes, scales)
    codes[0, 0, :] = -1
    codes[0, 1, :] = 0
    scales[1, 1] = 0.5
    actual = packed_delta(original, torch.from_numpy(pack(codes, scales)))
    expected = torch.zeros(2, 256)
    expected[0, :128] = expected[1, 128:] = -0.5
    torch.testing.assert_close(actual, expected)
