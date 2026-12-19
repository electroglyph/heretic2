# SPDX-License-Identifier: AGPL-3.0-or-later
import pytest
import torch

from heretic.raven_architectures.packed_moe import requantize, trits


def test_ternary_subranges():
    data = torch.arange(243, dtype=torch.uint8)
    expected = torch.tensor(
        [byte // 3**i % 3 - 1 for byte in range(243) for i in range(5)]
    )
    for start in range(5):
        assert torch.equal(trits(data, start, 1204), expected[start : start + 1204])


def test_requantize_only_modified_groups():
    codes = torch.arange(16, dtype=torch.uint8)
    scales = torch.tensor([0.1, 0.2], dtype=torch.float16)
    weight = ((codes.float().view(2, 8) - 127) * scales.float()[:, None]).bfloat16()
    weight[1].zero_()
    weight[1, 1] = 1
    q, s = requantize(weight, codes, scales)
    assert torch.equal(q[:8], codes[:8])
    assert s[0] == scales[0]
    assert torch.equal(((q[8:].float() - 127) * s[1]).bfloat16(), weight[1])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_fused_expert_decode():
    pytest.importorskip("triton")
    from heretic.raven_architectures.packed_decode import decode
    from heretic.raven_architectures.packed_moe import ExpertWeights

    weights = ExpertWeights.__new__(ExpertWeights)
    weights.sign = torch.arange(512, device="cuda").float() % 2 * 2 - 1
    weights.levels = torch.tensor([-0.5, -0.1, 0.3, 0.8], device="cuda")
    used = torch.arange(5, device="cuda").float().clamp_min_(1).sqrt()
    steps = (1 + weights.levels[:, None] / used).clamp_(0.125, 2)
    data = (torch.arange(1024, device="cuda") % 243).byte()
    scales = torch.linspace(0.01, 0.1, 20, device="cuda").half()
    ratio = torch.arange(320, device="cuda").byte()
    for start in range(0, 5120, 1024):
        expected = weights._unpack(data, scales, ratio, start, 1024, 512)
        actual = decode(data, scales, ratio, steps, weights.sign, start, 1024)
        assert torch.equal(actual, expected.flatten())


def test_projected_groups_export_without_second_rounding(tmp_path):
    from safetensors import safe_open
    from safetensors.torch import save_file
    from heretic.raven_architectures.packed_moe import PackedMoE, unpack_groups

    path = tmp_path / "shared.safetensors"
    save_file(
        {
            "w.q": torch.full((256,), 127, dtype=torch.uint8),
            "w.s": torch.ones(2, dtype=torch.float16),
        },
        path,
    )
    pack = PackedMoE.__new__(PackedMoE)
    f = safe_open(path, framework="pt")
    pack.where = {"w.q": [f], "w.s": [f]}
    pack.projected = {}
    target = torch.linspace(-0.3, 0.6, 256).reshape(2, 128)
    scored = pack.project("w", target)
    assert pack.export_groups("w", scored) is pack.projected["w"]
    assert torch.equal(unpack_groups(*pack.export_groups("w", scored)), scored)
    other = pack.export_groups("w", -scored)
    assert unpack_groups(*other)[0, 0] > 0
