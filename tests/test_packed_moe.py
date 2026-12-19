# SPDX-License-Identifier: AGPL-3.0-or-later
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
