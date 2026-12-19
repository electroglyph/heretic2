# SPDX-License-Identifier: AGPL-3.0-or-later
"""Fuse base-3 unpacking, grouped scaling and sign flips before the FP32 rotation."""

import torch
import triton
import triton.language as tl


@triton.jit
def _decode(data, scale, ratio, steps, signs, out, start, width: tl.constexpr):
    # Shards start on byte boundaries, individual experts generally don't.
    group = tl.program_id(0) * 256 + tl.arange(0, 256)
    offset = start + group * 4
    byte = offset // 5
    lo = tl.load(data + byte).to(tl.int32)
    hi = tl.load(data + byte + 1, mask=offset % 5 >= 2, other=0).to(tl.int32)
    shift = offset % 5
    divisor = tl.where(
        shift < 2,
        tl.where(shift == 0, 1, 3),
        tl.where(shift == 2, 9, tl.where(shift == 3, 27, 81)),
    )
    packed = (lo + hi * 243) // divisor
    a = packed % 3 - 1
    b = packed // 3 % 3 - 1
    c = packed // 9 % 3 - 1
    d = packed // 27 % 3 - 1
    used = a * a + b * b + c * c + d * d
    code = (tl.load(ratio + offset // 16).to(tl.int32) >> ((group % 4) * 2)) & 3
    step = tl.load(steps + code * 5 + used)
    factor = tl.load(scale + offset // 256).to(tl.float32) * step
    digits = (a, b, c, d)
    for i in tl.static_range(4):
        pos = group * 4 + i
        tl.store(out + pos, digits[i] * factor * tl.load(signs + pos % width))


def decode(data, scale, ratio, steps, signs, start, count):
    out = torch.empty(count, device=data.device, dtype=torch.float32)
    with torch.cuda.device(data.device):
        _decode[(count // 1024,)](
            data, scale, ratio, steps, signs, out, start, signs.numel(), num_warps=4
        )
    return out
