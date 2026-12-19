# SPDX-License-Identifier: AGPL-3.0-or-later
"""Grouped linear projection from native MXFP4 expert buffers."""

import torch
import triton
import triton.language as tl


@triton.jit
def _linear(
    X,
    W,
    S,
    Y,
    ORDER,
    ENDS,
    TILES,
    EXPERT,
    LUT,
    N: tl.constexpr,
    K: tl.constexpr,
    DUP: tl.constexpr,
    M: tl.constexpr,
    B: tl.constexpr,
    E: tl.constexpr,
):
    tile = tl.program_id(0)
    if tile >= tl.load(TILES + E):
        return
    e = tl.load(EXPERT + tile).to(tl.int64)
    start = tl.load(ENDS + e)
    stop = tl.load(ENDS + e + 1)
    first = tl.load(TILES + e)
    rows = start + (tile - first) * M + tl.arange(0, M)
    dest = tl.load(ORDER + rows, rows < stop, 0)
    cols = tl.program_id(1) * B + tl.arange(0, B)
    wrow = e * N + cols
    acc = tl.full((M, B), 0.0, tl.float32)
    for step in range(K // 64):
        k = step * 64 + tl.arange(0, 64)
        x = tl.load(
            X + (dest // DUP)[:, None] * K + k[None, :], rows[:, None] < stop, 0.0
        )
        raw = tl.load(W + wrow[:, None] * (K // 2) + k[None, :] // 2)
        nibble = (raw >> ((k[None, :] % 2) * 4)) & 15
        code = tl.load(LUT + nibble)
        exp = tl.load(S + wrow[:, None] * (K // 32) + k[None, :] // 32)
        w = (code * tl.exp2(exp.to(tl.float32) - 127.0)).to(tl.bfloat16)
        acc = tl.dot(x, tl.trans(w), acc)
    tl.store(Y + dest[:, None] * N + cols[None, :], acc, rows[:, None] < stop)


def routing(ids, experts):
    ids, order = ids.flatten().sort()
    ends = torch.searchsorted(ids, torch.arange(experts + 1, device=ids.device))
    m = 16
    tiles = torch.nn.functional.pad(((ends.diff() + m - 1) // m).cumsum(0), (1, 0))
    count = min(ids.numel(), experts + ids.numel() // m)
    owners = torch.searchsorted(
        tiles[1:], torch.arange(count, device=ids.device), right=True
    )
    return order, ends, tiles, owners, m


def project(x, weight, scales, route, lut, repeat):
    order, ends, tiles, owners, m = route
    n, k = weight.size(1), x.size(-1)
    if n % 64 or k % 64 or x.dtype != torch.bfloat16:
        raise ValueError("Unsupported grouped MXFP4 projection")
    output = x.new_empty(len(order), n)
    _linear[(len(owners), n // 64)](
        x.contiguous(),
        weight,
        scales,
        output,
        order,
        ends,
        tiles,
        owners,
        lut,
        n,
        k,
        repeat,
        m,
        64,
        len(tiles) - 1,
    )
    return output
