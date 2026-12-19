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


@triton.jit
def _gdp(
    Q,
    K,
    V,
    BETA,
    DECAY,
    STATE,
    OUT,
    T,
    H: tl.constexpr,
    P: tl.constexpr,
    D: tl.constexpr,
    F: tl.constexpr,
):
    bh = tl.program_id(0)
    k = tl.arange(0, D)
    v = tl.program_id(1) * 16 + tl.arange(0, 16)
    offsets = (bh * F + v[:, None]) * D + k[None, :]
    state = tl.load(STATE + offsets)
    for t in range(T):
        i = (bh // H * T + t) * H + bh % H
        state = state * tl.load(DECAY + i)
        for j in tl.static_range(P):
            a = i * P + j
            key = tl.load(K + a * D + k)
            val = tl.load(V + a * F + v)
            error = val - tl.sum(state * key[None, :], 1)
            state = state + (error * tl.load(BETA + a))[:, None] * key[None, :]
        query = tl.load(Q + i * D + k)
        tl.store(OUT + i * F + v, tl.sum(state * query[None, :], 1))
    tl.store(STATE + offsets, state)


def recurrent(q, k, v, beta, decay, state):
    b, t, h, d = q.shape
    p, f = v.shape[-2:]
    output = q.new_empty(b, t, h, f)
    _gdp[(b * h, f // 16)](
        q.contiguous(),
        k.contiguous(),
        v.contiguous(),
        beta.contiguous(),
        decay.contiguous(),
        state,
        output,
        t,
        h,
        p,
        d,
        f,
    )
    return output
