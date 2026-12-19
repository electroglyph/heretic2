# SPDX-License-Identifier: AGPL-3.0-or-later
"""Recurrent gated delta projection kernels."""

import triton
import triton.language as tl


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
