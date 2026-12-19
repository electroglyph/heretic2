# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors
#
# LiberARA post-write mixing scan + S-span fix (experimental).
#
# Background: a per-channel affine between a write matrix and the residual
# (depthwise causal conv taps, norm weights, residual blends) rotates an
# edited output back into span(Q) — the "conv leak" (see Inkling unbound
# GATE2 §1: 19-88% of a plain removal survives). The generic fix removes
# S = span{D_k Q} (tap/weight-weighted copies of Q) instead of just Q.
#
from __future__ import annotations

from dataclasses import dataclass
from inspect import Parameter, signature
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torch import Tensor

LEAK_TOL = 0.05  # probe ratio above this means a real post-op leak


def _conv_taps(mod: nn.Module) -> Optional[List[Tensor]]:
    """Per-tap channel vectors for depthwise convs, else None."""
    if isinstance(mod, (nn.Conv1d, nn.Conv2d)):
        w = mod.weight.detach().float().cpu()
        if mod.groups == w.shape[0] and w.shape[1] == 1:
            # depthwise [C, 1, K...]: taps are per-channel vectors
            return list(w.flatten(1).unbind(1))
    return None


def _norm_vector(mod: nn.Module) -> Optional[Tensor]:
    """Learned per-channel scale of a norm module (leaks like one conv tap)."""
    w = getattr(mod, "weight", None)
    cls = type(mod).__name__.lower()
    if "norm" in cls and isinstance(w, torch.nn.Parameter) and w.ndim == 1:
        return w.detach().float().cpu().reshape(-1)
    return None


def pointwise_norm(module: nn.Module, width: int) -> bool:
    """Only replay normalizers whose statistics are local to one token."""
    # The cached probe only has the writer output. A fused normalization
    # may also consume a gate or residual, even when the argument is optional.
    try:
        (value,) = signature(module.forward).parameters.values()
    except (AttributeError, TypeError, ValueError):
        return False
    if value.kind not in (Parameter.POSITIONAL_ONLY, Parameter.POSITIONAL_OR_KEYWORD):
        return False
    if isinstance(module, (nn.LayerNorm, nn.RMSNorm)):
        return tuple(module.normalized_shape) == (width,)
    # Custom RMS normalizers typically expose a channel scale and epsilon.
    weight = getattr(module, "weight", None)
    return (
        type(module).__name__.lower().endswith("rmsnorm")
        and isinstance(weight, Tensor) and weight.shape == (width,)
        and any(hasattr(module, field) for field in ("eps", "variance_epsilon"))
        and not list(module.children())
    )


def _is_conv_like(mod: nn.Module) -> bool:
    if isinstance(mod, (nn.Conv1d, nn.Conv2d, nn.Conv3d)):
        return True
    n = type(mod).__name__.lower()
    return ("conv" in n and not isinstance(mod, nn.Linear))


def scan_post_ops(
    model: nn.Module,
    layers,
    writers_per_layer: Dict[int, List[nn.Module]],
    tokenizer,
    texts: List[str],
    batch_size: int = 1,
) -> Tuple[Dict[int, Dict[int, dict]], Dict[Tuple[int, int], object]]:
    """One-forward structural scan: which conv/norm modules consume each writer.

    Returns (specs, post_mods). specs: {layer_idx: {writer_pos: op_spec}}
    where op_spec = {"kind": "clean"|"depthwise_conv"|"norm"|"suspect",
    "taps": [[...], ...] (depthwise only), "has_bias": bool}.
    post_mods: {(layer_idx, writer_pos): the consumed module or None}.
    Only pointer-verified consumers get a concrete kind; order-only
    followers are "suspect" (recorded, never probed, never leaky).
    """
    model.eval()
    device = next(model.parameters()).device
    out_ptr: Dict[int, int] = {}
    # Live refs: freed writer outputs get their storage recycled by later
    # modules, which would false-match pointer comparison. Holding them for
    # the duration of the forward makes every match genuine dataflow.
    out_keep: Dict[int, Tensor] = {}
    con_in: Dict[Tuple[int, int], Dict[int, int]] = {}
    order: Dict[Tuple[str, int, int], int] = {}
    tick = [0]

    def w_hook(pos: int):
        def _fn(_m, _a, out):
            t = out[0] if isinstance(out, tuple) else out
            if torch.is_tensor(t):
                out_keep[pos] = t.detach()
                out_ptr[pos] = t.data_ptr()
        return _fn

    def c_hook(li: int, ci: int):
        def _fn(_m, args, kwargs):
            x = args[0] if args else next(
                (v for v in kwargs.values() if torch.is_tensor(v)), None)
            if torch.is_tensor(x):
                con_in.setdefault((li, ci), {})[x.data_ptr()] = tick[0]
                order[("conv", li, ci)] = tick[0]
                tick[0] += 1
        return _fn

    def w_order(pos: int):
        def _fn(_m, _a, _o):
            order[("writer", pos, -1)] = tick[0]
            tick[0] += 1
        return _fn

    handles = []
    conv_mods: Dict[int, List[nn.Module]] = {}
    pos_of: Dict[int, nn.Module] = {}
    pos = 0
    try:
        for li, writers in writers_per_layer.items():
            for w in writers:
                pos_of[pos] = w
                handles.append(w.register_forward_hook(w_hook(pos)))
                handles.append(w.register_forward_hook(w_order(pos)))
                pos += 1
            seen = []
            for m in layers[li].modules():
                if m is layers[li]:
                    continue
                if _is_conv_like(m) or _norm_vector(m) is not None:
                    seen.append(m)
            conv_mods[li] = seen
            for ci, m in enumerate(seen):
                handles.append(m.register_forward_pre_hook(c_hook(li, ci), with_kwargs=True))
        enc = tokenizer(texts[:batch_size], return_tensors="pt", padding=True,
                        truncation=True, return_token_type_ids=False).to(device)
        with torch.no_grad():
            model(**enc, use_cache=False)
    finally:
        for h in handles:
            h.remove()

    result: Dict[int, Dict[int, dict]] = {}
    post_mods: Dict[Tuple[int, int], object] = {}
    for li, writers in writers_per_layer.items():
        result[li] = {}
        for wi, w in enumerate(writers):
            # find global pos
            gpos = next(p for p, mod in pos_of.items() if mod is w)
            spec: dict = {"kind": "clean", "taps": [], "has_bias": False}
            for ci, m in enumerate(conv_mods.get(li, [])):
                ptrs = con_in.get((li, ci), {})
                taps = _conv_taps(m)
                nv = _norm_vector(m)
                # Both required: pointer match AND the consumer runs after
                # the writer. Either alone false-matches (recycled storage
                # from a pre-write module has the same pointer but ran
                # earlier; order-only followers consume the residual sum,
                # not the isolated write).
                written = order.get(("writer", gpos, -1), 10 ** 9)
                after = order.get(("conv", li, ci), -1) > written
                consumed = ptrs.get(out_ptr.get(gpos, -1), -1) > written
                if taps is not None and consumed:
                    spec = {"kind": "depthwise_conv",
                            "taps": [t.tolist() for t in taps],
                            "has_bias": m.bias is not None}
                    post_mods[(li, wi)] = m
                    break
                if nv is not None and consumed:
                    spec = {"kind": "norm", "taps": [nv.tolist()],
                            "has_bias": False}
                    post_mods[(li, wi)] = m
                    break
                # Runs after the writer without consuming its output tensor:
                # recorded for transparency; the probe cannot attribute a
                # post module here, so this never triggers the S-span path.
                if (taps is not None or nv is not None) and after:
                    spec = {"kind": "suspect", "taps": [],
                            "has_bias": False}
            result[li][wi] = spec
    return result, post_mods


def build_leak_span(r_unit: Tensor,
                    op_specs: List[dict]) -> Tensor:
    """Orthonormal S = span{Q, D_k Q} over all diag post-ops.

    r_unit: (D,) refusal direction. Always includes Q itself (covers
    identity/residual blends). Returns (D, k) with k <= 1 + total taps.
    """
    vecs = [r_unit.detach().float().reshape(-1)]
    for spec in op_specs:
        for tap in spec.get("taps", []):
            d = torch.as_tensor(tap, dtype=torch.float32, device=r_unit.device)
            if d.numel() == vecs[0].numel():
                vecs.append(d * vecs[0])
    M = torch.stack(vecs, dim=1)  # (D, m)
    # A dependent early tap makes the corresponding QR column arbitrary.
    # SVD retains the actual span even when later taps add new directions.
    U, values, _ = torch.linalg.svd(M, full_matrices=False)
    return U[:, values > 1e-6 * values.max()].contiguous()


@torch.no_grad()
def probe_leak(
    model: nn.Module,
    writer: nn.Module,
    post_mod: Optional[nn.Module],
    r_unit: Tensor,
    tokenizer,
    texts: List[str],
) -> float:
    """Hook-counterfactual leak ratio (no weight edits).

    Compares ||r^T z|| at post_mod's output with clean weights vs with the
    writer's r-component projected out in-hook. ~0 = clean. If post_mod is
    None the writer feeds the residual directly: returns 0.0.
    """
    if post_mod is None:
        return 0.0
    r = r_unit.detach().float().reshape(-1)
    base = post_output_projection(model, post_mod, r, tokenizer, texts[:2])
    if base < 1e-9:
        return 0.0

    def writer_replace(_m, _a, out):
        t = out[0] if isinstance(out, tuple) else out
        if torch.is_tensor(t):
            assert t.shape[-1] == r.numel(), (
                f"writer output dim {t.shape[-1]} != r dim {r.numel()}")
            y = t.detach().float()
            rd = r.to(y.device)
            proj = torch.outer(y.reshape(-1, rd.numel()) @ rd, rd)
            yn = y - proj.reshape(t.shape).to(y.dtype)
            return yn.reshape(t.shape).to(t.dtype)
        return out

    with writer.register_forward_hook(writer_replace):
        leak = post_output_projection(model, post_mod, r, tokenizer, texts[:2])
    return leak / base


@torch.no_grad()
def post_output_projection(
    model: nn.Module,
    post_mod: nn.Module,
    r_unit: Tensor,
    tokenizer,
    texts: List[str],
) -> float:
    """||r^T z|| at a post-write module's output, current weights, no edits.

    The verification primitive for S-span fixes: after removing S from the
    writer, this must read ~0. (Unlike probe_leak, which measures how much a
    *plain r-removal* would leak and is meaningless once S is removed.)
    """
    model.eval()
    device = next(model.parameters()).device
    r = r_unit.detach().float().cpu().reshape(-1)
    rec: Dict[str, list] = {}

    def post_hook(_m, _a, out):
        t = out[0] if isinstance(out, tuple) else out
        if torch.is_tensor(t):
            rec.setdefault("z", []).append(t.detach().float().cpu())

    h = post_mod.register_forward_hook(post_hook)
    try:
        enc = tokenizer(texts[:4], return_tensors="pt", padding=True,
                        truncation=True, return_token_type_ids=False).to(device)
        model(**enc, use_cache=False)
    finally:
        h.remove()
    z = torch.cat(rec["z"], dim=0)
    if isinstance(post_mod, nn.Conv1d):
        # A causal Conv1d may emit a padded tail that the caller discards.
        last = min(enc["input_ids"].shape[-1], z.shape[-1]) - 1
        z = z[:, :, last]
    elif isinstance(post_mod, nn.Conv2d):
        z = z[:, :, -1, -1]
    elif z.ndim == 3:
        if z.shape[-1] == r.numel():
            z = z[:, -1, :]
        elif z.shape[1] == r.numel():
            z = z[:, :, -1]
        else:
            raise RuntimeError(f"cannot locate channel dim in {tuple(z.shape)}")
    return float((z.reshape(-1, r.numel()) @ r).norm().item())


@torch.no_grad()
def probe_norm_outputs(post: nn.Module, outputs: Tensor, direction: Tensor) -> float:
    """Replay a pointwise norm on cached answer positions, without rerunning the decoder."""
    y = outputs.to(post.weight.device)
    r = direction.to(device=y.device, dtype=torch.float32)
    x = y.float()
    projected = (x - torch.outer(x @ r, r)).to(y.dtype)
    clean, ablated = post(torch.cat((y, projected), dim=0)).float().chunk(2)
    base = (clean @ r).norm()
    leak = (ablated @ r).norm()
    return float(torch.where(base < 1e-9, 0., leak / base))


@dataclass(frozen=True)
class RidgeStats:
    span: Tensor
    projection: Tensor
    strengths: Tensor
    good_power: Tensor
    bad_power: Tensor
    order: Tensor
    norms: Tensor
    target: Tensor
    orientation: Tensor


@torch.no_grad()
def prepare_s_ridge(W_base: Tensor, S: Tensor, Xg: Tensor, Xb: Tensor, a: Tensor,
                    *, direction: Tensor | None = None, orientation: str = "unsigned",
                    ranking: str = "power") -> RidgeStats:
    """Keep only trial-independent statistics of the original writer."""
    W = W_base.float()
    target = a.reshape(-1)
    target = target - S @ (S.T @ target)
    # Avoid amplifying roundoff when the target is entirely in the span.
    length = target.norm()
    target = torch.where(length > 1e-6 * a.norm(), target / length.clamp_min(1e-12), 0.)
    proj = S.T @ W
    strength = proj.norm(dim=0)
    mg = Xg.float().square().mean(dim=0)
    mb = Xb.float().square().mean(dim=0)
    # S is an arbitrary orthonormal basis. Its first vector has no stable
    # sign. Use the original direction for signed attribution.
    contrast = Xb.float().mean(0) - Xg.float().mean(0)
    alpha = direction.to(W) @ W if direction is not None else None
    if orientation == "contrast":
        signs = contrast.sign()
    elif orientation == "projection" and alpha is not None:
        signs = alpha.sign()
    elif orientation == "unsigned":
        signs = torch.ones_like(strength)
    else:
        raise ValueError("Invalid ridge orientation or missing direction")
    if ranking == "efficiency" and alpha is not None:
        score = contrast * alpha / (alpha.abs() * mg.sqrt()).clamp_min(1e-10)
    elif ranking == "power":
        score = mb.sqrt() * strength
    else:
        raise ValueError("Invalid ridge ranking or missing direction")
    order = score.argsort(descending=True, stable=True)
    return RidgeStats(S, proj, strength, mg, mb, order, W.norm(dim=0, keepdim=True), target, signs)


@torch.no_grad()
def apply_prepared_ridge(W_base: Tensor, stats: RidgeStats, gamma: float,
                         top_fraction: float, lambda_preserve: float,
                         preserve_col_norms: bool = True) -> Tuple[Tensor, dict]:
    """Apply a trial to the same unmodified weight used to prepare stats."""
    mb = stats.bad_power
    rho = mb / (mb + lambda_preserve * stats.good_power + 1e-8)
    width = W_base.shape[1]
    k = max(1, min(width, round(top_fraction * width)))
    beta = rho * stats.strengths * stats.orientation
    beta[stats.order[k:]] = 0
    base = W_base.float()
    W = base - stats.span @ (rho.unsqueeze(0) * stats.projection)
    W.add_(gamma * torch.outer(stats.target, beta))
    if preserve_col_norms:
        length = W.norm(dim=0, keepdim=True)
        # A fully removed nonzero column has no direction to normalize.
        W.mul_(stats.norms / length.clamp_min(1e-30))
        W = torch.where(length > 0, W, base)
    return W, {"redirect_atoms": k, "span_rank": stats.span.shape[1]}


@torch.no_grad()
def apply_s_ridge(
    W_base: Tensor,
    S: Tensor,
    Xg: Tensor,
    Xb: Tensor,
    a: Tensor,
    gamma: float,
    top_fraction: float,
    lambda_preserve: float,
    preserve_col_norms: bool = True,
) -> Tuple[Tensor, dict]:
    """Closed-form S-span ridge redirect for one 2D writer (CPU/GPU tensor op).

    Per column f: s_f = S^T d_f; rho_f = mb/(mb + lambda*mg);
    d_f -= rho_f * S s_f; top-(1-Q) by rms_b*||s_f|| get
    += gamma*rho_f*(a - S(S^T a)). Column norms restored (dim=0).
    """
    stats = prepare_s_ridge(W_base, S, Xg, Xb, a)
    return apply_prepared_ridge(W_base, stats, gamma, top_fraction,
                                lambda_preserve, preserve_col_norms)
