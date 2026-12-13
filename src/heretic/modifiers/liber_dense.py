# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors
#
# LiberARA column-sliced multi-rank LoRA for 2D writer matrices (experimental).
#
# Sliced output matching on write atoms (columns): only the top-(1-Q)
# refusal-active columns S are optimized, toward the good-output distribution
# (kNN toward good, overcorrected away from bad, ARA-style). New trials
# preserve each selected row segment's norm. Reference: heretic2 §2.1–2.3, §3.3.
#
# What did NOT survive validation (local 3090, Spark-X2.6-4B, Nov 2026):
# - Analytic -r shift target (optimize_column_sliced, removed): LBFGS stalled
#   after 1 eval from N(0, 0.01) init; even kaiming + outer steps moved weights
#   without moving refusals (0/12 flips at max steer). Formulation inert.
# - Closed-form ridge removal on bar columns: inert alone, adds nothing on top
#   of sliced matching. Dropped from the dense path (kept for the leaky path
#   via apply_s_ridge).
# - Harmlessness-basis (U_H) KL penalty: zero effect at rank 7 and rank 64,
#   w_kl 5 and 20, with and without row-norm. Dropped from the dense path.

from __future__ import annotations

import math
from typing import Tuple

import torch
from torch import Tensor
from torch.optim import LBFGS

# Beyond one, the distance difference can reward moving far from both sets.
MAX_DENSE_OVERCORRECTION = 0.95


def _slice_scale(candidate: Tensor, original_norm: Tensor) -> Tensor:
    length = candidate.norm(dim=1, keepdim=True)
    return torch.where(length > 1e-12, original_norm / length.clamp_min(1e-12), 0.)


def _knn_mean_distances(a: Tensor, b: Tensor, k: int) -> Tensor:
    """Mean distance of each row of a to its k nearest rows of b."""
    k = max(1, min(k, b.shape[0]))
    distances = torch.cdist(a, b)
    nearest, _ = distances.topk(k, dim=1, largest=False)
    return nearest.mean(dim=1)


def _prepare_reference(rows: Tensor) -> Tensor:
    # Match the matrix-multiplication layout of torch.cdist(p=2).
    squared = rows.square().sum(-1, keepdim=True)
    return torch.cat((rows, torch.ones_like(squared), squared), dim=-1).T


class _ReferenceDistance(torch.autograd.Function):
    """Euclidean distance to fixed rows with the cdist zero-distance convention."""

    @staticmethod
    def forward(ctx, rows, reference, targets):
        squared = rows.square().sum(-1, keepdim=True)
        left = torch.cat((-2 * rows, squared, torch.ones_like(squared)), dim=-1)
        distances = (left @ reference).clamp_min_(0).sqrt_()
        ctx.save_for_backward(rows, targets, distances)
        return distances

    @staticmethod
    def backward(ctx, grad):
        rows, targets, distances = ctx.saved_tensors
        scale = (grad / distances).masked_fill_(distances == 0, 0)
        return rows * scale.sum(-1, keepdim=True) - scale @ targets, None, None


def _cached_distances(rows: Tensor, reference: Tensor, targets: Tensor, k: int) -> Tensor:
    distances = _ReferenceDistance.apply(rows, reference, targets)
    return distances.topk(min(k, distances.size(1)), largest=False).values.mean(1)


def optimize_sliced_matching(
    W_base: Tensor,
    X_good: Tensor,
    X_bad: Tensor,
    Y_good: Tensor,
    Y_bad: Tensor,
    S_idx: Tensor,
    preserve_weight: float,
    steer_weight: float,
    overcorrect_weight: float,
    neighbor_count: int,
    lora_rank: int,
    n_steps: int,
    seed: int = 42,
    bias: Tensor | None = None,
    diagnostics: dict | None = None,
    slice_norm: bool = False,
) -> Tensor:
    """Sliced output-matching redirect on 2D writer matrices.

    Optimizes a low-rank update to the S columns so bad-input outputs move
    toward the good-output distribution (and away from bad outputs,
    overcorrected), while good-input outputs are preserved. Row norms are
    rescaled to the base norms (validated: halves first-token KL vs no norm).

    With slice_norm, all unselected columns stay bit-identical. The whole-row
    path is retained for old parameter records and standalone callers.
    """
    device = W_base.device
    k = S_idx.numel()
    eff_rank = max(1, min(lora_rank, k, W_base.shape[0]))
    gen = torch.Generator(device=device).manual_seed(seed)
    # Kaiming init (NOT near-zero): with B=0, near-zero A stalls strong-Wolfe
    # line search at the init point (1 eval, zero update). ARA-validated.
    A = torch.empty((eff_rank, k), device=device, dtype=torch.float32)
    torch.nn.init.kaiming_uniform_(A, a=math.sqrt(5), generator=gen)
    B = torch.zeros((W_base.shape[0], eff_rank), device=device,
                    dtype=torch.float32)
    A.requires_grad_(True)
    B.requires_grad_(True)
    with torch.no_grad():
        base_product_g = X_good @ W_base.T
        base_product_b = X_bad @ W_base.T
        row_norms = W_base.norm(dim=1, keepdim=True).clamp_min(1e-8)
        W_S = W_base[:, S_idx].contiguous()
        bar_norm_sq = (
            W_base.pow(2).sum(dim=1) - W_S.pow(2).sum(dim=1)
        ).clamp_min(0.0)
        X_good_S = X_good[:, S_idx].contiguous()
        X_bad_S = X_bad[:, S_idx].contiguous()
        if slice_norm:
            selected_norm = W_S.norm(dim=1, keepdim=True)
            selected_g = X_good_S @ W_S.T
            selected_b = X_bad_S @ W_S.T
        Y_good_dev = Y_good.to(device)
        Y_bad_dev = Y_bad.to(device)
        writer_bias = bias.detach().to(W_base) if bias is not None else None
    n_out = max(neighbor_count, 1)

    opt = LBFGS([A, B], lr=1.0, max_iter=20, history_size=10,
                line_search_fn="strong_wolfe")

    # Preserve the two independent gradient reductions and cdist's
    # small-input direct kernel. Only the target rows are constant.
    cache = min(len(Y_good_dev), len(Y_bad_dev)) > 25 and not (
        Y_good_dev.requires_grad or Y_bad_dev.requires_grad)
    if cache:
        good_ref = _prepare_reference(Y_good_dev)
        bad_ref = _prepare_reference(Y_bad_dev)

    loss_trace = []

    def closure() -> Tensor:
        opt.zero_grad(set_to_none=True)
        # Factored low-rank evaluation on the S slice only:
        #   X @ upd_full.T == (X[:, S_idx] @ A.T) @ B.T
        #   ||W_base + upd_full||_row^2 == ||W_base[:, bar_S]||_row^2 + ||W_S + B @ A||_row^2
        # Avoids materializing a full [d_out, d_in] tensor or running a dense
        # [N, d_in] @ [d_in, d_out] matmul on every L-BFGS inner evaluation.
        dW_S = B @ A
        if slice_norm:
            # X_bar W_bar.T stays fixed. A degenerate slice keeps its base value.
            scale = _slice_scale(W_S + dW_S, selected_norm).T
            correction = torch.where(scale > 0, scale - 1, 0.)
            new_good = base_product_g + selected_g * correction + ((X_good_S @ A.T) @ B.T) * scale
            new_bad = base_product_b + selected_b * correction + ((X_bad_S @ A.T) @ B.T) * scale
        else:
            eff_norms = (
                bar_norm_sq + (W_S + dW_S).pow(2).sum(dim=1)
            ).clamp_min(1e-16).sqrt()
            scale = (row_norms.squeeze(1) / eff_norms).unsqueeze(0)
            new_good = (base_product_g + (X_good_S @ A.T) @ B.T) * scale
            new_bad = (base_product_b + (X_bad_S @ A.T) @ B.T) * scale
        if bias is not None:
            new_good = new_good + writer_bias
            new_bad = new_bad + writer_bias
        loss_p = (new_good - Y_good_dev).pow(2).mean()
        if cache:
            toward = _cached_distances(new_bad, good_ref, Y_good_dev, n_out)
            away = _cached_distances(new_bad, bad_ref, Y_bad_dev, n_out)
        else:
            toward = _knn_mean_distances(new_bad, Y_good_dev, n_out)
            away = _knn_mean_distances(new_bad, Y_bad_dev, n_out)
        loss_s = toward.mean() - overcorrect_weight * away.mean()
        loss = preserve_weight * loss_p + steer_weight * loss_s
        if diagnostics is not None:
            loss_trace.append(loss.detach())
        loss.backward()
        return loss

    # Outer steps (NOT a single LBFGS call): a single strong-Wolfe call can
    # stall at the init point; outer steps converge. ARA-validated.
    for _ in range(max(n_steps, 1)):
        opt.step(closure)
    opt.zero_grad(set_to_none=True)
    with torch.no_grad():
        W_new = W_base.clone()
        candidate = W_S + (B @ A)
        if slice_norm:
            scale = _slice_scale(candidate, selected_norm)
            W_new[:, S_idx] = torch.where(scale > 0, candidate * scale, W_S)
        else:
            W_new[:, S_idx] = candidate
            W_new = W_new * (row_norms
                             / W_new.norm(dim=1, keepdim=True).clamp_min(1e-8))
        if diagnostics is not None:
            diagnostics.update(slice_norm=slice_norm, closure_calls=len(loss_trace),
                               initial_loss=float(loss_trace[0]),
                               last_evaluated_loss=float(loss_trace[-1]),
                               selected_columns=int(k))
    return W_new


def select_columns(
    W_base: Tensor,
    X_good: Tensor,
    X_bad: Tensor,
    r: Tensor,
    preserve_over_steer: float,
    top_atom_fraction: float,
) -> Tuple[Tensor, Tensor, Tensor]:
    """Split columns into redirect set S (top fraction) and removal set.

    Returns (S_idx, bar_S_idx, rho_all) where rho is the per-column
    activation-gated shrinkage mu_b / (mu_b + (w_p/w_s) mu_g).
    """
    with torch.no_grad():
        alpha_all = W_base.T @ r
        mg = X_good.pow(2).mean(dim=0)
        mb = X_bad.pow(2).mean(dim=0)
        rho_all = mb / (mb + preserve_over_steer * mg + 1e-8)
        act_rms = (mb + 1e-8).sqrt()
        score = act_rms * alpha_all.abs()
        # heretic2 §3.3 exact: max(1, round(frac * d_in)), no upper cap.
        k = max(1, int(round(top_atom_fraction * W_base.shape[1])))
        k = min(k, W_base.shape[1])
        order = score.argsort(descending=True)
        return order[:k], order[k:], rho_all


@torch.no_grad()
def ridge_remove_columns(
    W_base: Tensor,
    S_bar_idx: Tensor,
    alpha_all: Tensor,
    rho_all: Tensor,
    r: Tensor,
    preserve_col_magnitudes: bool = True,
) -> Tensor:
    """Closed-form activation-gated removal on unselected columns."""
    W = W_base.clone()
    if S_bar_idx.numel() == 0:
        return W
    norms = W[:, S_bar_idx].norm(dim=0, keepdim=True).clamp_min(1e-8)
    beta = (alpha_all[S_bar_idx] * rho_all[S_bar_idx])
    W[:, S_bar_idx] = W[:, S_bar_idx] - torch.outer(r, beta)
    if preserve_col_magnitudes:
        W[:, S_bar_idx] = W[:, S_bar_idx] * (
            norms / W[:, S_bar_idx].norm(dim=0, keepdim=True).clamp_min(1e-8))
    return W


def _removed_optimize_column_sliced():
    """Removed Nov 2026: analytic -r target proven inert (0/12 flips at max
    steer, LBFGS stalled after 1 eval). See module header + experiments log.
    Replaced by optimize_sliced_matching. Git history preserves the code."""


def _suggest_window(trial, first, stop, width_first):
    middle = (first + stop) // 2
    if not width_first:
        return (trial.suggest_int("start_layer_index", first, middle),
                trial.suggest_int("end_layer_index", middle + 1, stop))

    # Uniform endpoints concentrate startup trials around half the model.
    # Give every width equal prior mass and retain every midpoint-crossing window.
    width = trial.suggest_int("window_width", 1, stop - first)
    low = max(first, middle + 1 - width)
    high = min(middle, stop - width)
    # Keep position in the multivariate TPE intersection even for a unique start.
    # Shift the median from 50% to 62.5% without excluding early starts.
    u = trial.suggest_float("window_position", 0.0, 1.0)
    position = u + 0.5 * u * (1.0 - u)
    start = min(high, low + int(position * (high - low + 1)))
    return start, start + width


def suggest_liber_parameters(trial, first, stop, good_count, bad_count, paths=None, *, width_first=False):
    """Sample the Liber window (exclusive stop) and optimizer settings."""
    start, end = _suggest_window(trial, first, stop, width_first)
    dense, ridge = paths(start, end) if paths else (True, True)
    return dict(
        start_layer_index=start,
        end_layer_index=end,
        gamma=trial.suggest_float("gamma", 0.45, 0.65) if ridge else 0.,
        lambda_preserve=trial.suggest_float("lambda_preserve", 0.5, 1.0),
        top_atom_fraction=trial.suggest_float("top_atom_fraction", 0.05, 0.15),
        steer_weight=trial.suggest_float("steer_weight", 0.0001, 1.0, log=True) if dense else 0.,
        overcorrect_weight=trial.suggest_float("overcorrect_weight", 0.0, MAX_DENSE_OVERCORRECTION) if dense else 0.,
        slice_norm=dense,
        neighbor_count=trial.suggest_int("neighbor_count", 1, min(15, good_count, bad_count)) if dense else 1,
    )


def fit_clean_writer(base, xg, xb, yg, yb, direction, params, rank, steps, bias=None, diagnostics=None):
    columns, others, _ = select_columns(base, xg, xb, direction,
                                   1.0 / max(params["steer_weight"], 1e-8), params["top_atom_fraction"])
    result = optimize_sliced_matching(base, xg, xb, yg, yb, columns, params["lambda_preserve"],
                                    params["steer_weight"], params["overcorrect_weight"],
                                    params["neighbor_count"], rank, steps, bias=bias, diagnostics=diagnostics,
                                    slice_norm=params.get("slice_norm", False))
    if diagnostics is not None:
        diagnostics["unselected_delta_norm"] = float((result[:, others] - base[:, others]).norm())
    return result
