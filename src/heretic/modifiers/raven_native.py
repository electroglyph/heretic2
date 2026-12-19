# SPDX-License-Identifier: AGPL-3.0-or-later
"""Bonsai block-space proposals. All fits use frozen, aligned calibration rows."""

import torch

METHODS = ("block_contrast", "block_guard", "block_exchange", "block_carry")


def reachability(writer, ridge):
    """Estimate scale-only separability on unseen rows before choosing windows."""
    from bonsai_trainer.kernels import dequant

    m = writer.matrix
    device = m.signs.device
    # Sample output rows uniformly without retaining a dense writer.
    packed = m._packed_slice(0, m.rows, device)
    sample = packed[:: max(1, m.rows // 64)].contiguous()
    base = dequant(sample, torch.float32).view(len(sample), -1, 128)
    scales = sample[..., 26:].contiguous().view(torch.float16).squeeze(-1).float()
    x = m.rotate(writer.examples.to(device))
    probe = m.rotate(writer.probes.to(device))
    codes = base.sign()
    # Predict a unit target indicator in units of each row's stock RMS.
    rms = (base.flatten(1) @ x.T).square().mean(1).sqrt().clamp_min(1e-8)
    desired = x.new_zeros(len(base), len(x))
    desired[:, len(x) // 2 :] = rms[:, None]
    from .raven_packed import _fit

    fitted = _fit(codes, scales, base, None, x, desired, ridge, base.norm(), "scales")
    response = ((codes * fitted[..., None] - base).flatten(1) @ probe.T) / rms[:, None]
    ref, target = response.chunk(2, dim=1)
    loss = ref.square().mean() + (target - 1).square().mean()
    return {
        "quality": float(1 / (1 + loss)),
        "reference_mse": float(ref.square().mean()),
        "target_mse": float((target - 1).square().mean()),
        "response": response.mean(0).tolist(),
        "sampled_rows": len(sample),
    }


def exchange(codes, scales, x, residual, limit):
    """Propose one balanced +/- trit pair per row, priced on all fit examples."""
    gradient = (residual @ x).view_as(codes)
    up, a = gradient.masked_fill(codes >= 1, -torch.inf).max(-1)
    down, b = gradient.masked_fill(codes <= -1, torch.inf).min(-1)
    merit = (up - down) * scales
    merit.masked_fill_((scales <= 0) | (a == b), -torch.inf)
    block = merit.argmax(1)
    rows = torch.arange(len(codes), device=x.device)
    # Condition the second move on the first. The cross term rewards
    # near-cancellation on reference inputs even for correlated columns.
    plus = a[rows, block]
    features = x.T.reshape(-1, 128, len(x))
    gram = features @ features.transpose(1, 2)
    diag = gram.diagonal(dim1=1, dim2=2)
    distance = diag[block] + diag[block, plus, None] - 2 * gram[block, plus]
    price = 2 * gradient[rows, block] + scales[rows, block, None] * distance
    price.masked_fill_(codes[rows, block] <= -1, torch.inf)
    price[rows, plus] = torch.inf
    minimum, minus = price.min(1)
    size = scales[rows, block]
    effect = (x[:, block * 128 + plus] - x[:, block * 128 + minus]).T * size[:, None]
    gain = (effect * (2 * residual - effect)).sum(1)
    cost = 2 * size.square()
    gain = gain.masked_fill(
        ~torch.isfinite(merit[rows, block]) | ~torch.isfinite(minimum), -torch.inf
    )
    order = (gain / cost.clamp_min(1e-20)).argsort(descending=True, stable=True)
    # A skipped pair spends nothing. Transfer the small ranked cost vector
    # once instead of synchronizing the device for every output row.
    order = order[gain[order] > 0]
    remaining = float(limit.square())
    accepted = []
    for index, price in enumerate(cost[order].tolist()):
        if price <= remaining:
            remaining -= price
            accepted.append(index)
    keep = order[accepted]
    out = codes.clone()
    out[keep, block[keep], plus[keep]] += 1
    out[keep, block[keep], minus[keep]] -= 1
    return out, len(keep)


def project(
    writer, base, scales, delta, method, ridge, limit, carry, preservation=None
):
    from .raven_packed import _fit

    m = writer.matrix
    x = m.rotate(writer.examples.to(base.device))
    n = len(x) // 2
    if not n or len(x) != 2 * n:
        raise ValueError("Expected balanced reference and target examples")
    # Raven supplies only an output direction and amplitude. Learn a detector
    # directly in the signed block basis, with zero response on references.
    goal = x.new_zeros(len(base), len(x))
    goal[:, n:] = (delta.flatten(1) @ x[n:].mean(0))[:, None]
    desired = goal if carry is None else goal + carry
    guards = getattr(writer, "adaptive_guards", None)
    fit_x, fit_y = x, desired
    if method != "block_contrast" and preservation is not None:
        extra = preservation.flatten(0, 1)
        guards = extra if guards is None else torch.cat((guards, extra.to(guards)))
    if guards is not None:
        fit_x = torch.cat((x, m.rotate(guards.to(x))))
        fit_y = torch.nn.functional.pad(desired, (0, len(guards)))
    codes = base.sign()
    stats = {"selected": method, "ridge": ridge, "reference_count": n, "attempts": []}

    def fit(q, weights, pairs=0):
        root = weights.sqrt()
        d = _fit(
            q,
            scales,
            base,
            None,
            fit_x * root[:, None],
            fit_y * root,
            ridge,
            limit,
            "hybrid",
        )
        response = (q * d[..., None] - base).flatten(1) @ fit_x.T
        errors = (response - fit_y).square().sum(0)
        stats["attempts"].append(
            {"pairs": pairs, "errors": errors.tolist(), "weights": weights.tolist()}
        )
        return q, d, response, errors, len(stats["attempts"]) - 1

    weights = fit_x.new_ones(len(fit_x))
    best = fit(codes, weights)
    if method != "block_contrast":
        # Penalize concentrated leakage. Re-evaluate both candidates under
        # identical weights after rounding the block scales to binary16.
        references = torch.ones(len(weights), dtype=torch.bool, device=x.device)
        references[n : 2 * n] = False
        leakage = best[3][references]
        weights[references] += leakage / leakage.mean().clamp_min(1e-20)
        guarded = fit(codes, weights)
        if guarded[3] @ weights < best[3] @ weights:
            best = guarded
    if method in ("block_exchange", "block_carry"):
        root = weights.sqrt()
        # Price the pair at the original scale so even a rejected scale
        # refit cannot violate the packed norm budget.
        q, count = exchange(
            codes, scales, fit_x * root[:, None], (fit_y - best[2]) * root, limit
        )
        stats["proposed_pairs"] = count
        if count:
            candidate = fit(q, weights, count)
            if candidate[3] @ weights < best[3] @ weights:
                best = candidate
    q, d, response, _, stats["selected_attempt"] = best
    stats["target_norm"] = float(goal[:, n].norm())
    stats["target_dot"] = (response[:, : len(x)].T @ goal[:, n]).tolist()
    stats["realized_norm"] = response[:, : len(x)].norm(dim=0).tolist()
    if carry is not None:
        stats["incoming_norm"] = carry.norm(dim=0).tolist()
    if not torch.isfinite(best[3]).all():
        raise ValueError("Nonfinite block response")
    return q, d, stats
