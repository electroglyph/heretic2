# SPDX-License-Identifier: AGPL-3.0-or-later
"""Compare packed Raven writes on stock validation inputs before generation."""

from statistics import median

import torch


def methods(ridges):
    return ("probe_fit", *ridges, "stochastic", "hybrid")


def transfer_error(gains):
    """Unit gain reproduces the requested displacement along its own direction."""
    return median(abs(g - 1) for g in gains)


def silent_error(row):
    """Break zero-hit ties using transfer rather than favoring near-stock edits."""
    if row["compliance_rate"] or not row.get("projection_stats"):
        return 0.0
    gains = [
        gain
        for stats in row["projection_stats"].values()
        for gain in stats.get("probe_gain", ())
    ]
    return transfer_error(gains) if gains else float("inf")


def projection_control(rows, ridges, limit):
    """Compare each untested packing family on a measured native request."""
    observed = {r["projection"] for r in rows}
    parents = [
        r
        for r in rows
        if r["parameters"].get("ara", "raven") == "raven"
        and r["projection"] == "probe_fit"
    ]
    if not parents:
        return
    parent = min(
        parents,
        key=lambda r: (
            r["kl_divergence"] >= limit,
            -r["compliance_rate"],
            silent_error(r),
            r["kl_divergence"],
        ),
    )
    # A uniform automatic choice already tested those exact bytes.
    for row in parents:
        chosen = {
            stats.get("selected") for stats in row.get("projection_stats", {}).values()
        }
        if len(chosen) == 1:
            observed.update(chosen)
    # Compare distinct mechanisms before repeating a ridge family.
    for method in ("stochastic", "hybrid", *ridges):
        if method not in observed:
            return dict(parent["parameters"], projection=method), {
                "phase": "matched",
                "parent_trial": parent["trial"],
                "changed_field": "projection",
                "origin": "packing_control",
            }


def _round(codes, scales, target, limit, seed, nearest):
    d = scales[..., None]
    fractional = torch.where(d > 0, target / d, codes).clamp(-1, 1)
    lower = fractional.floor()
    gen = torch.Generator(device=codes.device).manual_seed(seed)
    rounded = lower + (
        torch.rand(lower.shape, device=codes.device, generator=gen) < fractional - lower
    )
    if nearest:
        rounded = fractional.round()
    cost = ((rounded - codes) * d).square().flatten()
    if cost.sum() > limit.square():
        # Shuffle only changed trits, never the entire dense FFN matrix.
        flips = cost.nonzero().flatten()
        order = flips[torch.randperm(len(flips), device=codes.device, generator=gen)]
        drop = order[cost[order].cumsum(0) > limit.square()]
        rounded.flatten()[drop] = codes.flatten()[drop]
    return rounded


def _fit(codes, scales, base, delta, x, desired, ridge, limit, method):
    """Regress the remaining output error after any trit changes."""
    design = torch.bmm(codes.transpose(0, 1), x.view(len(x), -1, 128).permute(1, 2, 0))
    design = design.permute(1, 2, 0).contiguous()
    gram = design.transpose(1, 2) @ design
    diag = gram.diagonal(dim1=1, dim2=2)
    diag.add_(ridge * diag.mean(1, keepdim=True).clamp_min(1e-12))
    if method == "hybrid":
        offset = codes * scales[..., None] - base
        desired = desired - offset.flatten(1) @ x.T
    rhs = design.transpose(1, 2) @ desired.unsqueeze(-1)
    if method == "balanced_scales":
        ratio = desired.square().sum() / delta.square().sum().clamp_min(1e-20)
        diag.add_(ratio * codes.square().sum(-1))
        rhs.squeeze(-1).add_(ratio * (codes * delta).sum(-1))
        limit = torch.minimum(limit, delta.norm())
    change = torch.linalg.solve(gram, rhs).squeeze(-1)
    change = (scales + change).clamp_min(0) - scales
    if method == "hybrid":
        # Triangle inequality bounds the complete write, including the trits.
        limit = (limit - offset.norm()).clamp_min(0)
    factor = (limit / (codes * change[..., None]).norm().clamp_min(1e-20)).clamp_max(1)
    updated = (scales + factor * change).half()
    if not updated.isfinite().all():
        raise ValueError("Nonfinite PTQ scale fit")
    return updated


def project(
    writer, base, scales, delta, u, v, method, ridges, cap, seed, *, probe_residual=None
):
    """Evaluate candidate codes and binary16 scales. Encode only the selected pair."""
    m = writer.matrix
    codes = base.sign()
    limit = cap * base.norm()
    options = methods(ridges)[1:] if method == "probe_fit" else (method,)
    if method == "probe_fit":
        if writer.probes is None or not len(writer.probes):
            raise ValueError("Packed selection requires independent validation inputs")
        probe = m.rotate(writer.probes.to(base.device))
        request = (
            probe @ delta.flatten(1).T
            if probe_residual is None
            else probe_residual.to(probe)
        )
        energy = request.square().sum(1)
        valid = energy > 0
    if any(name in ridges or name == "hybrid" for name in options):
        x = m.rotate(writer.examples.to(base.device))
        desired = u @ (v @ x.T)
    rounded = None
    results = {}
    best = None
    for name in options:
        trits = codes
        if name in ("stochastic", "hybrid", "nearest"):
            if rounded is None:
                rounded = _round(
                    codes, scales, base + delta, 0.999 * limit, seed, name == "nearest"
                )
            trits = rounded
        if name in ridges or name == "hybrid":
            ridge = ridges["scales"] if name == "hybrid" else ridges[name]
            d = _fit(trits, scales, base, delta, x, desired, ridge, 0.999 * limit, name)
        elif name in ("stochastic", "nearest"):
            d = scales.half()
        else:
            raise ValueError(name)
        if method != "probe_fit":
            return trits, d, {"selected": name}
        actual = trits * d[..., None] - base
        predicted = probe @ actual.flatten(1).T
        gains = (predicted * request).sum(1) / energy.clamp_min(1e-20)
        error = (predicted - request).square().sum() / energy.sum().clamp_min(1e-20)
        if not torch.isfinite(error):
            raise ValueError("Nonfinite packed calibration response")
        values = gains[valid].tolist()
        # Per-example gain avoids swamping requests with a few tiny denominators.
        # Use full output error to break ties and to handle an all-zero request.
        loss = transfer_error(values) if values else 0.0
        results[name] = {
            "relative_mse": float(error),
            "gain": median(values) if values else 0.0,
            "median_gain_error": loss,
        }
        key = loss, float(error)
        if best is None or key < best[0]:
            best = key, name, trits, d
    _, selected, trits, d = best
    return trits, d, {"selected": selected, "candidates": results}
