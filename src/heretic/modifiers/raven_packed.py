# SPDX-License-Identifier: AGPL-3.0-or-later
"""Compare packed Raven writes on stock validation inputs before generation."""

import math
from statistics import median

import torch

from .raven_native import METHODS


def selectors(ridges):
    return (
        ("probe_fit", "probe_reconstruct")
        if "bounded_scales" in ridges
        else ("probe_fit",)
    )


def methods(ridges, *, row_hybrid=False, native=False):
    calibrated = ("response_hybrid",) if "bounded_scales" in ridges else ()
    extra = ("row_hybrid",) if row_hybrid else ()
    return (*selectors(ridges), *ridges, "stochastic", "hybrid", *calibrated, *extra, *(METHODS if native else ()))


def initial_projection(projections):
    return "probe_reconstruct" if "probe_reconstruct" in projections else "probe_fit"


def window_control(rows, projections, limit):
    """Compare complete packed windows at fixed settings on the normal screen."""
    from .raven_evaluation import selection_key

    choices = ("probe_reconstruct", "row_hybrid", "probe_fit", *(m for m in METHODS if m in projections))
    if not set(choices).issubset(projections):
        return
    seen = {(r["projection"], tuple(sorted(r["parameters"].items()))) for r in rows}
    silent = silent_projections(rows)
    for row in sorted(rows, key=selection_key):
        if not row["compliance_rate"]:
            continue
        p = row["parameters"]
        if p.get("companion") or p.get("allocation") or row["projection"] not in choices:
            continue
        for method in choices:
            key = method, tuple(sorted(p.items()))
            if method not in silent and key not in seen:
                seen.add(key)
                yield dict(p, projection=method), dict(
                    phase="matched", parent_trial=row["trial"],
                    changed_field="projection", origin="window_projection",
                )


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


def silent_projections(rows):
    """Deprioritize sustained misses only after other methods have scored."""
    windows = {}
    successful = set()
    for row in rows:
        p = row["parameters"]
        if p.get("companion") or p.get("allocation"):
            continue
        method = row["projection"]
        if row["compliance_rate"]:
            successful.add(method)
        else:
            windows.setdefault(method, set()).add(
                (p["center"] - p["left"], p["center"] + p["right"])
            )
    return {
        method: len(seen)
        for method, seen in windows.items()
        if successful and method not in successful and len(seen) >= 3
    }


def projection_control(rows, ridges, limit, *, skipped=(), projections=None):
    """Compare each untested packing family on a measured native request."""
    available = methods(ridges) if projections is None else projections
    observed = {r["projection"] for r in rows} | set(skipped)
    parents = [
        r
        for r in rows
        if r["parameters"].get("ara", "raven") == "raven"
        and r["projection"] in selectors(ridges)
    ]
    if not parents:
        return
    parent = min(
        parents,
        key=lambda r: (
            -r["compliance_rate"],
            not r["compliance_rate"] and r["kl_divergence"] >= limit,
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
    controls = (
        "probe_reconstruct", "row_hybrid", "probe_fit",
        *METHODS, "hybrid", "response_hybrid", "stochastic", *ridges,
    )
    for method in controls:
        if method not in available:
            continue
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


def _row_round(codes, scales, target, limit, seed, x, desired):
    """Choose trits on fit inputs only. Keep the first draw as a feasible fallback."""
    best = None
    for draw in range(4):
        candidate = _round(codes, scales, target, limit, seed + 1000 * draw, False)
        offset = (candidate - codes) * scales[..., None]
        loss = (offset.flatten(1) @ x.T - desired).square().sum(1)
        if best is None:
            first = best = candidate
            minimum = loss
        else:
            best = torch.where((loss < minimum)[:, None, None], candidate, best)
            minimum = torch.minimum(loss, minimum)
    fallback = bool(((best - codes) * scales[..., None]).norm() > limit)
    return (first if fallback else best), fallback


def bounded_fit(codes, scales, change, delta, limit):
    """Constrain the realized update in the metric of the decoded matrix.

    The orthogonal projection of delta onto fixed codes is feasible after
    scale clamping and cap rescaling. Move from there toward the activation
    ridge optimum up to the intersection with the requested norm ball.
    """
    radius = torch.minimum(limit, delta.norm())
    mass = codes.square().sum(-1)
    start = (codes * delta).sum(-1) / mass.clamp_min(1)
    start = start.maximum(-scales)
    norm = (mass * start.square()).sum().sqrt()
    start = start * (radius / norm.clamp_min(1e-20)).clamp_max(1)
    direction = change - start
    a = (mass * direction.square()).sum()
    b = (mass * start * direction).sum()
    slack = (radius.square() - (mass * start.square()).sum()).clamp_min(0)
    root = ((b.square() + a * slack).sqrt() - b) / a.clamp_min(1e-30)
    step = start + direction * root.clamp(0, 1)
    # Binary16 rounding can move even a feasible solution outside the ball.
    # Shrink in scale space and check the actual decoded displacement.
    for _ in range(12):
        updated = (scales + step).clamp_min(0).half()
        size = (mass * (updated.float() - scales).square()).sum().sqrt()
        if size <= radius:
            return updated
        step = step * (radius / size).clamp_max(0.99)
    return scales.half()


def _hybrid_scales(codes, scales, offset, change, limit):
    """Intersect the scale step with the norm ball around the original weights."""
    mass = codes.square().sum(-1)
    cross = (codes * offset).sum(-1)
    offset_sq = offset.square().sum()
    a = (mass * change.square()).sum()
    b = (cross * change).sum()
    slack = (limit.square() - offset_sq).clamp_min(0)
    root = (b.square() + a * slack).sqrt()
    # Avoid cancellation when the scale update points outward.
    factor = torch.where(
        b > 0, slack / (root + b).clamp_min(1e-30), (root - b) / a.clamp_min(1e-30)
    ).clamp(0, 1)
    for _ in range(12):
        updated = (scales + factor * change).half()
        step = updated.float() - scales
        size_sq = offset_sq + ((mass * step + 2 * cross) * step).sum()
        if size_sq <= limit.square():
            return updated
        factor = factor * 0.99
    return scales.half()


def _fit(
    codes,
    scales,
    base,
    delta,
    x,
    desired,
    ridge,
    limit,
    method,
    *,
    validation=None,
    stats=None,
):
    """Regress the remaining output error after any trit changes."""
    design = torch.bmm(codes.transpose(0, 1), x.view(len(x), -1, 128).permute(1, 2, 0))
    design = design.permute(1, 2, 0).contiguous()
    gram = design.transpose(1, 2) @ design
    diag = gram.diagonal(dim1=1, dim2=2)
    penalty = diag.mean(1, keepdim=True).clamp_min(1e-12)
    if method == "hybrid":
        offset = codes * scales[..., None] - base
        desired = desired - offset.flatten(1) @ x.T
    rhs = design.transpose(1, 2) @ desired.unsqueeze(-1)
    if method == "hybrid":
        # Share the fit across ridges. Rank decoded binary16 responses on
        # the writer's own probes so direct and joint replay agree.
        original = diag.clone()
        best = None
        candidates = (
            (ridge,)
            if validation is None
            else dict.fromkeys((ridge, ridge / 10, ridge * 10, ridge * 40, ridge * 160))
        )
        for value in candidates:
            diag.copy_(original + value * penalty)
            change = torch.linalg.solve(gram, rhs).squeeze(-1).maximum(-scales)
            updated = _hybrid_scales(codes, scales, offset, change, limit)
            if validation is None:
                return updated
            probe, target = validation
            actual = codes * updated[..., None] - base
            loss = float((probe @ actual.flatten(1).T - target).square().sum())
            if not math.isfinite(loss):
                raise ValueError("Nonfinite hybrid probe error")
            if best is None or loss < best[0]:
                best = loss, value, updated
        if stats is not None:
            stats["hybrid_ridge"] = best[1]
        return best[2]
    diag.add_(ridge * penalty)
    if method == "balanced_scales":
        ratio = desired.square().sum() / delta.square().sum().clamp_min(1e-20)
        diag.add_(ratio * codes.square().sum(-1))
        rhs.squeeze(-1).add_(ratio * (codes * delta).sum(-1))
        limit = torch.minimum(limit, delta.norm())
    change = torch.linalg.solve(gram, rhs).squeeze(-1)
    change = (scales + change).clamp_min(0) - scales
    if method == "bounded_scales":
        return bounded_fit(codes, scales, change, delta, limit)
    factor = (limit / (codes * change[..., None]).norm().clamp_min(1e-20)).clamp_max(1)
    updated = (scales + factor * change).half()
    if not updated.isfinite().all():
        raise ValueError("Nonfinite PTQ scale fit")
    return updated


def _response_hybrid(writer, base, scales, delta, u, v, ridges, cap, seed):
    """Adjust the packing request while keeping the original probe goal fixed."""
    probes = getattr(writer, "probes", None)
    if probes is None or not len(probes):
        raise ValueError("Response calibration requires validation inputs")
    x = writer.matrix.rotate(probes.to(base.device))
    target = x @ delta.flatten(1).T
    norm = float(delta.norm())
    ceiling = float(cap * base.norm()) / norm if norm else 1.0
    best = None
    errors = {}
    # Keep the unchanged request first so ties reproduce ordinary hybrid.
    for factor in (1.0, 0.9, 1.1, 1.2):
        if factor > 1 and factor > ceiling:
            continue
        trits, d, stats = project(
            writer, base, scales, delta if factor == 1 else delta * factor,
            None if u is None else u * factor, v, "hybrid", ridges, cap, seed,
        )
        actual = trits * d[..., None] - base
        error = float((x @ actual.flatten(1).T - target).square().sum())
        if not math.isfinite(error):
            raise ValueError("Nonfinite calibrated hybrid response")
        errors[str(factor)] = error
        if best is None or error < best[0]:
            best = error, trits, d, stats, factor
    _, trits, d, stats, factor = best
    stats.update(selected="response_hybrid", response_factor=factor, response_errors=errors)
    return trits, d, stats


def project(
    writer,
    base,
    scales,
    delta,
    u,
    v,
    method,
    ridges,
    cap,
    seed,
    *,
    probe_residual=None,
    responses=None,
    scale_fraction=1.0,
):
    """Evaluate candidate codes and binary16 scales. Encode only the selected pair."""
    row_hybrid = method == "row_hybrid"
    if row_hybrid:
        method = "hybrid"
    if method == "response_hybrid":
        if scale_fraction != 1:
            raise ValueError("Invalid packed scale interpolation")
        return _response_hybrid(writer, base, scales, delta, u, v, ridges, cap, seed)
    m = writer.matrix
    codes = base.sign()
    if method == "stock":
        return codes, scales.half(), {"selected": method}
    limit = cap * base.norm()
    automatic = method in selectors(ridges)
    options = (*ridges, "stochastic", "hybrid") if automatic else (method,)
    validation = None
    hybrid_stats = {}
    if automatic or (
        method == "hybrid"
        and getattr(writer, "probes", None) is not None
        and len(writer.probes)
    ):
        if writer.probes is None or not len(writer.probes):
            raise ValueError("Packed selection requires independent validation inputs")
        probe = m.rotate(writer.probes.to(base.device))
        target = probe @ delta.flatten(1).T
        validation = probe, target
        request = target if probe_residual is None else probe_residual.to(probe)
        energy = request.square().sum(1)
        valid = energy > 0
    if any(name in ridges or name == "hybrid" for name in options):
        x = m.rotate(writer.examples.to(base.device))
        desired = delta.flatten(1) @ x.T if u is None else u @ (v @ x.T)
        guards = getattr(writer, "adaptive_guards", None)
        if guards is not None and getattr(writer, "preservation", None) == "adaptive":
            # Protect the same directions after packing, in rotated coordinates.
            x = torch.cat((x, m.rotate(guards.to(x))))
            desired = torch.cat(
                (desired, desired.new_zeros(len(desired), len(guards))), 1
            )
    rounded = None
    results = {}
    fractions = {}
    best = None
    for name in options:
        trits = codes
        if name in ("stochastic", "hybrid", "nearest"):
            if row_hybrid:
                rounded, hybrid_stats["row_fallback"] = _row_round(
                    codes, scales, base + delta, 0.999 * limit, seed, x, desired
                )
            elif rounded is None:
                rounded = _round(
                    codes, scales, base + delta, 0.999 * limit, seed, name == "nearest"
                )
            trits = rounded
        if name in ridges or name == "hybrid":
            ridge = ridges["scales"] if name == "hybrid" else ridges[name]
            d = _fit(
                trits,
                scales,
                base,
                delta,
                x,
                desired,
                ridge,
                0.999 * limit,
                name,
                validation=validation,
                stats=hybrid_stats,
            )
        elif name in ("stochastic", "nearest"):
            d = scales.half()
        else:
            raise ValueError(name)
        if not automatic:
            if scale_fraction != 1:
                if name not in ridges or not 0 < scale_fraction < 1:
                    raise ValueError("Invalid packed scale interpolation")
                d = torch.lerp(scales, d.float(), scale_fraction).half()
            return trits, d, {"selected": "row_hybrid" if row_hybrid else name, **hybrid_stats}
        actual = trits * d[..., None] - base
        predicted = probe @ actual.flatten(1).T
        if responses is not None:
            responses[name] = predicted.cpu()
            if name in ridges:
                # Minimize probe error along the segment from stock to this fit.
                # Re-evaluate after binary16 rounding before comparing pairs.
                fraction = (
                    predicted * request
                ).sum() / predicted.square().sum().clamp_min(1e-20)
                if 0 < fraction < 1:
                    label = name + "/shrink"
                    fractions[label] = float(fraction)
                    smaller = torch.lerp(scales, d.float(), fractions[label]).half()
                    change = codes * smaller[..., None] - base
                    responses[label] = (probe @ change.flatten(1).T).cpu()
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
        key = (
            (float(error), loss)
            if method == "probe_reconstruct"
            else (loss, float(error))
        )
        if best is None or key < best[0]:
            best = key, name, trits, d
    _, selected, trits, d = best
    stats = {"selected": selected, "candidates": results, **hybrid_stats}
    if fractions:
        stats["scale_fractions"] = fractions
    return trits, d, stats


def project_pair(encode, slots, writes, amount, requested):
    """Compare every pair on the same frozen rows before installing either matrix."""
    candidates = [{}, {}]
    outputs = [
        encode(
            w.module,
            w.basis,
            w.coeff,
            amount,
            "probe_fit",
            slot,
            combined=True,
            responses=table,
        )
        for slot, w, table in zip(slots, writes, candidates, strict=True)
    ]
    for table in candidates:
        table["stock"] = torch.zeros_like(requested)
    # The denominator is common to all pairs. Score the full displacement,
    # including orthogonal errors that a near-unit projection gain misses.
    scores = {
        (a, b): float((x + y - requested).double().square().mean())
        for a, x in candidates[0].items()
        for b, y in candidates[1].items()
    }
    if not scores or not all(math.isfinite(v) for v in scores.values()):
        raise ValueError("Missing or nonfinite joint projection measurements")
    chosen = min(scores, key=scores.get)
    for j, name in enumerate(chosen):
        _, stats, _ = outputs[j]
        if name != stats["selected"]:
            # Retain only the small observed responses during enumeration.
            w = writes[j]
            fraction = stats.get("scale_fractions", {}).get(name)
            kwargs = {"scale_fraction": fraction} if fraction is not None else {}
            outputs[j] = encode(
                w.module,
                w.basis,
                w.coeff,
                amount,
                name.removesuffix("/shrink"),
                slots[j],
                combined=True,
                **kwargs,
            )
            outputs[j][1].update(selected=name, candidates=stats["candidates"])
            if "scale_fractions" in stats:
                outputs[j][1]["scale_fractions"] = stats["scale_fractions"]
        outputs[j][1]["independent_selection"] = stats["selected"]
    outputs[0][1]["pair_mse"] = {
        a: {b: scores[a, b] for b in candidates[1]} for a in candidates[0]
    }
    return outputs
