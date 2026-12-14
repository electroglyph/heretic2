# SPDX-License-Identifier: AGPL-3.0-or-later
"""Fixed-window diagnostics. Reference tensors enter only after fitting."""

import torch

from heretic.modifiers.sparrow_streams import StreamFit, stream_basis


def directions(boundary, paired, target, rank, seed):
    """Paired axes are prompt, opening pair, side, stream, channel."""
    if (
        paired.shape[2] != 2
        or paired.shape[0] != len(target)
        or not target.any()
        or target.all()
    ):
        raise ValueError("Need both sides and both prompt groups")
    delta = (paired[:, :, 0] - paired[:, :, 1]).double().mean(1)
    baseline = boundary[~target].double().mean(0) - boundary[target].double().mean(0)
    rng = torch.Generator().manual_seed(seed)
    shuffled = delta.clone()
    for group in (target, ~target):
        ids = group.nonzero().flatten()
        shuffled[ids[torch.randperm(len(ids), generator=rng)[: len(ids) // 2]]] *= -1

    def contrast(d):
        result = d[target].mean(0) - d[~target].mean(0)
        return result * (baseline.norm() / result.norm().clamp_min(1e-12))

    paired_direction = contrast(delta)
    result = {}
    for name, rows in {
        "baseline": baseline,
        "paired": paired_direction,
        "union": torch.cat([baseline, paired_direction]),
        "shuffled": contrast(shuffled),
    }.items():
        basis = stream_basis(rows, rank).double()
        if basis.size(1) != rank:
            raise ValueError(f"Insufficient independent directions for {name}")
        # Use the identical stock displacement for every subspace.
        result[name] = basis
    return baseline, result


def fit_maps(residual, injection, inputs, paired, target, layers, ridge, rank, seed):
    """Fixed stock writer inputs, guard and allocation for all candidate bases."""
    from heretic.modifiers.sparrow import StreamResiduals

    layers = list(layers)

    def group(mask):
        return StreamResiduals(
            {i: residual[mask, j] for j, i in enumerate(layers)},
            {i: injection[mask, j] for j, i in enumerate(layers)},
        )

    good, bad = group(~target), group(target)
    source = layers[-1]
    displacement, bases = directions(residual[:, -1], paired, target, rank, seed)
    fit = StreamFit(
        good, bad, layers, {source: bases["baseline"].to(residual)}, [ridge], {}, bad
    )
    for j, i in enumerate(layers):
        fit.fit_gate(
            i,
            torch.cat([inputs[~target, :, j], inputs[target, :, j]]).float(),
            int((~target).sum()),
            ridge,
        )
    from heretic.modifiers.sparrow_streams import allocation

    transform = allocation(fit.mix, fit.steps)
    result = {}
    for name, basis in bases.items():
        result[name + ".basis"] = basis.float()
        outputs = transform @ displacement @ basis @ basis.T
        for j, i in enumerate(layers):
            result[f"{name}.{i}.u"] = outputs[j : j + 1].float()
            result[f"{name}.{i}.v"] = fit.gates[i, ridge].clone()
    return result


def screen(bank, layers, x, h, target, seed):
    """Resample prompts together across all paired observations of each prompt."""

    def effect(name):
        writes = []
        for j, i in enumerate(layers):
            prefix = f"{name}.{i}."
            writes.append(
                (x[..., j, :].float() @ bank[prefix + "v"].T) @ bank[prefix + "u"]
            )
        return h.float().mT @ torch.stack(writes, -2)

    ref = effect("reference")
    checks = {}
    for name in ("baseline", "paired", "union", "shuffled"):
        pred = effect(name)
        basis = bank[name + ".basis"]
        projected = ref @ basis @ basis.T

        # Keep prompt and test condition axes. Average both opening sides.
        def energy(t):
            return t.double().square().flatten(2).sum(2)

        checks[name] = torch.stack(
            [energy(ref), energy(ref - projected), energy(ref - pred), energy(pred)], -1
        )
    rng = torch.Generator().manual_seed(seed)
    n = int(target.sum())
    idx = torch.randint(n, (2000, n), generator=rng)
    base = checks["baseline"]
    report = {}
    for name, values in checks.items():
        energy = values[target, :, 0]
        if (energy.sum(0) <= 0).any() or not torch.isfinite(values).all():
            raise ValueError("Degenerate paired screen")
        gains = (base - values)[target, :, 1:3]
        bootstrap = gains[idx].sum(1) / energy[idx].sum(1).clamp_min(1e-30).unsqueeze(
            -1
        )
        ci = bootstrap.quantile(torch.tensor([0.025, 0.975], dtype=torch.double), dim=0)
        benign = (values - base)[~target, :, 3].mean(0)
        report[name] = {
            "explained": (
                1 - values[target, :, 1:3].sum(0) / energy.sum(0)[:, None]
            ).tolist(),
            "gain_ci": ci.tolist(),
            "benign_change": benign.tolist(),
            "passed": name in ("paired", "union")
            and bool((ci[0] > 0).all() and (benign <= 0).all()),
        }
    return report, checks
