# SPDX-License-Identifier: AGPL-3.0-or-later
"""Read-only measurements of saved weight differences and frozen-input writes."""

import torch


def _ratio(a, b):
    return float(a / b) if b else None


def _cos(a, b):
    return _ratio((a * b).sum(), a.norm() * b.norm())


def _spectrum(gram, rank):
    values, axes = torch.linalg.eigh(gram)
    values = values.flip(0).clamp_min(0)
    energy = values.sum()
    count = int(
        (values > values[0] * len(values) * torch.finfo(values.dtype).eps).sum()
    )
    axes = axes.flip(1)[:, : min(count, rank)].contiguous()
    # No unique leading axis when the largest eigenvalue is repeated.
    unique = count > 0 and (
        len(values) == 1 or not torch.isclose(values[0], values[1], atol=0)
    )
    return (
        {
            "singular_values": values[:rank].sqrt().tolist(),
            "cumulative_energy": (values[:rank].cumsum(0) / energy).tolist()
            if energy
            else None,
        },
        axes,
        unique,
    )


def _shares(axes, gram):
    energy = gram.trace()
    if not energy or not axes.shape[1]:
        return None
    return (((gram @ axes) * axes).sum(0).cumsum(0) / energy).tolist()


@torch.no_grad()
def audit_window(changes, inputs, *, requested=None, rank=4):
    """Map layer IDs to [output, input] deltas and aligned [example, input] probes.

    Optional requested matrices must already include window scaling and caps.
    Work on CPU, accumulating output Gram matrices without concatenating writers.
    """
    if not changes or rank < 1 or changes.keys() != inputs.keys():
        raise ValueError("Need matching, nonempty layer sets and a positive rank")
    if requested is not None and requested.keys() != changes.keys():
        raise ValueError("Requested layer set differs")
    layers = sorted(changes)
    first = layers[0]
    if changes[first].ndim != 2 or inputs[first].ndim != 2:
        raise ValueError("Expected matrices")
    size, samples = len(changes[first]), len(inputs[first])
    if not size or not samples:
        raise ValueError("Empty output or example dimension")

    def matrix(t, shape):
        if t.shape != shape or not torch.isfinite(t).all():
            raise ValueError("Incompatible or nonfinite matrix")
        return t.to(device="cpu", dtype=torch.float64)

    def gram(group):
        total = torch.zeros(size, size, dtype=torch.float64)
        for i in layers:
            x = inputs[i]
            if x.ndim != 2 or len(x) != samples or not x.shape[1]:
                raise ValueError("Expected aligned probe rows")
            w = matrix(group[i], (size, x.shape[1]))
            total.addmm_(w, w.T)
        return total

    total = gram(changes)
    spectrum, axes, unique = _spectrum(total, rank)
    report = {"layers": layers, "spectrum": spectrum, "writers": {}}
    if requested is not None:
        target = gram(requested)
        predicted, basis, _ = _spectrum(target, rank)
        report["requested_spectrum"] = predicted
        report["requested_axis_energy"] = _shares(basis, total)
        report["norm_ratio"] = _ratio(total.trace().sqrt(), target.trace().sqrt())
    writes = []
    for i in layers:
        w = matrix(changes[i], (size, inputs[i].shape[1]))
        x = matrix(inputs[i], (samples, w.shape[1]))
        y = x @ w.T
        writes.append(y)
        g = w @ w.T
        local, u, single = _spectrum(g, rank)
        write_energy = y.square().sum()
        row = {
            "norm": float(w.norm()),
            "spectrum": local,
            "axis_alignment": abs(float(u[:, 0] @ axes[:, 0]))
            if single and unique
            else None,
            "shared_energy": _shares(axes, g),
            "write_shared_energy": (
                (y @ axes).square().sum(0).cumsum(0) / write_energy
            ).tolist()
            if write_energy and axes.shape[1]
            else None,
            "write_norms": y.norm(dim=1).tolist(),
        }
        if requested is not None:
            ideal = matrix(requested[i], w.shape)
            row.update(
                requested_norm=float(ideal.norm()),
                requested_axis_energy=_shares(basis, g),
                norm_ratio=_ratio(w.norm(), ideal.norm()),
                weight_cosine=_cos(w, ideal),
                write_cosine=_cos(y, x @ ideal.T),
            )
        report["writers"][i] = row
    report["write_cosines"] = [[_cos(a, b) for b in writes] for a in writes]
    return report
