# SPDX-License-Identifier: AGPL-3.0-or-later
"""Window-local stock stream fits for SparrowSearch."""

import torch

from heretic.modifiers.sparrow import fit_coefficients


def stream_basis(contrast, rank):
    """Keep opposing stream directions even when their average vanishes."""
    _, values, vh = torch.linalg.svd(contrast.double(), full_matrices=False)
    axes = vh[values > values[0] * 1e-6][:rank]
    if not len(axes):
        raise ValueError("Empty Sparrow stream contrast")
    signs = axes.gather(1, axes.abs().argmax(1, keepdim=True)).sign()
    return (axes * signs).T.float().contiguous()


def allocation(mix, steps):
    """Damped right inverse of the writers' mean stream injection map.

    Penalize large writes at sites with little stock contrast change. Normalize
    inside each window so uniform rescaling of the residuals has no effect.
    """
    power = steps.square()
    power = power / power.mean(-1, keepdim=True).clamp_min(1e-20)
    weighted = mix * (power + 0.1).unsqueeze(-1)
    gram = mix.mT @ weighted
    gram.diagonal(dim1=-2, dim2=-1).add_(0.1)
    return torch.linalg.solve(gram, weighted.mT).mT


class StreamFit:
    def __init__(self, good, bad, modules, bases, ridges, validation, probes):
        self.layers = sorted(modules)
        self.sources = sorted(bases)
        self.ridges = ridges
        self.rank = max(b.shape[1] for b in bases.values())
        self.injection = torch.stack([probes.injection[i] for i in self.layers])
        self.training = torch.stack([bad.injection[i] for i in self.layers])
        self.mix = self.training.double().mean(1)
        contrast = torch.stack([good[i].mean(0) - bad[i].mean(0) for i in self.layers])
        # No incoming residual observation before the first eligible writer.
        changes = contrast.diff(dim=0)
        steps = changes.norm(dim=(1, 2))
        first = steps.median() if len(steps) else contrast.new_tensor(1.0)
        self.steps = torch.cat([first[None], steps]).double()
        self.coords = torch.stack(
            [
                torch.nn.functional.pad(
                    (good[i].mean(0) - bad[i].mean(0)) @ bases[i],
                    (0, self.rank - bases[i].shape[1]),
                )
                for i in self.sources
            ]
        ).double()
        self.validation = validation
        self.gates = {}

    def fit_gate(self, i, x, n_good, ridge):
        # Each prompt contributes an opening and optionally one earlier
        # position where both groups request zero change. Keep groups balanced.
        sites = x.size(1) if x.ndim == 3 else 1
        x = x.reshape(-1, x.size(-1))
        n_good *= sites
        labels = x.new_zeros(len(x), 1)
        labels[n_good::sites] = 1
        # fit_coefficients scales by feature width. Normalize the ridge by
        # sample count here so it acts on the mean diagonal of the dual Gram.
        gate = fit_coefficients(x, labels, n_good, ridge * x.shape[1] / len(x))
        if not torch.isfinite(gate).all():
            raise ValueError(f"Nonfinite Sparrow gate at layer {i}")
        self.gates[i, ridge] = gate

    def prepare(self, norms):
        gates = [
            torch.cat([self.gates[i, r] for r in self.ridges]) for i in self.layers
        ]
        if self.validation[self.layers[0]].ndim == 3:
            self.guard_responses = torch.stack(
                [
                    g @ self.validation[i][:, 1].T
                    for i, g in zip(self.layers, gates, strict=True)
                ]
            )
            if not torch.isfinite(self.guard_responses).all():
                raise ValueError("Nonfinite held-out Sparrow guard responses")
            self.validation = {i: x[:, 0] for i, x in self.validation.items()}
        self.responses = torch.stack(
            [g @ self.validation[i].T for i, g in zip(self.layers, gates, strict=True)]
        ).double()
        self.ratios = torch.stack(
            [g.norm(dim=1) / norms[i] for i, g in zip(self.layers, gates, strict=True)]
        ).double()
        del self.validation
        self.writes = self.responses[..., None] * self.injection[:, None]
        if not all(
            torch.isfinite(x).all()
            for x in (self.coords, self.writes, self.steps, self.ratios)
        ):
            raise ValueError("Nonfinite Sparrow stream inputs")

    def predict(self, starts, width):
        indices = torch.tensor(starts)[:, None] + torch.arange(width)
        transform = allocation(self.mix[indices], self.steps[indices])
        # Compose all held-out writes before scoring the residual. Keep the
        # small stream dimension until the final projection into each basis.
        effect = torch.einsum("blrpd,ble->brpde", self.writes[indices], transform)
        pred = torch.einsum("brpde,sek->bsrpdk", effect, self.coords)
        coords = torch.einsum("ble,sek->blsk", transform, self.coords)
        norms = coords.square().cumsum(-1).sqrt()
        peak = (
            norms[:, :, :, None, :] * self.ratios[indices][:, :, None, :, None]
        ).amax(1)
        return pred, peak

    def coefficients(self, indices, p):
        """Combine output axes with one input gate per writer.

        The resulting matrix has rank at most one before weight rounding,
        regardless of how many output components are retained.
        """
        rows = [self.layers.index(i) for i in indices]
        transform = allocation(self.mix[rows], self.steps[rows])
        coords = transform @ self.coords[self.sources.index(p.source), :, : p.rank]
        return {
            i: v.float()[:, None] * self.gates[i, p.ridge]
            for i, v in zip(indices, coords, strict=True)
        }

    def evidence(self):
        return {
            "injection": self.injection,
            "target_injection": self.training,
            "stream_steps": self.steps,
            "stream_coordinates": self.coords,
            **(
                {"guard_responses": self.guard_responses}
                if hasattr(self, "guard_responses")
                else {}
            ),
            "gate_responses": self.responses,
            "gate_relative_norms": self.ratios,
        }
