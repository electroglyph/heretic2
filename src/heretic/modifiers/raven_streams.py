# SPDX-License-Identifier: AGPL-3.0-or-later
"""Window-local stock stream fits for RavenSearch."""

import torch

from heretic.modifiers.raven import fit_coefficients


def stream_basis(contrast, rank):
    """Keep opposing stream directions even when their average vanishes."""
    _, values, vh = torch.linalg.svd(contrast.double(), full_matrices=False)
    axes = vh[values > values[0] * 1e-6][:rank]
    if not len(axes):
        raise ValueError("Empty Raven stream contrast")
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
        self.local_bank = {}
        self.protected_gates = {}
        self.scaled = {}
        self.peak = None

    def enable_input_fits(self, good, bad, bases, peak):
        """Project training targets once. Probes never enter this fit."""
        self.peak = peak
        self.displacements = (good[peak].mean(0) - bad[peak]).double() @ bases[
            peak
        ].double()

    def fit_scaled_inputs(self, i, x, n_good, ridge, *, project=None):
        """One balanced solve for the binary gate and all peak displacements."""
        sites = x.size(1) if x.ndim == 3 else 1
        x = x.reshape(-1, x.shape[-1]).double()
        rms = x.square().mean(0).sqrt()
        rms.clamp_min_(0.1 * rms.square().mean().sqrt().clamp_min(1e-12))
        normalized = x / rms
        n = n_good * sites
        # Opening targets only. All guard sites and reference rows stay zero.
        y = x.new_zeros(len(x), 1 + self.displacements[0].numel())
        y[n::sites, 0] = 1
        y[n::sites, 1:] = self.displacements.flatten(1)
        coef = fit_coefficients(normalized, y, n, ridge * x.shape[1] / len(x)) / rms
        # Undoing channel scaling can reintroduce protected components.
        if project is not None:
            coef = project(coef)
        # Cache the small regularized cross-product for reduced-rank regression.
        z = y[n::sites, 1:]
        gram = z.T @ (x[n::sites] @ coef[1:].T)
        if not torch.isfinite(coef).all() or not torch.isfinite(gram).all():
            raise ValueError(f"Nonfinite scaled Raven fit at layer {i}")
        self.scaled[i, ridge] = coef, (gram + gram.T) / 2

    def displaced(self, i, p, mix):
        coef, gram = self.scaled[i, p.ridge]
        axes = self.displacements.shape[-1]
        # Collapse streams with the same window allocation used by the gate.
        combine = torch.kron(
            mix.contiguous()[None],
            torch.eye(axes, dtype=mix.dtype, device=mix.device)[: p.rank].contiguous(),
        )
        fit = combine @ coef[1:]
        if p.rank > 1:
            direction = torch.linalg.eigh(combine @ gram @ combine.T).eigenvectors[
                :, -1:
            ]
            fit = direction @ (direction.T @ fit)
        return fit.float()

    def fit_gate(self, i, x, n_good, ridge, extra=None, *, local_target=None):
        # Each prompt contributes an opening and optionally one earlier
        # position where both groups request zero change. Keep groups balanced.
        sites = x.size(1) if x.ndim == 3 else 1
        x = x.reshape(-1, x.size(-1))
        references = n_good
        n_good *= sites
        if extra is not None:
            x = torch.cat([extra, x])
            n_good += len(extra)
        labels = x.new_zeros(len(x), 1)
        labels[n_good::sites] = 1
        if local_target is not None:
            # Fit the writer-local displacement in the same solve. Earlier
            # guard positions and reference examples keep zero targets.
            labels = torch.cat([labels, torch.zeros_like(labels)], dim=1)
            labels[n_good::sites, 1] = local_target[references:, 0]
        # fit_coefficients scales by feature width. Normalize the ridge by
        # sample count here so it acts on the mean diagonal of the dual Gram.
        gate = fit_coefficients(x, labels, n_good, ridge * x.shape[1] / len(x))
        if not torch.isfinite(gate).all():
            raise ValueError(f"Nonfinite Raven gate at layer {i}")
        if local_target is not None:
            self.local_bank[ridge, i] = gate[1:].clone()
            gate = gate[:1].clone()
        if extra is None:
            self.gates[i, ridge] = gate
        else:
            openings = x[n_good::sites]
            baseline = (openings @ self.gates[i, ridge].T).mean()
            response = (openings @ gate.T).mean()
            if response.abs() > 1e-12:
                gate.mul_(baseline / response)
            elif baseline.abs() > 1e-12:
                raise ValueError(f"Degenerate preservation gate at layer {i}")
            if not torch.isfinite(gate).all():
                raise ValueError(f"Nonfinite preservation gate at layer {i}")
        return gate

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
                raise ValueError("Nonfinite held-out Raven guard responses")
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
            raise ValueError("Nonfinite Raven stream inputs")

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

    def coefficients(self, indices, p, protected=None):
        """Combine output axes with one input gate per writer.

        The resulting matrix has rank at most one before weight rounding,
        regardless of how many output components are retained.
        """
        rows = [self.layers.index(i) for i in indices]
        transform = allocation(self.mix[rows], self.steps[rows])
        mode = getattr(p, "input_fit", 0)
        if mode == 2:
            if p.source != self.peak:
                raise ValueError("Displacement fitting requires the discovered peak")
            return {
                i: self.displaced(i, p, mix)
                for i, mix in zip(indices, transform, strict=True)
            }
        coords = transform @ self.coords[self.sources.index(p.source), :, : p.rank]
        return {
            i: v.float()[:, None]
            * (
                self.scaled[i, p.ridge][0][:1].float()
                if mode == 1
                else self.protected_gates[protected[i], p.ridge, i]
                if protected and i in protected
                else self.gates[i, p.ridge]
            )
            for i, v in zip(indices, coords, strict=True)
        }

    def evidence(self):
        return {
            **{
                f"{name}.{self.ridges.index(r)}.{i}": tensor.contiguous()
                for (i, r), pair in self.scaled.items()
                for name, tensor in zip(
                    ("scaled_inputs", "scaled_gram"), pair, strict=True
                )
            },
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
