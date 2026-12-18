# SPDX-License-Identifier: AGPL-3.0-or-later
"""Experimental input-space preservation for dense Raven and sparse ARA fits."""

import torch


class InputProjection:
    """Remove the numerical row span of an independent calibration panel."""

    def __init__(self, references, columns=None):
        self.columns = columns
        x = references if columns is None else references[:, columns]
        if x.ndim != 2 or not x.numel() or not x.isfinite().all():
            raise ValueError("Expected a nonempty finite calibration matrix")
        _, values, axes = torch.linalg.svd(x.double(), full_matrices=False)
        cutoff = values[0] * max(x.shape) * torch.finfo(x.dtype).eps
        self.axes = axes[values > cutoff]
        if len(self.axes) == x.shape[1]:
            raise ValueError("No unprotected input dimension remains")

    def __call__(self, rows):
        """Apply the same factored projector to design rows and coefficient rows."""
        x = rows if self.columns is None else rows[:, self.columns]
        y = x.double()
        result = (y - (y @ self.axes.T) @ self.axes).to(rows.dtype)
        if self.columns is None:
            return result
        sparse = torch.zeros_like(rows)
        sparse[:, self.columns] = result
        return sparse


def projected_fit(project, good, bad, targets, ridge, extra=None):
    """Solve Raven's balanced ridge in the complement of the protected span."""
    from .raven import fit_coefficients

    if extra is not None:
        good = torch.cat((good, extra))
        targets = torch.cat((targets.new_zeros(len(extra), targets.size(1)), targets))
    design = project(torch.cat((good, bad)))
    return project(fit_coefficients(design, targets, len(good), ridge))
