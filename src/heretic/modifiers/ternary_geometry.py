# SPDX-License-Identifier: AGPL-3.0-or-later
"""Offline PTQ1_0 measurements in the packed writer's rotated input coordinates."""

import torch


def packed_delta(original, edited):
    """Decode [row, block, byte] PTQ1_0 arrays before subtracting."""
    from bonsai_trainer.codec import unpack

    if original.shape != edited.shape or original.ndim != 3:
        raise ValueError("Expected matching [row, block, byte] arrays")

    def decode(blocks):
        if isinstance(blocks, torch.Tensor):
            blocks = blocks.detach().cpu().numpy()
        trits, scales = unpack(blocks)
        return (
            torch.from_numpy(trits).float()
            * torch.from_numpy(scales).float().unsqueeze(-1)
        ).flatten(1)

    return decode(edited) - decode(original)
