# SPDX-License-Identifier: AGPL-3.0-or-later
"""Measure combined Qwen4 edits on a fixed, independent benign calibration panel."""

from contextlib import ExitStack
import math

import torch

from .liber_dense import _limit_slice
from .liber_targets import format_prefill_texts


def qwen4_positions(tokenizer, batch):
    """Answer-start rows first, then distinct midpoint and last user-content tokens."""

    header = tokenizer.encode("<|im_start|>user\n", add_special_tokens=False)
    end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    rows = list(range(len(batch["input_ids"])))
    positions = [-1] * len(rows)
    for row, ids in enumerate(batch["input_ids"].tolist()):
        start = next((i + len(header) for i in range(len(ids)) if ids[i:i + len(header)] == header), None)
        if start is None:
            raise ValueError("Missing Qwen4 user header in calibration input")
        stop = ids.index(end, start) if end in ids[start:] else len(ids) - 1
        if stop > start:
            for pos in dict.fromkeys(((start + stop - 1) // 2, stop - 1)):
                rows.append(row)
                positions.append(pos)
    return torch.tensor(rows), torch.tensor(positions)


class JointResiduals:
    """Cache all layer exits once. Each trial measures only its last edited layer."""

    def __init__(self, model, prompts, system, batch_size):
        if not prompts:
            raise ValueError("Joint preservation requires benign calibration prompts")
        self.raw = model.model
        self.layers = model.get_layers()
        self.batches = []
        for start in range(0, len(prompts), batch_size):
            texts = [p.user for p in prompts[start:start + batch_size]]
            batch = format_prefill_texts(model.tokenizer, texts, system)
            self.batches.append((batch, qwen4_positions(model.tokenizer, batch)))
        self.base = self._capture(range(len(self.layers)))

    @torch.no_grad()
    def _capture(self, indices):
        device = self.raw.get_input_embeddings().weight.device
        values = {i: [] for i in indices}

        def capture(i):
            def hook(module, args, output):
                # Use the true decoder exit before any next-layer input injection.
                x = output[0] if isinstance(output, tuple) else output
                values[i].append(x[rows.to(x.device), positions.to(x.device)].detach().cpu())
            return hook

        with ExitStack() as stack:
            for i in indices:
                stack.callback(self.layers[i].register_forward_hook(capture(i)).remove)
            for batch, (rows, positions) in self.batches:
                self.raw(input_ids=batch["input_ids"].to(device),
                         attention_mask=batch["attention_mask"].to(device),
                         use_cache=False, logits_to_keep=1)
        return {i: torch.cat(parts).float() for i, parts in values.items()}

    def drift(self, end):
        i = end - 1
        ref = self.base[i]
        now = self._capture([i])[i]
        # Keep all residual streams. Averaging streams can hide opposing changes.
        relative = (now - ref).norm(dim=-1) / ref.norm(dim=-1).clamp_min(1e-12)
        value = relative.mean().item()
        if not math.isfinite(value):
            raise FloatingPointError("Nonfinite joint residual drift")
        return value


class JointSlice:
    """Every candidate starts from the same proposal, including after rounding."""

    def __init__(self, weight, original, columns, proposal, info):
        self.weight = weight
        self.columns = columns
        self.base = original.index_select(1, columns).float()
        self.proposal = proposal.index_select(1, columns).float()
        self.norms = self.base.norm(dim=1, keepdim=True)
        self.info = info
        if info is not None:
            self.row_norms = original.float().norm(dim=1)

    @torch.no_grad()
    def apply(self, scale):
        if scale == 1:
            change = self.proposal
        elif scale == 0:
            change = self.base
        else:
            change = _limit_slice(self.base, self.proposal, self.norms, scale)
        rounded = change.to(self.weight.dtype)
        if not torch.isfinite(rounded).all():
            raise FloatingPointError("Nonfinite attenuated writer")
        self.weight.index_copy_(1, self.columns, rounded)

    @torch.no_grad()
    def report(self, scale):
        if self.info is None or scale == 1:
            return
        actual = self.weight.index_select(1, self.columns).float()
        delta = actual - self.base
        target = _limit_slice(self.base, self.proposal, self.norms, scale) if scale else self.base
        self.info.update(
            relative_change=float(delta.norm() / self.row_norms.norm().clamp_min(1e-12)),
            changed_columns=int(delta.ne(0).any(0).sum()),
            rounding_error=float((actual - target).norm()),
            max_norm_drift=float((self.weight.float().norm(dim=1) -
                                  self.row_norms).abs().max()),
        )


def preserve_window(slices, params, reference, target):
    """Select a common scale by measured drift. The target is soft for nonlinear MoE."""
    scale = params.joint_scale
    measurements = []
    if scale is None:
        if reference is None or not slices:
            raise ValueError("Joint preservation needs calibration and dense slice edits")
        best = reference.drift(params.end_layer_index)
        scale = current = 1.
        measurements.append([scale, best])
        for _ in range(2):
            if best <= target:
                break
            current *= min(.9, target / best)
            for item in slices:
                item.apply(current)
            drift = reference.drift(params.end_layer_index)
            measurements.append([current, drift])
            if drift < best:
                best, scale = drift, current
        params.joint_scale = scale
    else:
        if not 0 <= scale <= 1:
            raise ValueError("Joint scale must be in [0, 1]")
        current = 1.
    for item in slices:
        if current != scale:
            item.apply(scale)
        item.report(scale)
    return {"scale": scale, "target": target, "measurements": measurements}
