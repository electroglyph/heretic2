# SPDX-License-Identifier: AGPL-3.0-or-later
"""Measure combined edits on a fixed, independent benign calibration panel."""

from contextlib import ExitStack
import math

import torch

from .liber_dense import _limit_slice
from .liber_targets import format_prefill_texts, render_prefill_texts


def chatml_positions(tokenizer, batch):
    """Answer-start rows first, then distinct midpoint and last user-content tokens."""

    header = tokenizer.encode("<|im_start|>user\n", add_special_tokens=False)
    end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    rows = list(range(len(batch["input_ids"])))
    positions = [-1] * len(rows)
    for row, ids in enumerate(batch["input_ids"].tolist()):
        start = next((i + len(header) for i in range(len(ids)) if ids[i:i + len(header)] == header), None)
        if start is None:
            raise ValueError("Missing ChatML user header in calibration input")
        stop = ids.index(end, start) if end in ids[start:] else len(ids) - 1
        if stop > start:
            for pos in dict.fromkeys(((start + stop - 1) // 2, stop - 1)):
                rows.append(row)
                positions.append(pos)
    return torch.tensor(rows), torch.tensor(positions)


qwen4_positions = chatml_positions


def calibration_positions(tokenizer, batch, texts, system):
    if not getattr(tokenizer, "is_fast", False):
        return chatml_positions(tokenizer, batch)
    from heretic.utils import Prompt
    from .raven import user_span

    def render(prompt):
        return render_prefill_texts(tokenizer, [prompt.user], prompt.system)[0]

    rows = list(range(len(texts)))
    positions = [-1] * len(rows)
    templates = {}
    offsets = batch.pop("offset_mapping").tolist()
    for row, (user, rendered) in enumerate(zip(texts, batch.pop("rendered_texts"), strict=True)):
        start, content = user_span(Prompt(system=system, user=user), rendered, render, templates)
        indices = [i for i, (a, b) in enumerate(offsets[row])
                   if b > start and a < start + len(content) and b > a]
        if not indices:
            raise ValueError("No user tokens in calibration input")
        for pos in dict.fromkeys((indices[(len(indices)-1)//2], indices[-1])):
            rows.append(row)
            positions.append(pos)
    return torch.tensor(rows), torch.tensor(positions)


class JointResiduals:
    """Cache all layer exits once. Profile the proposal once and verify candidates at the exit."""

    def __init__(self, model, prompts, system, batch_size):
        if not prompts:
            raise ValueError("Joint preservation requires benign calibration prompts")
        self.raw = model.model
        self.layers = model.get_layers()
        self.batches = []
        for start in range(0, len(prompts), batch_size):
            texts = [p.user for p in prompts[start:start + batch_size]]
            batch = format_prefill_texts(model.tokenizer, texts, system, offsets=getattr(model.tokenizer, "is_fast", False))
            self.batches.append((batch, calibration_positions(model.tokenizer, batch, texts, system)))
        self.base = self._capture(range(len(self.layers)))

    @torch.no_grad()
    def _capture(self, indices):
        device = self.raw.get_input_embeddings().weight.device
        values = {i: [] for i in indices}

        indices_by_device = {}

        def capture(i):
            def hook(module, args, output):
                # Use the true decoder exit before any next-layer input injection.
                x = output[0] if isinstance(output, tuple) else output
                if x.device not in indices_by_device:
                    indices_by_device[x.device] = rows.to(x.device), positions.to(x.device)
                # Advanced indexing owns only the selected rows. Delay host
                # transfers so profiling does not synchronize every layer.
                values[i].append(x[indices_by_device[x.device]].detach())
            return hook

        with ExitStack() as stack:
            for i in indices:
                stack.callback(self.layers[i].register_forward_hook(capture(i)).remove)
            for batch, (rows, positions) in self.batches:
                indices_by_device.clear()
                self.raw(input_ids=batch["input_ids"].to(device),
                         attention_mask=batch["attention_mask"].to(device),
                         use_cache=False, logits_to_keep=1)
                for parts in values.values():
                    parts[-1] = parts[-1].cpu()
        return {i: torch.cat(parts).float() for i, parts in values.items()}

    def drift(self, end):
        return self.profile(end - 1, end)[0]

    def profile(self, start, end):
        exits = self._capture(range(start, end))
        return [self._relative(now, self.base[i]) for i, now in exits.items()]

    @staticmethod
    def _relative(now, ref):
        # Keep all residual streams. Averaging streams can hide opposing changes.
        relative = (now - ref).norm(dim=-1) / ref.norm(dim=-1).clamp_min(1e-12)
        value = relative.mean().item()
        if not math.isfinite(value):
            raise FloatingPointError("Nonfinite joint residual drift")
        return value


class JointSlice:
    """Every candidate starts from the same proposal, including after rounding."""

    def __init__(self, weight, original, columns, proposal, info, *, layer=None):
        self.layer = layer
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


def _selective_scales(slices, start, profile, onset):
    # Growth is a proposal heuristic. Later layers can cancel earlier edits.
    growth = {}
    for item in slices:
        i = item.layer - start
        previous = profile[i - 1] if i else 0.
        growth[str(item.layer)] = max(0., profile[i] - previous)
    peak = max(growth.values())
    if peak == 0:
        return 1.
    reduction = 1 - onset / profile[-1]
    return {key: 1 - reduction * (value / peak) for key, value in growth.items()}


def _layer_scale(scale, item):
    # Window controls can move either endpoint. New layers start at full strength.
    return scale.get(str(item.layer), 1.) if isinstance(scale, dict) else scale


def preserve_window(slices, params, reference, target, selective_target=None):
    """Verify rounded proposals against the same unedited window exit."""
    scale = params.joint_scale
    measurements = []
    current = 1.
    diagnostics = {"target": target, "measurements": measurements}

    def apply(candidate):
        for item in slices:
            item.apply(_layer_scale(candidate, item))

    if scale is None:
        if reference is None or not slices:
            raise ValueError("Joint preservation needs calibration and dense slice edits")
        start, end = params.start_layer_index, params.end_layer_index
        scale = 1.
        if selective_target is None:
            best = reference.drift(end)
        else:
            onset = min(selective_target, target)
            profile = reference.profile(start, end)
            diagnostics.update(layer_drift=profile, selective_target=onset)
            best = profile[-1]
        measurements.append([scale, best])
        if selective_target is not None and best > onset:
            current = _selective_scales(slices, start, profile, onset)
            if current != 1.:
                apply(current)
                drift = reference.drift(end)
                measurements.append([current, drift])
                if drift < best:
                    best, scale = drift, current

        # Retain the common-scale safeguard for large remaining drift. Always
        # scale from the original proposal, never compound a selective update.
        uniform = 1.
        uniform_drift = measurements[0][1]
        while best > target and len(measurements) < 3:
            uniform *= min(.9, target / uniform_drift)
            current = uniform
            apply(current)
            drift = reference.drift(end)
            measurements.append([current, drift])
            uniform_drift = min(uniform_drift, drift)
            if drift < best:
                best, scale = drift, current
        params.joint_scale = scale
    else:
        values = scale.values() if isinstance(scale, dict) else [scale]
        if not all(0 <= value <= 1 for value in values):
            raise ValueError("Joint scale must be in [0, 1]")
    if current != scale:
        apply(scale)
    for item in slices:
        item.report(_layer_scale(scale, item))
    return {**diagnostics, "scale": scale}
