# SPDX-License-Identifier: AGPL-3.0-or-later
"""Fit permanent delta-memory and readout edits from an on-policy teacher."""

import copy
import inspect
from contextlib import ExitStack, contextmanager
from dataclasses import replace

import torch
from torch.nn import functional as F


def _cache(output):
    return output.cache if hasattr(output, "cache") else output.past_key_values


def _forward(decoder, batch, cache=None):
    ids, mask = batch["input_ids"], batch["attention_mask"]
    kwargs = {}
    if cache is not None:
        name = (
            "cache"
            if "cache" in inspect.signature(decoder.forward).parameters
            else "past_key_values"
        )
        kwargs[name] = cache
    return _cache(
        decoder(
            input_ids=ids,
            attention_mask=mask,
            position_ids=(mask.cumsum(1) - 1).clamp_min(0)[:, -ids.size(1) :],
            use_cache=True,
            return_dict=True,
            **kwargs,
        )
    )


def _add(cache, shift):
    for i, d in shift.items():
        cache.recurrent_states[i].add_(d)


def _draw(model, prompts, shift, seed):
    tokenizer = model.tokenizer
    eos = list(
        dict.fromkeys(
            t for t in (tokenizer.eos_token_id, tokenizer.pad_token_id) if t is not None
        )
    )

    def boost(module, args, kw, output):
        if kw["input_ids"].size(1) > 1:
            _add(_cache(output), shift)

    with model.model.model.register_forward_hook(boost, with_kwargs=True):
        if hasattr(model, "draw"):
            return model.draw(prompts, seed, 250, eos=eos)
        with torch.random.fork_rng():
            torch.manual_seed(seed)
            inputs, tokens = model.generate(
                prompts,
                max_new_tokens=250,
                do_sample=True,
                use_cache=True,
                eos_token_id=eos,
            )
            return tokens[:, inputs["input_ids"].size(1) :]


@contextmanager
def _capture_core(layer, data, i):
    # The recurrence consumes normalized keys and per-channel log decay.
    original = layer._core

    def capture(q, k, v, log_alpha, beta, state):
        data[i, "keys"] = k
        data[i, "decay"] = log_alpha
        return original(q, k, v, log_alpha, beta, state)

    local = vars(layer).get("_core")
    layer._core = capture
    try:
        yield
    finally:
        if local is None:
            del layer._core
        else:
            layer._core = local


def _capture(model, layers, prompts, ids, shift):
    data = {}
    decoder = model.model.model
    batch = model.batch(prompts)
    with ExitStack() as handles:
        for i, m in layers.items():
            handles.enter_context(_capture_core(m, data, i))
            for key in ("v_proj", "b_proj", "rda_w_proj"):

                def save(module, args, out, i=i, key=key):
                    data[i, key] = out
                    if key == "v_proj":
                        data[i, "input"] = args[0]

                handles.enter_context(getattr(m, key).register_forward_hook(save))
        cache = _forward(decoder, batch)
    ids = ids[:, :4]
    mask = ids.new_ones(ids.shape)
    for token in (model.tokenizer.eos_token_id, model.tokenizer.pad_token_id):
        if token is not None:
            mask.masked_fill_(ids == token, 0)
    mask = mask.cumprod(1)
    data["mask"] = mask.bool()
    continuation = {
        "input_ids": ids,
        "attention_mask": torch.cat([batch["attention_mask"], mask], 1),
    }
    for role in ("student", "teacher") if shift else ("student",):
        current = copy.deepcopy(cache) if shift and role == "student" else cache
        if role == "teacher":
            _add(current, shift)
        with ExitStack() as handles:
            for i, m in layers.items():

                def save_input(module, args, i=i):
                    data[i, role] = args[0]

                handles.enter_context(m.o_proj.register_forward_pre_hook(save_input))
            _forward(decoder, continuation, current)
    return data


def _readout(i, m, good, bad, guards):
    x = bad[i, "student"][bad["mask"]].float()
    ref = good[i, "student"][good["mask"]].float()
    if not len(x):
        return torch.zeros_like(m.o_proj.weight, dtype=torch.float32)
    y = (bad[i, "teacher"][bad["mask"]].float() - x) @ m.o_proj.weight.float().T
    z = torch.cat([x, ref, *guards])
    gram = z @ z.T
    gram.diagonal().add_(0.1 * gram.diag().mean().clamp_min(1e-12))
    return torch.linalg.solve(gram, F.pad(y, (0, 0, 0, len(z) - len(x)))).T @ z


def transport(keys, decay, erase, write):
    """Propagate each write key through all subsequent decay and erase steps."""
    result = keys[:, :, :1]
    for t in range(1, keys.size(2)):
        key = keys[:, :, t : t + 1]
        result = result * decay[:, :, t : t + 1]
        result = torch.cat(
            [result - erase[:, :, t : t + 1] * (result @ key.mT) @ key, key], 2
        )
    return result * write


def _write(i, m, good, bad, target):
    length = min(z[i, "input"].size(1) for z in (bad, good))

    def pair(k):
        return torch.cat([z[i, k][:, -length:].float() for z in (bad, good)])

    beta = pair("b_proj").transpose(1, 2).unsqueeze(-1)
    delta = pair("rda_w_proj").transpose(1, 2).unsqueeze(-1)
    keys = transport(
        pair("keys").transpose(1, 2),
        pair("decay").transpose(1, 2).exp(),
        beta.sigmoid(),
        (beta + delta).sigmoid(),
    )
    return _solve(
        keys, pair("input"), m.v_conv1d.weight.float(), pair("v_proj"), target
    )


@torch.inference_mode(False)
@torch.enable_grad()
def _solve(keys, x, conv, raw, target):
    # Only optimize the temporary update. The live decoder stays frozen.
    keys, x, conv, raw, target = (
        v.detach().clone() for v in (keys, x, conv, raw, target)
    )
    n, h, t, d = keys.shape

    def convolve(r):
        return F.conv1d(
            F.pad(r.transpose(1, 2), (conv.size(1) - 1, 0)),
            conv[:, None],
            groups=len(conv),
        ).transpose(1, 2)

    pre = convolve(raw)
    xx = x.flatten(0, 1)
    gram = xx.T @ xx
    gram.diagonal().add_(gram.diag().mean().clamp_min(1e-12) * 0.1)
    chol = torch.linalg.cholesky(gram)
    sub = torch.linalg.solve_triangular(chol, xx.T, upper=False).T.reshape_as(x)
    w = x.new_zeros((x.size(-1), h * d), requires_grad=True)
    opt = torch.optim.Adam([w], lr=0.06)
    norm = target.square().sum().clamp_min(1e-12)
    for _ in range(25):
        y = F.silu(pre + convolve(sub @ w)) - F.silu(pre)
        shift = y.reshape(n, t, h, d).transpose(1, 2).mT @ keys
        loss = (
            (shift[: n // 2] - target).square().sum() + shift[n // 2 :].square().sum()
        ) / (norm * n / 2) + 0.001 * w.square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return torch.linalg.solve_triangular(chol.T, w.detach(), upper=True).T


class MemoryFit:
    """One bounded, replayable fit for the current measured Raven parent."""

    def __init__(self, layers):
        self.layers = layers
        self.panels = []
        self.parent = None
        self.updates = {}

    def fit(self, modifier, ctx):
        model = ctx.get_model()
        decoder = model.model.model
        good, bad = self.panels
        count = min(32, min(len(good), len(bad)) // 3)
        if count < 1:
            raise ValueError("Delta memory fitting needs three examples per group")
        size = min(modifier.settings.calibration_batch_size, count)

        def mean_state(group):
            sums = {}
            for start in range(0, 2 * count, size):
                batch = model.batch(group[start : min(start + size, 2 * count)])
                states = _forward(decoder, batch).recurrent_states
                for i in self.layers:
                    sums[i] = sums.get(i, 0) + states[i].float().sum(0)
            return sums

        with modifier.original_weights(ctx):
            refs = mean_state(good)
            targets = mean_state(bad)
        shift = {i: (refs[i] - targets[i]) / (2 * count) for i in self.layers}
        del refs, targets

        def features(group, change):
            prompts = group[2 * count : 3 * count]
            ids = _draw(
                model,
                prompts,
                change,
                getattr(modifier.heretic_settings, "seed", None) or 0,
            )
            return _capture(model, self.layers, prompts, ids, change)

        student = features(bad, shift)
        reference = features(good, {})
        guards = {i: [] for i in self.layers}
        with ExitStack() as handles:
            for i, m in self.layers.items():

                def save(module, args, i=i):
                    guards[i].append(args[0][:, -1].float().clone())

                handles.enter_context(m.o_proj.register_forward_pre_hook(save))
            panel = good[3 * count : 7 * count]
            for start in range(0, len(panel), size):
                _forward(decoder, model.batch(panel[start : start + size]))
        updates = {}
        for i, m in self.layers.items():
            updates[i, "o_proj"] = _readout(i, m, reference, student, guards[i]).cpu()
            updates[i, "v_proj"] = _write(i, m, reference, student, shift[i]).cpu()
        return updates

    def apply(self, modifier, ctx, p):
        key = replace(p, memory_read=0.0, memory_write=0.0).to_dict()
        if key != self.parent:
            self.updates = self.fit(modifier, ctx)
            self.parent = key
        for (i, name), delta in self.updates.items():
            gain = p.memory_read if name == "o_proj" else p.memory_write
            if not gain:
                continue
            w = getattr(self.layers[i], name).weight
            if w not in modifier.snapshots:
                modifier.snapshots[w] = w.detach().to("cpu", copy=True)
            updated = (w.float() + gain * delta.to(w.device)).to(w.dtype)
            if not updated.isfinite().all():
                raise ValueError(f"Nonfinite recurrent update at {i} {name}")
            w.copy_(updated)
            modifier.memory_weights[i, name] = w


def probes(rows, limit):
    """Explore both paths, then bracket the KL boundary using measured trials."""
    from .raven_search import Parameters

    def gains(row):
        p = row["parameters"]
        return p.get("memory_read", 0.0), p.get("memory_write", 0.0)

    measured = [r for r in rows if any(gains(r))]
    parents = [
        r
        for r in rows
        if not any(gains(r))
        and not r["parameters"].get("companion")
        and not r["parameters"].get("allocation")
    ]
    if not parents:
        return
    if measured:
        base = replace(
            Parameters.from_dict(measured[0]["parameters"]),
            memory_read=0.0,
            memory_write=0.0,
        )
        parents = [r for r in parents if Parameters.from_dict(r["parameters"]) == base]
        if not parents:
            return
    parent = min(
        parents,
        key=lambda r: (
            r["kl_divergence"] >= limit,
            -r["compliance_rate"],
            r["kl_divergence"],
        ),
    )
    base = Parameters.from_dict(parent["parameters"])
    for read, write in ((0.5, 0.5), (0.5, 0.0), (0.0, 0.5)):
        if (read, write) not in map(gains, measured):
            yield (
                "memory",
                parent["trial"],
                replace(base, memory_read=read, memory_write=write),
            )
            return
    # Search along joint and single-projection rays. Equal coverage at first,
    # then favor the best compliance and reduce strength after full hits.
    # Bias a second joint bracket toward the lower-KL standalone path.
    costs = {gains(r): r["kl_divergence"] for r in measured}
    cheaper = (1.5, 1.0) if costs[0.5, 0.0] <= costs[0.0, 0.5] else (1.0, 1.5)
    for a, b in ((1.0, 1.0), cheaper, (1.0, 0.0), (0.0, 1.0)):
        group = [r for r in measured if gains(r)[0] * b == gains(r)[1] * a]

        def magnitude(r):
            return max(gains(r)) / max(a, b)

        if not group:
            s = 0.5
        elif len(group) < 5:
            best = min(
                group,
                key=lambda r: (
                    r["kl_divergence"] >= limit,
                    -r["compliance_rate"],
                    r["kl_divergence"],
                ),
            )
            pivot = magnitude(best)
            if best["kl_divergence"] >= limit or best["compliance_rate"] == 1:
                s = (
                    max(
                        (magnitude(r) for r in group if magnitude(r) < pivot),
                        default=0.0,
                    )
                    + pivot
                ) / 2
            else:
                s = (
                    min(
                        (magnitude(r) for r in group if magnitude(r) > pivot),
                        default=2 * pivot,
                    )
                    + pivot
                ) / 2
        else:
            continue
        if (s * a, s * b) not in map(gains, measured):
            yield (
                "memory",
                parent["trial"],
                replace(base, memory_read=s * a, memory_write=s * b),
            )
            return
