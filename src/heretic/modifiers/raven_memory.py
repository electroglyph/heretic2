# SPDX-License-Identifier: AGPL-3.0-or-later
"""Fit permanent delta-memory and readout edits from an on-policy teacher."""

import copy
import inspect
import math
from contextlib import ExitStack, contextmanager
from dataclasses import replace

import torch
from torch.nn import functional as F


def _cache(output):
    return output.cache if hasattr(output, "cache") else output.past_key_values


def _supported(fn, **options):
    params = inspect.signature(fn).parameters
    if any(p.kind == p.VAR_KEYWORD for p in params.values()):
        return options
    return {key: value for key, value in options.items() if key in params}


def _forward(decoder, batch, cache=None):
    ids, mask = batch["input_ids"], batch["attention_mask"]
    kwargs = _supported(
        decoder.forward,
        position_ids=(mask.cumsum(1) - 1).clamp_min(0)[:, -ids.size(1) :],
        return_dict=True,
    )
    if cache is not None:
        name = (
            "cache"
            if "cache" in inspect.signature(decoder.forward).parameters
            else "past_key_values"
        )
        kwargs[name] = cache
    return _cache(decoder(input_ids=ids, attention_mask=mask, use_cache=True, **kwargs))


def _state(cache, i):
    if isinstance(cache, list):
        return cache[i]["state"]
    getter = getattr(cache, "get_recurrent_state", None)
    if callable(getter):
        return getter(i)
    if hasattr(cache, "recurrent_states"):
        return cache.recurrent_states[i]
    return cache.layers[i].recurrent_states


def _output(m):
    return m.out_proj if hasattr(m, "in_proj_qkv") else m.o_proj


def _add(cache, shift):
    for i, d in shift.items():
        _state(cache, i).add_(d)


def _draw(model, prompts, shift, seed):
    tokenizer = model.tokenizer
    eos = list(
        dict.fromkeys(
            t for t in (tokenizer.eos_token_id, tokenizer.pad_token_id) if t is not None
        )
    )

    applied = False

    def boost(module, args, kw, output):
        nonlocal applied
        if shift and not applied:
            _add(_cache(output), shift)
            applied = True

    with model.model.model.register_forward_hook(boost, with_kwargs=True):
        if hasattr(model, "draw"):
            return model.draw(prompts, seed, 250, eos=eos)
        with torch.random.fork_rng():
            torch.manual_seed(seed)
            inputs, tokens = model.generate(
                prompts,
                max_new_tokens=250,
                do_sample=True,
                **_supported(model.generate, use_cache=True, eos_token_id=eos),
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


@contextmanager
def _capture_writes(m, data, i):
    from unittest.mock import patch

    tiles = []
    with patch.object(
        m, "capture_writes", lambda *values: tiles.append(values), create=True
    ):
        yield
    for name, chunks in zip(
        ("input", "raw", "keys", "beta", "decay"), zip(*tiles), strict=True
    ):
        data[i, name] = torch.cat(chunks, dim=1) if len(chunks) > 1 else chunks[0]


def _capture(model, layers, prompts, ids, shift):
    data = {}
    decoder = model.model.model
    batch = model.batch(prompts)
    with ExitStack() as handles:
        for i, m in layers.items():
            if getattr(m, "recurrent_value", None) is not None:
                handles.enter_context(_capture_writes(m, data, i))
                continue
            if hasattr(m, "in_proj_qkv"):
                fields = ("in_proj_qkv", "in_proj_a", "in_proj_b")
            else:
                handles.enter_context(_capture_core(m, data, i))
                fields = ("v_proj", "b_proj", "rda_w_proj")
            for key in fields:

                def save(module, args, out, i=i, key=key):
                    data[i, key] = out
                    if key in ("v_proj", "in_proj_qkv"):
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

                handles.enter_context(_output(m).register_forward_pre_hook(save_input))
            _forward(decoder, continuation, current)
    return data


def _readout(i, m, good, bad, guards):
    x = bad[i, "student"][bad["mask"]].float()
    ref = good[i, "student"][good["mask"]].float()
    if not len(x):
        return torch.zeros_like(_output(m).weight, dtype=torch.float32)
    y = (bad[i, "teacher"][bad["mask"]].float() - x) @ _output(m).weight.float().T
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


def _fused_inputs(m, qkv, a, b):
    k = m.num_k_heads * m.head_k_dim
    kernel = m.conv1d.weight[:, 0].float()
    key = qkv[..., k : 2 * k].transpose(1, 2)
    key = (
        F.silu(
            F.conv1d(
                F.pad(key, (kernel.size(1) - 1, 0)), kernel[k : 2 * k, None], groups=k
            )
        )
        .to(m.in_proj_qkv.weight.dtype)
        .float()
    )
    key = key.reshape(len(key), m.num_k_heads, m.head_k_dim, -1).mT
    key = key * torch.rsqrt(key.square().sum(-1, keepdim=True) + 1e-6)
    key = key.repeat_interleave(m.num_v_heads // m.num_k_heads, dim=1)
    decay = (-m.A_log.float().exp() * F.softplus(a + m.dt_bias.float())).exp()
    beta = (
        b.to(m.in_proj_b.weight.dtype).sigmoid().float().transpose(1, 2).unsqueeze(-1)
    )
    keys = transport(key, decay.transpose(1, 2).unsqueeze(-1), beta, beta)
    return qkv[..., 2 * k :], kernel[2 * k :], keys


def multi_write_keys(keys, beta, decay):
    """Flatten updates in token order, applying decay only before the first."""
    steps = keys.shape[3]
    factors = decay.new_ones((*decay.shape, steps))
    factors[..., 0] = decay

    def sequence(x):
        return x.transpose(1, 2).flatten(2, 3)

    gates = sequence(beta).unsqueeze(-1)
    return transport(sequence(keys), sequence(factors).unsqueeze(-1), gates, gates)


def _write(i, m, good, bad, target):
    multi = getattr(m, "recurrent_value", None) is not None
    fused = hasattr(m, "in_proj_qkv")
    lengths = [z[i, "input"].size(1) for z in (bad, good)]
    length = max(lengths) if fused or multi else min(lengths)

    def pair(name):
        # Preserve causal convolution history for unequal length panels.
        chunks = []
        for group in (bad, good):
            x = group[i, name].float()
            pad = (0, 0) * (x.ndim - 2) + (length - x.size(1), 0)
            chunks.append(F.pad(x, pad) if x.size(1) != length else x)
        return torch.cat(chunks)

    if multi:
        keys = multi_write_keys(pair("keys"), pair("beta"), pair("decay"))
        raw = pair("raw")
        conv = m.convolution[-raw.size(-1) :].float()
        return _solve(keys, pair("input"), conv, raw, target)
    if fused:
        raw, conv, keys = _fused_inputs(
            m, pair("in_proj_qkv"), pair("in_proj_a"), pair("in_proj_b")
        )
        # Transformers stores [head,key,value]. The shared solver is value-first.
        return _solve(keys, pair("input"), conv, raw, target.mT)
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
    n, h, steps, _ = keys.shape
    t = raw.size(1)
    updates = steps // t
    d = raw.shape[-1] // (h * updates)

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
    w = x.new_zeros((x.size(-1), raw.size(-1)), requires_grad=True)
    opt = torch.optim.Adam([w], lr=0.06)
    norm = target.square().sum().clamp_min(1e-12)
    for _ in range(25):
        y = F.silu(pre + convolve(sub @ w)) - F.silu(pre)
        values = y.reshape(n, t, h, updates, d).transpose(1, 2).flatten(2, 3)
        shift = values.mT @ keys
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
        self.costs = {}
        self.previous = None

    def restore_panels(self, modifier, ctx):
        from .raven_evaluation import prompt_id

        cfg = modifier.settings
        panels = []
        for spec, hashes in zip(
            (cfg.good_prompts, cfg.bad_prompts), modifier.prompt_hashes[:2], strict=True
        ):
            available = {prompt_id(p): p for p in ctx.load_prompts(spec)}
            panels.append([available[key] for key in hashes[cfg.probe_per_group :]])
        self.panels = panels

    def fit(self, modifier, ctx):
        if not self.panels:
            self.restore_panels(modifier, ctx)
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
                states = _forward(decoder, batch)
                for i in self.layers:
                    sums[i] = sums.get(i, 0) + _state(states, i).float().sum(0)
            return sums

        with modifier.original_weights(ctx):
            refs = mean_state(good)
            targets = mean_state(bad)
        shift = {i: (refs[i] - targets[i]) / (2 * count) for i in self.layers}
        del refs, targets

        def features(group, change):
            # Wide captures retain multiple projections and a cache copy. Limit
            # only this paired batch, preserving the state and guard panels.
            wide = any(
                hasattr(m, "in_proj_qkv")
                or getattr(m, "recurrent_value", None) is not None
                for m in self.layers.values()
            )
            prompts = group[2 * count : 2 * count + (size if wide else count)]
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

                handles.enter_context(_output(m).register_forward_pre_hook(save))
            panel = good[3 * count : 7 * count]
            for start in range(0, len(panel), size):
                _forward(decoder, model.batch(panel[start : start + size]))
        updates = {}
        for i, m in self.layers.items():
            fused = hasattr(m, "in_proj_qkv")
            output = "out_proj" if fused else "o_proj"
            value = "in_proj_qkv" if fused else "v_proj"
            if getattr(m, "recurrent_value", None) is not None:
                value = "wv"
            updates[i, output] = _readout(i, m, reference, student, guards[i]).cpu()
            updates[i, value] = _write(i, m, reference, student, shift[i]).cpu()
            for name, x in (
                (output, reference[i, "student"][reference["mask"]]),
                (value, reference[i, "input"]),
            ):
                # Measure relative perturbation on the reference panel.
                x = x.float()
                weight = getattr(m, name).weight[-updates[i, name].size(0) :].float()
                change = F.linear(x, updates[i, name].to(x.device))
                self.costs[i, name] = float(
                    change.norm() / F.linear(x, weight).norm().clamp_min(1e-12)
                )
        return updates

    def apply(self, modifier, ctx, p):
        key = parent_spec(p)
        if key != self.parent:
            current = (self.parent, self.updates, self.costs)
            if self.previous and self.previous[0] == key:
                self.parent, self.updates, self.costs = self.previous
            else:
                self.costs = {}
                try:
                    self.updates = self.fit(modifier, ctx)
                except BaseException:
                    self.costs = current[2]
                    raise
                self.parent = key
            self.previous = current
        scales = allocation(self.costs, p.memory_balance)
        for (i, name), delta in self.updates.items():
            gain = p.memory_read if name in ("o_proj", "out_proj") else p.memory_write
            if not gain:
                continue
            gain *= scales.get((i, name), 1.0)
            module = getattr(self.layers[i], name)
            w = module.weight
            if w not in modifier.snapshots:
                modifier.snapshots[w] = w.detach().to("cpu", copy=True)
            # The value block occupies the tail of a fused QKV projection.
            rows = w[-delta.size(0) :]
            updated = (rows.float() + gain * delta.to(w.device)).to(w.dtype)
            if not updated.isfinite().all():
                raise ValueError(f"Nonfinite recurrent update at {i} {name}")
            project = getattr(module, "raven_project", None)
            if project is None:
                rows.copy_(updated)
            else:
                # The codec needs the full matrix, including unchanged Q/K rows.
                target = w.detach().clone()
                target[-delta.size(0) :].copy_(updated)
                w.copy_(project(target))
            modifier.memory_weights[i, name] = w


def allocation(costs, balance):
    """Redistribute each projection's squared gain toward lower reference drift."""
    if not balance:
        return {}
    scales = {}
    for name in {name for _, name in costs}:
        group = sorted((cost, i) for (i, kind), cost in costs.items() if kind == name)
        median = group[len(group) // 2][0]
        if median <= 0:
            continue
        weights = {i: (1 + cost / median) ** -balance for cost, i in group}
        rms = math.sqrt(sum(v * v for v in weights.values()) / len(weights))
        scales.update({(i, name): v / rms for i, v in weights.items()})
    return scales


def parent_spec(p):
    return replace(p, memory_read=0.0, memory_write=0.0, memory_balance=0.0)


def joint_draw(history, limit=None):
    """Fit a continuous optimizer to this parent's completed recurrent edits."""
    import optuna

    from .raven_evaluation import search_score

    fields = ("memory_read", "memory_write", "memory_balance")
    # Let the local search expand the envelope as new successful gains arrive.
    space = {
        field: optuna.distributions.FloatDistribution(
            0.0,
            1.0
            if field == "memory_balance"
            else max(1.0, max(getattr(p, field) for _, p in history)),
        )
        for field in fields
    }
    strengths = [p.strength for _, p in history]
    space["strength"] = optuna.distributions.FloatDistribution(
        max(0.0625, min(strengths) / 2), min(8.0, max(strengths) * 2), log=True
    )
    sampler = optuna.samplers.TPESampler(
        seed=len(history), n_startup_trials=0, multivariate=True
    )
    study = optuna.create_study(direction="maximize", sampler=sampler)
    for row, p in history:
        study.add_trial(
            optuna.trial.create_trial(
                params={field: getattr(p, field) for field in space},
                distributions=space,
                value=search_score(row, limit=limit),
            )
        )
    params = study.ask(space).params
    return tuple(params[field] for field in space)


def _bracket(low, high, history, limit):
    """Bisect the remaining gap on one measured line after checkpoint replay."""
    fields = ("memory_read", "memory_write", "memory_balance", "strength")

    def point(p):
        return tuple(getattr(p, field) for field in fields)

    left, right = point(low), point(high)
    measured = {point(p): r["kl_divergence"] for r, p in history}
    while True:
        mid = tuple((a + b) / 2 for a, b in zip(left, right, strict=True))
        if mid == left or mid == right:
            return None
        if mid not in measured:
            return mid
        if measured[mid] < limit:
            left = mid
        else:
            right = mid


def probes(rows, limit):
    """Reconstruct parent-local searches from the current journal."""
    from .raven_search import Parameters

    def rank(r):
        return (-r["compliance_rate"], r["kl_divergence"])

    groups = {}
    measured = []
    anchors = {}
    for row in rows:
        spec = row["parameters"]
        if spec.get("companion"):
            continue
        p = Parameters.from_dict(spec)
        key = tuple(parent_spec(p).to_dict().items())
        if p.memory_read or p.memory_write:
            # Strength can evolve inside a lineage. Keep distinct standalone
            # parents separate, even if their windows otherwise match.
            anchor = anchors.get(row.get("parent_trial"))
            if anchor and replace(parent_spec(p), strength=anchor.strength) == anchor:
                key = tuple(anchor.to_dict().items())
            measured.append((key, row, p))
        else:
            anchors[row["trial"]] = p
            groups.setdefault(key, (row, []))
    if not groups:
        return
    for key, row, p in measured:
        if key in groups:
            groups[key][1].append((row, p))

    def parent_rank(key):
        r = groups[key][0]
        return rank(r)

    # Amortize refitting over a block and periodically explore a new parent.
    block, offset = divmod(len(measured), 4)
    # Reserve a block for the best feasible edit, including standalone
    # allocations. Keep raw compliance and fresh-window blocks independent.
    constrained = block % 4 == 2 and limit > 0
    feasible = [
        (rank(row), row["trial"], k)
        for k, (anchor, trials) in groups.items()
        for row in [anchor, *(r for r, _ in trials)]
        if constrained and row["kl_divergence"] < limit and row["compliance_rate"] > 0
    ]
    redirected = False
    if offset and measured[-1][0] in groups:
        key = measured[-1][0]
        # Give spatial exploration a real measurement. If an eligible
        # edit dominates its opening probe and later probes still trail
        # that edit, spend the remaining turns on a perfect edit above KL.
        if block % 4 == 3 and limit > 0:
            leader = min(measured, key=lambda item: rank(item[1]))
            best = leader[1]
            if best["compliance_rate"] == 1 and best["kl_divergence"] >= limit:
                recent = [r for k, r, _ in measured[-offset:] if k == key]
                if any(
                    r["kl_divergence"] < limit
                    and r["kl_divergence"] <= recent[0]["kl_divergence"]
                    and all(r["compliance_rate"] > q["compliance_rate"] for q in recent)
                    for r in rows
                ) and leader[0] in groups:
                    redirected = key != leader[0]
                    key = leader[0]
    elif feasible:
        key = min(feasible)[2]
    elif block % 2 and any(not g for _, g in groups.values()):
        # A new strength on the same arm and span is still local tuning.
        def geometry(p):
            return p.ara, p.center - p.left, p.center + p.right

        tried = {geometry(p) for _, _, p in measured}

        def priority(k):
            p = Parameters.from_dict(dict(k))
            _, lo, hi = geometry(p)
            if block % 4 == 3:
                # Alternate score-led discovery with spatial coverage. A weak
                # standalone edit can become strong after fitting recurrence.
                overlap = max(
                    (max(0, min(hi, b) - max(lo, a) + 1) /
                     (max(hi, b) - min(lo, a) + 1) for _, a, b in tried),
                    default=0.0,
                )
                return geometry(p) in tried, overlap, groups[k][0]["trial"]
            return geometry(p) in tried, parent_rank(k)

        key = min((k for k, (_, g) in groups.items() if not g), key=priority)
    elif measured and any(g for _, g in groups.values()):
        key = min(
            (k for k, (_, g) in groups.items() if g),
            key=lambda k: min(rank(r) for r, _ in groups[k][1]),
        )
    else:
        key = min(groups, key=parent_rank)
    parent, history = groups[key]
    base = Parameters.from_dict(parent["parameters"])
    seen = {
        (p.memory_read, p.memory_write, p.memory_balance, p.strength) for _, p in history
    }
    strength = base.strength
    if history:
        winner, p = min(
            history,
            key=lambda item: (constrained and item[0]["kl_divergence"] >= limit, rank(item[0])),
        )
        strength = p.strength

    def candidates():
        if history:
            # Once a parent has a perfect screen, narrow the measured KL
            # bracket in all four coordinates. Never mix unrelated windows.
            high, hp = min(history, key=lambda item: rank(item[0]))
            if high["compliance_rate"] == 1 and 0 < limit <= high["kl_divergence"]:
                below = [(r, q) for r, q in history if r["kl_divergence"] < limit]
                if parent["kl_divergence"] < limit:
                    below.append((parent, base))
                if below and len(history) > 1 and (constrained or redirected or offset == 1):
                    _, low = min(below, key=lambda item: rank(item[0]))
                    mid = _bracket(low, hp, history, limit)
                    if mid:
                        yield mid
                elif not below and (redirected or offset == 1):
                    # Follow the perfect edit's measured reductions even
                    # when a weaker edit raised KL. The lowest-KL point
                    # alone can keep proposing the same failed reduction.
                    measured = {
                        (q.memory_read, q.memory_write, q.memory_balance, q.strength): r
                        for r, q in history
                    }
                    point = (hp.memory_read, hp.memory_write, hp.memory_balance, hp.strength)
                    for _ in range(len(measured)):
                        read, write, balance, gain = point
                        drift = measured[point]["kl_divergence"]
                        scale = math.sqrt(limit / drift) if drift > limit else 0.875
                        point = (read * scale, write * scale, balance, max(0.0625, gain * scale))
                        if point not in measured:
                            yield point
                            break
            # Use the measured excess over this parent's own drift. Try one
            # smaller matched edit before polling unrelated read/write splits.
            drift = winner["kl_divergence"]
            floor = parent["kl_divergence"]
            if strength == base.strength and drift > limit > floor and (
                winner["compliance_rate"] == 1
                or (len(history) == 1 and rank(winner) >= rank(parent))
            ):
                factor = math.sqrt((limit - floor) / (drift - floor))
                yield p.memory_read * factor, p.memory_write * factor, p.memory_balance, strength
        yield 0.5, 0.5, 0.0, base.strength
        yield 0.5, 0.0, 0.0, base.strength
        yield 0.0, 0.5, 0.0, base.strength
        if not history:
            return
        costs = {
            (p.memory_read, p.memory_write): r["kl_divergence"]
            for r, p in history
            if not p.memory_balance and p.strength == base.strength
        }
        # Probe both the equal split and a split favoring the cheaper path.
        yield 0.25, 0.25, 0.0, base.strength
        read_cost, write_cost = (
            costs.get((0.5, 0.0), limit),
            costs.get((0.0, 0.5), limit),
        )
        total = max(read_cost + write_cost, 1e-12)
        yield (
            0.25 + 0.25 * max(0.0, write_cost - read_cost) / total,
            0.25 + 0.25 * max(0.0, read_cost - write_cost) / total,
            0.0,
            base.strength,
        )
        if len(history) >= 12 and len(history) % 4 == 0:
            yield joint_draw(history, limit if constrained else None)
        read, write, balance = p.memory_read, p.memory_write, p.memory_balance
        # Seek full compliance even over budget, then reduce KL while retaining it.
        full = winner["compliance_rate"] == 1
        if len(history) >= 8 and len(history) % 4 == 3:
            from .raven_options import refinement_factors

            for factor in refinement_factors(winner["compliance_rate"], rows):
                adjusted = strength * factor
                if 0.0625 <= adjusted <= 8:
                    yield read, write, balance, adjusted
        if full and len(history) >= 12 and len(history) % 4 in (1, 2):
            # Interpolate toward measured lower-drift near misses. A midpoint
            # that preserves full hits becomes the next lower-KL anchor.
            for row, q in sorted(history, key=lambda item: rank(item[0])):
                if row["kl_divergence"] < winner["kl_divergence"]:
                    yield (
                        (read + q.memory_read) / 2,
                        (write + q.memory_write) / 2,
                        (balance + q.memory_balance) / 2,
                        (strength + q.strength) / 2,
                    )
        sign = -1 if full else 1
        yield read, write, 0.5 if not balance else 0.0, strength
        # Poll successively finer independent gains around the current leader.
        # A new leader automatically starts with coarse probes again.
        for level in range(20):
            step = max(read, write) * 2 ** (-level - 1)
            for dr, dw in (
                (sign, sign),
                (sign, 0),
                (0, sign),
                (-sign, 0),
                (0, -sign),
                (1, -1),
                (-1, 1),
            ):
                yield max(0.0, read + dr * step), max(0.0, write + dw * step), balance, strength
            for direction in (1, -1):
                yield (
                    read,
                    write,
                    min(1.0, max(0.0, balance + direction * 2 ** (-level - 1))),
                    strength,
                )

    for point in candidates():
        read, write, balance, residual = point
        if point in seen or not (read or write):
            continue
        seen.add(point)
        yield (
            "memory",
            parent["trial"],
            replace(base, strength=residual, memory_read=read, memory_write=write, memory_balance=balance),
        )
