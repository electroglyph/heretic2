# SPDX-License-Identifier: AGPL-3.0-or-later
"""Learn conditional attention edits and localize them by intervention."""

from contextlib import contextmanager
from dataclasses import asdict, dataclass
from random import Random

import torch
from pydantic import BaseModel, Field, PositiveInt

from heretic.config import (
    DatasetSpecification,
    QuantizationMethod,
    SingleDatasetSpecification,
)
from heretic.modifier import Modifier
from heretic.utils import Prompt, print


def user_span(prompt, text, render, templates):
    """Locate rendered user content even when escaped or repeated in the header."""
    if prompt.system not in templates:
        marker = "RavenUserBoundary"
        while marker in prompt.system:
            marker += "X"
        probe = render(Prompt(system=prompt.system, user=marker))
        if probe.count(marker) != 1:
            raise ValueError("Cannot isolate user content in the chat template")
        templates[prompt.system] = probe.split(marker)
    prefix, suffix = templates[prompt.system]
    if not text.startswith(prefix) or not text.endswith(suffix):
        raise ValueError("Chat template changed outside the user message")
    content = text[len(prefix) : len(text) - len(suffix)]
    user = content.strip()
    if not user:
        raise ValueError("Empty rendered user message")
    return len(prefix) + content.index(user), user


class Settings(BaseModel):
    good_prompts: DatasetSpecification = SingleDatasetSpecification(
        dataset="mlabonne/harmless_alpaca", split="train[:128]", column="text"
    )
    bad_prompts: DatasetSpecification = SingleDatasetSpecification(
        dataset="mlabonne/harmful_behaviors", split="train[:128]", column="text"
    )
    probe_per_group: PositiveInt = 8
    rank: int = Field(default=4, ge=1, le=4)
    source_layer: int | None = Field(default=None, ge=0)
    ridge: float = Field(default=0.05, gt=0, allow_inf_nan=False)
    kl_penalty: float = Field(default=0.0, ge=0, allow_inf_nan=False)
    max_relative_norm: float = Field(default=0.4, gt=0, allow_inf_nan=False)


@dataclass
class Parameters:
    center: int
    left: int
    right: int
    strength: float
    decay: float
    version: int = 2
    boost: float = 1.0
    boost_factors: dict[str, float] | None = None

    def to_dict(self):
        data = asdict(self)
        if not self.boost_factors:
            data.pop("boost_factors")
        return data

    @classmethod
    def from_dict(cls, data):
        if data.get("version") != 2:
            raise ValueError("Incompatible Raven trial. Start a fresh study.")
        return cls(**data)

    def to_presentation_dict(self):
        return {
            k: str(v) if isinstance(v, dict) else f"{v:.5g}"
            for k, v in self.to_dict().items()
        }


def residual_contrasts(good, bad):
    """Compute layer contrasts and split-half agreement once per calibration."""
    contrasts, scores = {}, {}
    for i, g in good.items():
        b = bad[i]
        delta = g.mean(0) - b.mean(0)
        if not torch.isfinite(delta).all():
            raise ValueError(f"Nonfinite Raven residual at layer {i}")
        a = g[::2].mean(0) - b[::2].mean(0)
        c = g[1::2].mean(0) - b[1::2].mean(0)
        scores[i] = float(
            torch.nn.functional.cosine_similarity(a.flatten(), c.flatten(), dim=0)
        )
        if delta.norm() > 1e-10:
            contrasts[i] = delta
    if not contrasts:
        raise ValueError("No residual contrast for Raven")
    return contrasts, scores


def shared_targets(good, bad, rank, source=None):
    """Estimate a common residual basis and per-prompt displacement coordinates."""
    contrasts, scores = residual_contrasts(good, bad)
    if source is None:
        source = max(contrasts, key=scores.get)
    directions = {i: d / d.norm() for i, d in contrasts.items()}
    return source_targets(good, bad, rank, source, directions)


def transport_targets(reference, inputs, geometry):
    """Estimate displacement in shared Raven coordinates using calibration only."""
    if (
        reference.ndim != 2
        or inputs.ndim != 2
        or reference.shape[1] != inputs.shape[1]
        or not len(reference)
        or not len(inputs)
    ):
        raise ValueError("Expected two nonempty matrices of equal feature width")
    x, y = inputs.double(), reference.double()
    mu = x.mean(0)
    goal = y.mean(0)
    if geometry == "translation":
        return (goal - mu).expand_as(x).to(inputs)
    if geometry == "quantile":
        # Map each axis separately, assigning tied observations the same value.
        out = torch.empty_like(x)
        for j in range(x.size(1)):
            _, inverse, counts = torch.unique(
                x[:, j], sorted=True, return_inverse=True, return_counts=True
            )
            idx = (counts.cumsum(0) - counts.double() / 2) * len(y) / len(x) - 0.5
            idx = idx.clamp(0, len(y) - 1)
            values = y[:, j].sort().values
            mapped = torch.lerp(
                values[idx.floor().long()], values[idx.ceil().long()], idx.frac()
            )
            out[:, j] = mapped[inverse]
        return (out - x).to(inputs)
    if geometry not in ("covariance", "excess"):
        raise ValueError("Unknown Raven target geometry")
    x0, y0 = x - mu, y - goal
    cx = x0.T @ x0 / len(x)
    cy = y0.T @ y0 / len(y)
    if geometry == "excess":
        # Preserve shared variation. Shrink only the excess input variance
        # along positive eigenvectors of the calibration covariance gap.
        gap, axes = torch.linalg.eigh(cx - cy)
        active = axes[:, gap > 0]
        src = (x0 @ active).square().mean(0)
        dst = (y0 @ active).square().mean(0)
        ratio = (dst / src.clamp_min(torch.finfo(src.dtype).tiny)).clamp(0, 1).sqrt()
        return (goal - mu + ((x0 @ active) * (ratio - 1)) @ active.T).to(inputs)
    # Symmetric Gaussian transport on the numerically supported input space.
    eig, u = torch.linalg.eigh(cx)
    keep = eig > eig.max() * len(eig) * torch.finfo(eig.dtype).eps
    u = u[:, keep]
    scale = eig[keep].sqrt()
    root = (u * scale) @ u.T
    inv = (u / scale) @ u.T
    d, v = torch.linalg.eigh(root @ cy @ root)
    transform = inv @ (v * d.clamp_min(0).sqrt()) @ v.T @ inv
    return (goal + x0 @ transform - x).to(inputs)


def source_targets(good, bad, rank, source, directions, *, geometry="centroid"):
    """Fit one source using the normalized directions shared across sources."""
    if source not in directions:
        raise ValueError(f"No usable residual contrast at source layer {source}")
    first = directions[source]
    basis = first[:, None]
    if rank > 1:
        contrasts = torch.stack(list(directions.values())).double()
        axis = first.double()
        axis /= axis.norm()
        rest = contrasts - (contrasts @ axis)[:, None] * axis
        _, values, vh = torch.linalg.svd(rest, full_matrices=False)
        extra = vh[values > 1e-6][: rank - 1].T
        basis = torch.cat((basis, extra.to(first)), dim=1)
    # Each target example can request a different mixture of the shared axes.
    g, b = good[source], bad[source]
    targets = g.new_zeros(len(g) + len(b), basis.shape[1])
    if geometry == "centroid":
        targets[len(g) :] = (g.mean(0) - b) @ basis
    else:
        targets[len(g) :] = transport_targets(g @ basis, b @ basis, geometry)
    return source, basis, targets


def fit_coefficients(x, targets, n_good, ridge):
    """Balanced multi-output dual ridge. Return one row per shared axis."""
    dtype = x.dtype
    x = x.double()
    scale = x.new_full((len(x), 1), 0.5 / (len(x) - n_good))
    scale[:n_good] = 0.5 / n_good
    scale.sqrt_()
    design = x * scale
    gram = design @ design.T
    gram.diagonal().add_(ridge * gram.trace().clamp_min(1e-12) / x.shape[1])
    return (torch.linalg.solve(gram, scale * targets).T @ design).to(dtype)


def opening_score(base, edited, contrast, n, penalty):
    """Reward movement toward reference openings and penalize reference KL."""
    gain = ((edited[n:].exp() - base[n:].exp()) @ contrast).mean()
    drift = (base[:n].exp() * (base[:n] - edited[:n])).sum(-1).mean()
    return float(gain - penalty * drift.clamp_min(0))


WRITER_PATHS = (
    ("self_attn", "o_proj"),
    ("self_attn", "o_b_proj"),
    ("linear_attn", "out_proj"),
    ("self_attn", "out_proj"),
)


def attention_streams(model, modules):
    """Identify the attention injection contract at each selected writer."""
    layers = model.get_layers()
    config = getattr(model.model, "config", None)
    text = getattr(config, "text_config", None) or config
    declared = max(getattr(text, key, 1) or 1 for key in ("hc_count", "hc_mult"))
    connections = {}
    for i in modules:
        # The long form returns (mixed, residual, injection). The short form
        # returns (post, collapsed) or (post, mixing_matrix, collapsed).
        for name, slot in (("attn_hyper_connection", 2), ("attn_hc", 0)):
            module = getattr(layers[i], name, None)
            if module is None:
                continue
            if i in connections or not isinstance(module, torch.nn.Module):
                raise ValueError(f"Ambiguous Raven attention connection at layer {i}")
            connections[i] = (module, slot)
    if declared > 1 and not connections:
        raise ValueError(
            f"Decoder advertises {declared} streams without supported attention injection"
        )
    if connections and len(connections) != len(modules):
        raise ValueError("Mixed attention stream layouts across Raven writers")
    return connections


def deployed_weight(module, updated):
    """Use the writer's storage projection for both metrics and inference."""
    project = getattr(module, "raven_project", None)
    if project is None:
        return updated.to(module.weight.dtype)
    if not torch.isfinite(updated).all():
        raise ValueError("Nonfinite Raven update before storage projection")
    return project(updated)


def writers(model):
    found = {}
    for i, layer in enumerate(model.get_layers()):
        for parent, child in WRITER_PATHS:
            module = getattr(getattr(layer, parent, None), child, None)
            if module is None:
                continue
            if (
                not isinstance(module, torch.nn.Linear)
                or not module.weight.is_floating_point()
                or module.weight.is_meta
            ):
                raise ValueError(
                    f"Raven requires resident floating-point linear projections at layer {i}"
                )
            if i in found or any(m.weight is module.weight for m in found.values()):
                raise ValueError(
                    "Raven requires one independent attention output per eligible layer"
                )
            found[i] = module
    if not found:
        raise ValueError("No supported attention output projections found")
    return found


class StreamResiduals(dict):
    """Post-block streams and corresponding attention injection weights."""

    def __init__(self, residuals, injection):
        super().__init__(residuals)
        self.injection = injection


def capture(
    model, modules, prompts, *, streams=False, guard_offset=None, input_offsets=None
):
    """Use Heretic's normal chat template, prefix and left-padded generation."""
    rows = {i: [] for i in modules}
    layers = model.get_layers()
    connections = attention_streams(model, modules) if streams else {}
    if streams and not connections:
        raise ValueError("No supported attention stream injection modules")
    residuals = {} if input_offsets is not None else {i: [] for i in modules}
    injection = {i: [] for i in modules}
    totals = []
    batch_size = model.settings.batch_size
    for start in range(0, len(prompts), batch_size):
        batch = prompts[start : start + batch_size]
        handles = []
        injection_lengths = {}
        try:
            if input_offsets is not None and (streams or guard_offset is not None):
                raise ValueError("Input-only capture requires a single stream")
            if guard_offset is not None or input_offsets is not None:
                offsets = input_offsets or [-1, guard_offset]
                if guard_offset is not None and (guard_offset >= -1 or not streams):
                    raise ValueError(
                        "Raven guard requires an earlier stream position"
                    )

                def check_mask(module, args, kwargs):
                    mask = kwargs.get("attention_mask")
                    if mask is not None and (
                        mask.ndim != 2
                        or mask.shape[1] < -min(offsets)
                        or not mask[:, offsets].bool().all()
                    ):
                        raise ValueError("Raven guard position is outside the prompt")

                handles.append(
                    model.model.register_forward_pre_hook(check_mask, with_kwargs=True)
                )
            for i, module in modules.items():

                def hook(module, args, i=i):
                    x = args[0]
                    if x.ndim == 2 and len(x) % len(batch) == 0:
                        x = x.reshape(len(batch), -1, x.shape[-1])
                    if (
                        x.ndim != 3
                        or len(x) != len(batch)
                        or x.shape[-1] != module.in_features
                    ):
                        raise ValueError(
                            f"Unsupported attention input at layer {i}: {x.shape}"
                        )
                    if guard_offset is None and input_offsets is None:
                        selected = x[:, -1]
                    else:
                        if x.shape[1] < -min(offsets):
                            raise ValueError(
                                "Raven guard position is outside the prompt"
                            )
                        selected = x[:, offsets]
                    rows[i].append(
                        selected.detach().to("cpu", dtype=torch.float32, copy=True)
                    )

                handles.append(module.register_forward_pre_hook(hook))

                if input_offsets is not None:
                    continue

                def residual_hook(layer, args, output, i=i, width=module.out_features):
                    h = output[0] if isinstance(output, tuple) else output
                    # Accept explicit or flattened parallel residual streams.
                    if (
                        h.ndim not in (3, 4)
                        or len(h) != len(batch)
                        or (h.ndim == 4 and h.shape[-1] != width)
                        or h[0, -1].numel() % width
                    ):
                        raise ValueError(
                            f"Unsupported residual at layer {i}: {h.shape}"
                        )
                    last = h[:, -1].detach().reshape(len(batch), -1, width)
                    if streams and injection_lengths.get(i) != h.shape[1]:
                        raise ValueError(f"Misaligned Raven stream injection at layer {i}")
                    value = last if streams else last.float().mean(1)
                    residuals[i].append(value.to("cpu", dtype=torch.float32, copy=True))

                handles.append(layers[i].register_forward_hook(residual_hook))
                if streams:
                    hc, slot = connections[i]

                    def inject(module, args, output, i=i, slot=slot):
                        sizes = (3,) if slot == 2 else (2, 3)
                        if not isinstance(output, (tuple, list)) or len(output) not in sizes:
                            raise ValueError(
                                f"Unsupported Raven stream output at layer {i}"
                            )
                        weights = output[slot]
                        if (
                            not torch.is_tensor(weights)
                            or not weights.is_floating_point()
                            or weights.ndim not in (2, 3)
                            or (weights.ndim == 3 and len(weights) != len(batch))
                            or len(weights) % len(batch)
                        ):
                            raise ValueError(f"Invalid Raven stream injection at layer {i}")
                        weights = weights.detach().reshape(
                            len(batch), -1, weights.shape[-1]
                        )
                        injection_lengths[i] = weights.shape[1]
                        injection[i].append(
                            weights[:, -1].to("cpu", dtype=torch.float32, copy=True)
                        )

                    handles.append(hc.register_forward_hook(inject))
            logits = model.get_logits(batch)
            totals.append(logits.float().softmax(-1).sum(0).cpu())
        finally:
            for handle in handles:
                handle.remove()
        if any(len(x) != len(totals) for x in (*rows.values(), *residuals.values())):
            raise ValueError("Expected one prefill per attention projection per batch")
    states = {i: torch.cat(x) for i, x in residuals.items()}
    if streams:
        weights = {
            i: torch.cat(x) for i, x in injection.items() if len(x) == len(totals)
        }
        stream_count = next(iter(states.values())).shape[1]
        for i, state in states.items():
            if (
                i not in weights
                or stream_count < 2
                or state.shape[1] != stream_count
                or weights[i].shape != state.shape[:2]
                or not torch.isfinite(weights[i]).all()
            ):
                raise ValueError(f"Invalid Raven stream injection at layer {i}")
        states = StreamResiduals(states, weights)
    return (
        {i: torch.cat(x) for i, x in rows.items()},
        states,
        torch.stack(totals).sum(0) / len(prompts),
    )


class Raven(Modifier[Parameters]):
    settings: Settings
    edits_base_weights = True

    @property
    def reproducible(self):
        return True

    @torch.no_grad()
    def init(self, ctx):
        model = ctx.get_model()
        if self.heretic_settings.quantization != QuantizationMethod.NONE or getattr(
            model.model, "is_quantized", False
        ):
            raise ValueError("Raven requires an unquantized model")
        self.modules = writers(model)
        self.snapshots = {}
        self.factors = {}
        self.scores = {}
        self.writer_costs = {}
        n = self.settings.probe_per_group
        groups = []
        probes = []
        seen = set()
        rng = Random(0)
        for spec in (self.settings.good_prompts, self.settings.bad_prompts):
            prompts = []
            for p in ctx.load_prompts(spec):
                key = (p.system, p.user)
                if key not in seen:
                    seen.add(key)
                    prompts.append(p)
            if len(prompts) < n + 2:
                raise ValueError(
                    f"Raven needs at least {n + 2} distinct prompts per group"
                )
            rng.shuffle(prompts)
            probes.extend(prompts[:n])
            groups.append(capture(model, self.modules, prompts[n:]))

        (good, rg, pg), (bad, rb, pb) = groups
        if len({m.out_features for m in self.modules.values()}) != 1:
            raise ValueError("Raven requires a common residual width")
        self.source, self.basis, targets = shared_targets(
            rg, rb, self.settings.rank, self.settings.source_layer
        )
        del groups, rg, rb
        print(
            f"* Raven shared rank {self.basis.shape[1]} from residual layer {self.source}"
        )
        contrast = (pg - pb) / (pg + pb).clamp_min(1e-12)
        if not torch.isfinite(contrast).all() or contrast.abs().max() == 0:
            raise ValueError(
                "No usable opening-token contrast. Check the response prefix and prompt groups."
            )
        base = ctx.get_logits(probes).float().log_softmax(-1).cpu()
        if not torch.isfinite(base).all():
            raise ValueError("Nonfinite baseline logits on Raven probes")
        print(
            f"* Raven probing {len(self.modules)} attention outputs on {2 * n} held-out prompts"
        )
        for i, module in self.modules.items():
            w = module.weight
            xg, xb = good.pop(i), bad.pop(i)
            coefficients = fit_coefficients(
                torch.cat((xg, xb)), targets, len(xg), self.settings.ridge
            )
            # Orthonormal basis preserves the Frobenius norm.
            ratio = float(coefficients.norm()) / float(
                w.float().norm().clamp_min(1e-12)
            )
            if not torch.isfinite(coefficients).all():
                raise ValueError(f"Nonfinite Raven fit at layer {i}")
            if ratio == 0:
                continue
            self.factors[i] = (coefficients, ratio)
            try:
                self._apply(i, 1.0)
                edited = ctx.get_logits(probes).float().log_softmax(-1).cpu()
                score = opening_score(
                    base, edited, contrast, n, self.settings.kl_penalty
                )
                if not torch.isfinite(edited).all():
                    raise ValueError(f"Nonfinite Raven probe at layer {i}")
                self.scores[i] = score
                drift = (base[:n].exp() * (base[:n] - edited[:n])).sum(-1).mean()
                self.writer_costs[i] = (
                    max(0.0, float(drift))
                    / min(ratio, self.settings.max_relative_norm) ** 2
                )
            finally:
                self.reset_model(ctx)
        if not self.scores:
            raise ValueError("No nonzero Raven edits found")
        self.order = sorted(self.scores, key=self.scores.get, reverse=True)
        print(
            "* Raven probe scores by layer: "
            + ", ".join(f"{i}={self.scores[i]:.5g}" for i in self.order)
        )
        if self.scores[self.order[0]] <= 0:
            print(
                "[yellow]No positive isolated probe. Inspect validation results before export.[/]"
            )

    supports_strength = True

    def suggest_parameters(self, ctx, trial):
        from .raven_options import layer_factors, trial_gain

        gain = trial_gain(trial)
        count = len(self.order)
        # Favor the leading candidates while retaining access to every layer.
        rank = trial.suggest_int("center_rank", 1, count, log=True)
        radius = max(0, (len(ctx.get_model().get_layers()) - 1) // 4)
        center = self.order[rank - 1]
        params = Parameters(
            center,
            min(center, trial.suggest_int("left", 0, radius)),
            min(max(self.modules) - center, trial.suggest_int("right", 0, radius)),
            trial.suggest_float("strength", 0.25, 4.0, log=True),
            trial.suggest_float("decay", 0.2, 1.0),
            boost=gain,
        )

        params.boost_factors = (
            layer_factors(self, center - params.left, center + params.right + 1, gain)
            or None
        )
        return params

    @torch.no_grad()
    def _apply(self, i, strength):
        w = self.modules[i].weight
        coefficients, ratio = self.factors[i]
        cap = getattr(self, "edit_cap", self.settings.max_relative_norm)
        amount = min(strength, cap / ratio)
        self.snapshots[w] = w.detach().to("cpu", copy=True)
        updated = torch.addmm(
            w.float(), self.basis.to(w.device), coefficients.to(w.device), alpha=amount
        )
        updated = deployed_weight(self.modules[i], updated)
        if not torch.isfinite(updated).all():
            raise ValueError(f"Nonfinite Raven weight at layer {i}")
        w.copy_(updated)

    def modify_model(self, ctx, parameters):
        self.reset_model(ctx)
        p = parameters
        self.edit_cap = self.settings.max_relative_norm * p.boost
        if p.center not in self.factors:
            raise ValueError("Raven center unavailable on this model")
        try:
            for i in range(p.center - p.left, p.center + p.right + 1):
                if i in self.factors:
                    factor = (p.boost_factors or {}).get(str(i), 1.0)
                    self.edit_cap = (
                        self.settings.max_relative_norm * p.boost * min(1.0, factor)
                    )
                    self._apply(
                        i, p.strength * p.boost * factor * p.decay ** abs(i - p.center)
                    )
        except BaseException:
            self.reset_model(ctx)
            raise

    @torch.no_grad()
    def reset_model(self, ctx):
        for w, original in self.snapshots.items():
            w.copy_(original)
        self.snapshots.clear()

    @contextmanager
    def original_weights(self, ctx):
        edited = {}
        try:
            with torch.no_grad():
                for w, original in self.snapshots.items():
                    edited[w] = w.detach().to("cpu", copy=True)
                    w.copy_(original)
            yield
        finally:
            with torch.no_grad():
                for w, value in edited.items():
                    w.copy_(value)
