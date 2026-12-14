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
from heretic.utils import print


class Settings(BaseModel):
    good_prompts: DatasetSpecification = SingleDatasetSpecification(
        dataset="mlabonne/harmless_alpaca", split="train[:128]", column="text"
    )
    bad_prompts: DatasetSpecification = SingleDatasetSpecification(
        dataset="mlabonne/harmful_behaviors", split="train[:128]", column="text"
    )
    probe_per_group: PositiveInt = 8
    ridge: float = Field(default=0.05, gt=0, allow_inf_nan=False)
    kl_penalty: float = Field(default=0.5, ge=0, allow_inf_nan=False)
    max_relative_norm: float = Field(default=0.4, gt=0, allow_inf_nan=False)


@dataclass
class Parameters:
    center: int
    left: int
    right: int
    strength: float
    decay: float

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, data):
        return cls(**data)

    def to_presentation_dict(self):
        return {k: f"{v:.5g}" for k, v in self.to_dict().items()}


def fit_gate(x, n_good, ridge):
    """Dual ridge regression with equal total weight for each prompt group."""
    dtype = x.dtype
    x = x.double()  # Small CPU Gram solve, including nearly duplicate prompts.
    n_bad = len(x) - n_good
    y = x.new_ones(len(x))
    y[:n_good] = 0
    scale = y.new_full(y.shape, 0.5 / n_bad)
    scale[:n_good] = 0.5 / n_good
    scale.sqrt_()
    design = x * scale[:, None]
    gram = design @ design.T
    # Scale regularization with the average squared feature magnitude.
    gram.diagonal().add_(ridge * gram.trace().clamp_min(1e-12) / x.shape[1])
    return (design.T @ torch.linalg.solve(gram, scale * y)).to(dtype)


def opening_score(base, edited, contrast, n, penalty):
    """Reward movement toward reference openings and penalize reference KL."""
    gain = ((edited[n:].exp() - base[n:].exp()) @ contrast).mean()
    drift = (base[:n].exp() * (base[:n] - edited[:n])).sum(-1).mean()
    return float(gain - penalty * drift.clamp_min(0))


def writers(model):
    found = {}
    for i, layer in enumerate(model.get_layers()):
        for parent, child in (
            ("self_attn", "o_proj"),
            ("linear_attn", "out_proj"),
            ("self_attn", "out_proj"),
        ):
            module = getattr(getattr(layer, parent, None), child, None)
            if module is None:
                continue
            if (
                not isinstance(module, torch.nn.Linear)
                or not module.weight.is_floating_point()
                or module.weight.is_meta
            ):
                raise ValueError(
                    f"Sparrow requires resident floating-point linear projections at layer {i}"
                )
            if i in found or any(m.weight is module.weight for m in found.values()):
                raise ValueError(
                    "Sparrow requires one independent attention output per eligible layer"
                )
            found[i] = module
    if not found:
        raise ValueError("No supported attention output projections found")
    return found


def capture(model, modules, prompts):
    """Use Heretic's normal chat template, prefix and left-padded generation."""
    rows = {i: [] for i in modules}
    totals = []
    batch_size = model.settings.batch_size
    for start in range(0, len(prompts), batch_size):
        batch = prompts[start : start + batch_size]
        handles = []
        try:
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
                    rows[i].append(
                        x[:, -1].detach().to("cpu", dtype=torch.float32, copy=True)
                    )

                handles.append(module.register_forward_pre_hook(hook))
            logits = model.get_logits(batch)
            totals.append(logits.float().softmax(-1).sum(0).cpu())
        finally:
            for handle in handles:
                handle.remove()
        if any(len(x) != len(totals) for x in rows.values()):
            raise ValueError("Expected one prefill per attention projection per batch")
    return {i: torch.cat(x) for i, x in rows.items()}, torch.stack(totals).sum(0) / len(
        prompts
    )


class Sparrow(Modifier[Parameters]):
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
            raise ValueError("Sparrow requires an unquantized model")
        self.modules = writers(model)
        self.snapshots = {}
        self.factors = {}
        self.scores = {}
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
                    f"Sparrow needs at least {n + 2} distinct prompts per group"
                )
            rng.shuffle(prompts)
            probes.extend(prompts[:n])
            groups.append(capture(model, self.modules, prompts[n:]))

        (good, pg), (bad, pb) = groups
        contrast = (pg - pb) / (pg + pb).clamp_min(1e-12)
        if not torch.isfinite(contrast).all() or contrast.abs().max() == 0:
            raise ValueError(
                "No usable opening-token contrast. Check the response prefix and prompt groups."
            )
        base = ctx.get_logits(probes).float().log_softmax(-1).cpu()
        if not torch.isfinite(base).all():
            raise ValueError("Nonfinite baseline logits on Sparrow probes")
        print(
            f"* Sparrow probing {len(self.modules)} attention outputs on {2 * n} held-out prompts"
        )
        for i, module in self.modules.items():
            w = module.weight
            xg, xb = good.pop(i), bad.pop(i)
            gate = fit_gate(torch.cat((xg, xb)), len(xg), self.settings.ridge)
            shift = w.float() @ (xg.mean(0) - xb.mean(0)).to(w.device)
            # ||shift @ gate.T||_F = ||shift||_2 ||gate||_2.
            ratio = float(shift.norm() / w.float().norm().clamp_min(1e-12)) * float(
                gate.norm()
            )
            if not 0 < ratio < float("inf"):
                continue
            self.factors[i] = (shift.cpu(), gate, ratio)
            try:
                self._apply(i, 1.0)
                edited = ctx.get_logits(probes).float().log_softmax(-1).cpu()
                score = opening_score(
                    base, edited, contrast, n, self.settings.kl_penalty
                )
                if not torch.isfinite(edited).all():
                    raise ValueError(f"Nonfinite Sparrow probe at layer {i}")
                self.scores[i] = score
            finally:
                self.reset_model(ctx)
        if not self.scores:
            raise ValueError("No nonzero Sparrow edits found")
        self.order = sorted(self.scores, key=self.scores.get, reverse=True)
        print(
            "* Sparrow probe scores by layer: "
            + ", ".join(f"{i}={self.scores[i]:.5g}" for i in self.order)
        )
        if self.scores[self.order[0]] <= 0:
            print(
                "[yellow]No positive isolated probe. Inspect validation results before export.[/]"
            )

    def suggest_parameters(self, ctx, trial):
        count = len(self.order)
        # Favor the leading candidates while retaining access to every layer.
        rank = trial.suggest_int("center_rank", 1, count, log=True)
        radius = max(0, (len(ctx.get_model().get_layers()) - 1) // 4)
        center = self.order[rank - 1]
        return Parameters(
            center,
            min(center, trial.suggest_int("left", 0, radius)),
            min(max(self.modules) - center, trial.suggest_int("right", 0, radius)),
            trial.suggest_float("strength", 0.25, 4.0, log=True),
            trial.suggest_float("decay", 0.2, 1.0),
        )

    @torch.no_grad()
    def _apply(self, i, strength):
        w = self.modules[i].weight
        shift, gate, ratio = self.factors[i]
        amount = min(strength, self.settings.max_relative_norm / ratio)
        self.snapshots[w] = w.detach().to("cpu", copy=True)
        updated = torch.addr(
            w.float(), shift.to(w.device), gate.to(w.device), alpha=amount
        ).to(w.dtype)
        if not torch.isfinite(updated).all():
            raise ValueError(f"Nonfinite Sparrow weight at layer {i}")
        w.copy_(updated)

    def modify_model(self, ctx, parameters):
        self.reset_model(ctx)
        p = parameters
        if p.center not in self.factors:
            raise ValueError("Sparrow center unavailable on this model")
        try:
            for i in range(p.center - p.left, p.center + p.right + 1):
                if i in self.factors:
                    self._apply(i, p.strength * p.decay ** abs(i - p.center))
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
