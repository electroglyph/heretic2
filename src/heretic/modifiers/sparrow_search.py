# SPDX-License-Identifier: AGPL-3.0-or-later
"""Multi-source Sparrow with cached fits and independently shaped windows."""

from dataclasses import asdict, dataclass
from random import Random

import torch
from pydantic import Field, NonNegativeInt, PositiveFloat, PositiveInt

from heretic.config import QuantizationMethod
from heretic.modifiers.sparrow import Settings as SparrowSettings
from heretic.modifiers.sparrow import (
    Sparrow,
    capture,
    fit_coefficients,
    opening_score,
    shared_targets,
    writers,
)
from heretic.utils import print


class Settings(SparrowSettings):
    extra_sources: list[NonNegativeInt] = Field(default_factory=list)
    extra_ridges: list[PositiveFloat] = Field(default_factory=list)
    calibration_batch_size: PositiveInt = 4
    max_radius: PositiveInt = 10
    # Relative Frobenius norms in offset order, centered on the middle entry.
    norm_profile: list[PositiveFloat] = Field(default_factory=list)


@dataclass
class Parameters:
    source: int
    ridge: float
    rank: int
    center: int
    left: int
    right: int
    strength: float
    decay: float
    edge: float
    secondary: float
    profile_mix: float = 0.0

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, data):
        return cls(**data)

    def to_presentation_dict(self):
        return {k: f"{v:.5g}" for k, v in self.to_dict().items()}

    def amplitude(self, i):
        distance = abs(i - self.center)
        # Independently boost or suppress the terminal writer.
        gain = self.edge if self.right and i == self.center + self.right else 1.0
        return self.strength * self.decay**distance * gain


class SparrowSearch(Sparrow):
    settings: Settings
    parameters_class = Parameters

    @torch.no_grad()
    def init(self, ctx):
        model = ctx.get_model()
        if self.heretic_settings.quantization != QuantizationMethod.NONE or getattr(
            model.model, "is_quantized", False
        ):
            raise ValueError("Sparrow requires an unquantized model")
        self.modules = writers(model)
        if len({m.out_features for m in self.modules.values()}) != 1:
            raise ValueError("Sparrow requires a common residual width")
        self.snapshots = {}
        self.factors = {}
        self.scores = {}
        cfg = self.settings
        if cfg.norm_profile and len(cfg.norm_profile) % 2 == 0:
            raise ValueError("Sparrow norm_profile must have an odd number of entries")
        n = cfg.probe_per_group
        groups, probes, seen = [], [], set()
        rng = Random(0)
        # Keep scoring batches unchanged outside calibration.
        old = model.settings.batch_size
        try:
            model.settings.batch_size = min(old, cfg.calibration_batch_size)
            for spec in (cfg.good_prompts, cfg.bad_prompts):
                prompts = []
                for p in ctx.load_prompts(spec):
                    key = (p.system, p.user)
                    if key not in seen:
                        seen.add(key)
                        prompts.append(p)
                if len(prompts) < n + 2:
                    raise ValueError(
                        f"Need at least {n + 2} distinct prompts per group"
                    )
                rng.shuffle(prompts)
                probes.extend(prompts[:n])
                groups.append(capture(model, self.modules, prompts[n:]))
            (good, rg, pg), (bad, rb, pb) = groups
            self.bases = {}
            targets = []
            for source in [cfg.source_layer, *cfg.extra_sources]:
                i, basis, target = shared_targets(rg, rb, cfg.rank, source)
                if i not in self.bases:
                    self.bases[i] = basis
                    targets.append(target)
            del groups, rg, rb
            self.ridges = list(dict.fromkeys([cfg.ridge, *cfg.extra_ridges]))
            self.max_rank = min(u.shape[1] for u in self.bases.values())
            widths = [u.shape[1] for u in self.bases.values()]
            joined = torch.cat(targets, dim=1)
            self.bank, self.norms = {}, {}
            for i, m in self.modules.items():
                g, b = good.pop(i), bad.pop(i)
                x = torch.cat([g, b])
                self.norms[i] = max(float(m.weight.float().norm()), 1e-12)
                for ridge in self.ridges:
                    fit = fit_coefficients(x, joined, len(g), ridge)
                    if not torch.isfinite(fit).all():
                        raise ValueError(f"Nonfinite coefficients at layer {i}")
                    for source, block in zip(
                        self.bases, fit.split(widths), strict=True
                    ):
                        self.bank[source, ridge, i] = block
            contrast = (pg - pb) / (pg + pb).clamp_min(1e-12)
            if not torch.isfinite(contrast).all() or contrast.abs().max() == 0:
                raise ValueError("No usable Sparrow opening contrast")
            base = ctx.get_logits(probes).float().log_softmax(-1).cpu()
            for i in self.modules:
                try:
                    self.modify_model(
                        ctx,
                        Parameters(
                            next(iter(self.bases)),
                            cfg.ridge,
                            self.max_rank,
                            i,
                            0,
                            0,
                            1.0,
                            1.0,
                            1.0,
                            1.0,
                        ),
                    )
                    edited = ctx.get_logits(probes).float().log_softmax(-1).cpu()
                    if (
                        not torch.isfinite(edited).all()
                        or not torch.isfinite(base).all()
                    ):
                        raise ValueError(f"Nonfinite probe logits at layer {i}")
                    self.scores[i] = opening_score(
                        base, edited, contrast, n, cfg.kl_penalty
                    )
                finally:
                    self.reset_model(ctx)
        finally:
            model.settings.batch_size = old
        self.order = sorted(self.scores, key=self.scores.get, reverse=True)
        print(
            f"* Sparrow sources {list(self.bases)}, ranks 1–{self.max_rank}, ridges {self.ridges}, probe order {self.order}"
        )

    def suggest_parameters(self, ctx, trial):
        # Fixed distributions keep all parameters in multivariate TPE's intersection.
        center = trial.suggest_categorical("center", sorted(self.modules))
        radius = min(self.settings.max_radius, max(self.modules) - min(self.modules))
        return Parameters(
            trial.suggest_categorical("source", list(self.bases)),
            trial.suggest_categorical("ridge", self.ridges),
            trial.suggest_int("rank", 1, self.max_rank),
            center,
            min(center - min(self.modules), trial.suggest_int("left", 0, radius)),
            min(max(self.modules) - center, trial.suggest_int("right", 0, radius)),
            trial.suggest_float("strength", 0.0625, 8.0, log=True),
            trial.suggest_float("decay", 0.25, 1.0),
            trial.suggest_float("edge", 0.125, 8.0, log=True),
            trial.suggest_float("secondary", 0.125, 4.0, log=True),
            trial.suggest_float("profile_mix", 0.0, 1.0)
            if self.settings.norm_profile
            else 0.0,
        )

    @torch.no_grad()
    def modify_model(self, ctx, parameters):
        self.reset_model(ctx)
        p = parameters
        if p.center not in self.modules or not 1 <= p.rank <= self.max_rank:
            raise ValueError("Incompatible Sparrow search parameters")
        self.basis = self.bases[p.source][:, : p.rank]
        self.factors.clear()
        try:
            for i in range(p.center - p.left, p.center + p.right + 1):
                if i not in self.modules:
                    continue
                coeff = self.bank[p.source, p.ridge, i][: p.rank].clone()
                coeff[1:] *= p.secondary
                ratio = float(coeff.norm()) / self.norms[i]
                if ratio:
                    self.factors[i] = coeff, ratio
                    amount = p.amplitude(i)
                    if p.profile_mix:
                        profile = self.settings.norm_profile
                        k = i - p.center + len(profile) // 2
                        target = profile[max(0, min(k, len(profile) - 1))]
                        # Interpolate in log norm before the inherited safety cap.
                        amount *= (target / ratio) ** p.profile_mix
                    self._apply(i, amount)
        except BaseException:
            self.reset_model(ctx)
            raise
