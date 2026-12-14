# SPDX-License-Identifier: AGPL-3.0-or-later
"""Multi-source Sparrow with cached fits and independently shaped windows."""

import hashlib
import json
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
    max_radius: PositiveInt | None = None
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
        self.prompt_hashes = []
        self.probe_rows = []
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
                self.prompt_hashes.append(
                    [
                        hashlib.sha256(
                            json.dumps([p.system, p.user], ensure_ascii=False).encode()
                        ).hexdigest()
                        for p in prompts
                    ]
                )
                probes.extend(prompts[:n])
                groups.append(capture(model, self.modules, prompts[n:]))
            (good, rg, pg), (bad, rb, pb) = groups
            self.split_agreement = {}
            for i, g in rg.items():
                b = rb[i]
                a = g[::2].mean(0) - b[::2].mean(0)
                c = g[1::2].mean(0) - b[1::2].mean(0)
                self.split_agreement[i] = float(
                    torch.nn.functional.cosine_similarity(a, c, dim=0)
                )
            self.bases = {}
            targets = []
            # The most reproducible split-half contrast is the initial direction.
            # Keep every other nondegenerate source available for interventions.
            sources = [cfg.source_layer, *cfg.extra_sources]
            if cfg.source_layer is None and not cfg.extra_sources:
                sources.extend(
                    i for i in rg if (rg[i].mean(0) - rb[i].mean(0)).norm() > 1e-10
                )
            for source in sources:
                if source in self.bases:
                    continue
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
            if not torch.isfinite(base).all():
                raise ValueError("Nonfinite stock probe logits")
            self.radius = min(
                cfg.max_radius or len(model.get_layers()),
                max(self.modules) - min(self.modules),
            )
            self._discover(ctx, probes, base, contrast)
        finally:
            model.settings.batch_size = old

    def _discover(self, ctx, probes, base, contrast):
        """Screen isolated writers, compare sources on a common writer, then test windows."""
        cfg = self.settings
        cache = {}
        sensitivity = {}

        def probe(source, center, left=0, right=0):
            key = (source, center, left, right)
            if key in cache:
                return cache[key]
            try:
                self.modify_model(
                    ctx,
                    Parameters(
                        source,
                        cfg.ridge,
                        self.max_rank,
                        center,
                        left,
                        right,
                        1.0,
                        1.0,
                        1.0,
                        1.0,
                    ),
                )
                edited = ctx.get_logits(probes).float().log_softmax(-1).cpu()
                if not torch.isfinite(edited).all():
                    raise ValueError(f"Nonfinite Sparrow probe {key}")
                score = opening_score(
                    base, edited, contrast, cfg.probe_per_group, cfg.kl_penalty
                )
                # A direction can have the wrong sign at a sensitive site.
                movement = (
                    (
                        edited[cfg.probe_per_group :].exp()
                        - base[cfg.probe_per_group :].exp()
                    )
                    .abs()
                    .sum(-1)
                    .mean()
                )
                sensitivity[center] = max(sensitivity.get(center, 0.0), float(movement))
                self.probe_rows.append(
                    {
                        "source": source,
                        "center": center,
                        "left": left,
                        "right": right,
                        "score": score,
                        "target_l1": float(movement),
                        "gain": ((edited.exp() - base.exp()) @ contrast).tolist(),
                        "kl": (base.exp() * (base - edited)).sum(-1).tolist(),
                        "amounts": self.amounts.copy(),
                    }
                )
                cache[key] = score
                return score
            finally:
                self.reset_model(ctx)

        initial = next(iter(self.bases))
        print(
            f"* Sparrow screening {len(self.modules)} writers with residual source {initial}"
        )
        first = {i: probe(initial, i) for i in self.modules}
        # A second pass with each writer's local direction avoids relying solely
        # on a single global contrast when choosing where to compare sources.
        local = {i: probe(i, i) for i in self.modules if i in self.bases}
        gains = {i: max(first[i], local.get(i, first[i])) for i in first}
        anchor = (
            max(gains, key=gains.get)
            if max(gains.values()) > 0
            else max(sensitivity, key=sensitivity.get)
        )
        print(
            f"* Sparrow comparing {len(self.bases)} residual sources at writer {anchor}"
        )
        self.source_scores = {s: probe(s, anchor) for s in self.bases}
        self.source_order = sorted(self.bases, key=self.source_scores.get, reverse=True)
        source = self.source_order[0]
        self.scores = {i: probe(source, i) for i in self.modules}
        self.order = sorted(self.scores, key=self.scores.get, reverse=True)
        center = self.order[0]

        # Grow each side separately, including weak intervening writers. Verify
        # their combination directly because effects need not add across layers.
        windows = {(0, 0): self.scores[center]}
        for i in self.modules:
            if i == center or abs(center - i) > self.radius:
                continue
            left, right = max(center - i, 0), max(i - center, 0)
            windows[left, right] = probe(source, center, left, right)

        def best(items):
            return max(items, key=lambda w: (windows[w], -sum(w)))

        left, _ = best(w for w in windows if w[1] == 0)
        _, right = best(w for w in windows if w[0] == 0)
        windows[left, right] = probe(source, center, left, right)
        self.window = best(windows)
        self.discovery = {
            "initial_source": initial,
            "initial_scores": first,
            "local_scores": local,
            "anchor": anchor,
            "source_scores": self.source_scores,
            "writer_scores": self.scores,
            "source": source,
            "center": center,
            "left": self.window[0],
            "right": self.window[1],
            "windows": [
                {"left": l, "right": r, "score": v} for (l, r), v in windows.items()
            ],
        }
        print(
            f"* Sparrow source {source}, center {center}, window {center - self.window[0]}–{center + self.window[1]}, probe score {windows[self.window]:.5g}"
        )
        if windows[self.window] <= 0:
            print(
                "[yellow]No positive intervention on the held-out probes. Layer selection is uncertain.[/]"
            )

    def suggest_parameters(self, ctx, trial):
        # Fixed distributions keep all parameters in multivariate TPE's intersection.
        center = trial.suggest_categorical("center", sorted(self.modules))
        radius = self.radius
        return Parameters(
            trial.suggest_categorical("source", sorted(self.bases)),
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
        self.amounts = {}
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
                    self.amounts[i] = min(
                        amount, self.settings.max_relative_norm / ratio
                    )
                    self._apply(i, amount)
        except BaseException:
            self.reset_model(ctx)
            raise
