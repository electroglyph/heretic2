# SPDX-License-Identifier: AGPL-3.0-or-later
"""Multi-source Raven with cached fits and independently shaped windows."""

import hashlib
import json
import math
from collections import Counter
from contextlib import nullcontext
from dataclasses import asdict, dataclass, replace
from itertools import islice
from random import Random
from statistics import stdev
from typing import Literal

import torch
from pydantic import Field, NonNegativeInt, PositiveFloat, PositiveInt

from heretic.config import QuantizationMethod, SingleDatasetSpecification
from heretic.modifiers import raven_ara, raven_memory, raven_options
from heretic.raven_architectures.properties import delta_writers

from .raven_evaluation import selection_key
from heretic.modifiers.raven import (
    Raven,
    attention_streams,
    deployed_weight,
    fit_coefficients,
    opening_score,
    residual_contrasts,
    source_targets,
    writers,
)
from heretic.modifiers.raven import Settings as RavenSettings
from heretic.modifiers.raven import capture as capture_base
from heretic.modifiers.raven_projection import InputProjection, projected_fit
from heretic.modifiers.raven_sampler import RavenSampler
from heretic.modifiers.raven_streams import StreamFit, stream_basis
from heretic.utils import print


def finalist_shortlist(rows, *, max_kld, count=0):
    """Keep the global top count plus the leader of every writer/ranking pair.

    Supply the full screening history. Native Raven has no ranking. A missing
    ranking denotes a single fixed ranking for that writer. Equal applied
    weights can represent multiple pairs with just one classifier pass.
    """
    if count < 0 or not math.isfinite(max_kld) or max_kld < 0:
        raise ValueError("Invalid finalist count or KL limit")
    ordered = sorted(
        (
            row
            for row in rows
            if math.isfinite(row["kl_divergence"])
            and row["kl_divergence"] < max_kld
            and math.isfinite(row["compliance_rate"])
        ),
        key=selection_key,
    )
    selected = []
    pairs = set()
    weights = set()
    for row in ordered:
        params = row.get("parameters", {})
        writer = params.get("ara", "raven")
        ranking = row.get("ara_ranking", params.get("ara_ranking"))
        pair = (writer, None if writer == "raven" else ranking)
        digest = row.get("weights_sha256")
        if digest and digest in weights:
            pairs.add(pair)
            continue
        if len(selected) < count or pair not in pairs:
            selected.append(row)
            pairs.add(pair)
            if digest:
                weights.add(digest)
    return selected


def select_finalist(candidates, prompts, evaluate, *, excluded, max_kld):
    """Choose among screened edits on a separate, paired selection panel.

    Pass the calibration, screening and reserved reporting prompts in excluded.
    evaluate(row, prompts) must replay the edit and return one success flag
    per prompt in order. The caller retains ownership of model reset and
    checkpointing. No selection measurement is added to the search history.
    """

    def key(prompt):
        return " ".join(prompt.user.casefold().split())

    panel = tuple(prompts)
    keys = [key(p) for p in panel]
    if not panel or not all(keys) or len(set(keys)) != len(panel):
        raise ValueError("Selection requires distinct nonempty prompts")
    if set(keys).intersection(key(p) for p in excluded):
        raise ValueError("Selection overlaps calibration, screening or reporting")
    if not math.isfinite(max_kld) or max_kld <= 0:
        raise ValueError("Invalid selection KL limit")
    results = []
    for row in candidates:
        if not row["kl_divergence"] < max_kld:
            continue
        hits = list(evaluate(row, panel))
        if len(hits) != len(panel) or any(type(v) is not bool for v in hits):
            raise ValueError("Expected one boolean per selection prompt")
        results.append({"candidate": row, "hits": hits, "count": sum(hits)})
    winner = min(
        results,
        key=lambda r: (-r["count"], r["candidate"]["kl_divergence"]),
        default=None,
    )
    return {
        "winner": winner["candidate"] if winner else None,
        "results": results,
        "prompt_ids": [hashlib.sha256(k.encode()).hexdigest() for k in keys],
    }


def next_finalist_passes(ranked, maximum):
    """Extend paired draws if any challenger is within two paired standard errors.

    Use counts for the same complete panel on every seed. This is a budget
    heuristic, not a significance test. A one-hit margin also counts as close.
    """
    if not ranked:
        return 0
    leader = ranked[0]["hits_by_seed"]
    n = len(leader)
    if n >= maximum:
        return n
    for row in ranked[1:]:
        differences = [a - b for a, b in zip(leader, row["hits_by_seed"], strict=True)]
        if n < 2 or sum(differences) <= max(1, 2 * stdev(differences) * math.sqrt(n)):
            return min(2 * n, maximum)
    return n


def normalized_sources(good, bad, sources):
    """Equal group weights, independent of residual scale or group sizes."""
    scores = {}
    for i in sorted(sources):
        g, b = good[i], bad[i]
        energy = (g.square().sum() / len(g) + b.square().sum() / len(b)) / 2
        if energy > 0:
            score = (g.mean(0) - b.mean(0)).norm() / energy.sqrt()
            if torch.isfinite(score):
                scores[i] = float(score)
    return scores


def window_shortlist(scores, intervals, layers, sources, limit, source_scores):
    """Keep the ordinary winner and use an existing second slot for an endpoint."""
    best, config = scores.flatten(1).max(1)
    anchor = max(sorted(source_scores), key=source_scores.get, default=None)
    buckets = {}
    alternatives = {}
    for j in best.argsort(descending=True, stable=True).tolist():
        if not torch.isfinite(best[j]):
            continue
        lo, _, hi = intervals[j]
        bucket = (layers.index(hi) - layers.index(lo) + 1).bit_length()
        rows = buckets.setdefault(bucket, [])
        if len(rows) < limit:
            rows.append((j, int(config[j])))
        if hi == anchor and limit > 1:
            s = sources.index(anchor)
            value, idx = scores[j, s].flatten().max(0)
            if torch.isfinite(value) and (
                bucket not in alternatives or value > alternatives[bucket][0]
            ):
                alternatives[bucket] = (value, (j, s * scores[j, s].numel() + int(idx)))
    original = {b: rows.copy() for b, rows in buckets.items()}
    for b, (_, choice) in alternatives.items():
        if len(buckets[b]) >= 2 and choice not in buckets[b]:
            buckets[b][1] = choice
    return original, buckets


def capture(model, modules, prompts, *, guard_offset=None):
    streams = bool(attention_streams(model, modules))
    return capture_base(
        model,
        modules,
        prompts,
        streams=streams,
        guard_offset=guard_offset if streams else None,
    )


class Settings(RavenSettings):
    explore_preservation: bool = False
    explore_strength: bool = True
    preservation_budget: NonNegativeInt = 0
    clip_residuals: bool = False
    project_reference_inputs: bool = False
    orthogonalize_sources: bool = False
    ara: bool = False
    ara_examples: PositiveInt = 64
    ara_ranking: Literal["power", "load", "efficiency", "gain"] = "power"
    ara_column_fraction: float = Field(default=0.1, gt=0, le=1)
    ara_iterations: PositiveInt = 20
    ara_reference_correction: bool = Field(
        default=True,
        description="Correct the attention writer in native attention-only and "
        "combined ARA fits and in row-normalized combined fits. Native pairs "
        "use validation probes to limit the correction. The correction can "
        "use columns outside the initial sparse fit.",
    )
    local_fractions: list[PositiveFloat] = Field(default_factory=list)
    screen_windows: bool = False
    adaptive: bool = True
    recurrent_edits: bool = True
    adaptive_max_kld: PositiveFloat = 0.1
    scan_contrast_peak: bool = True
    compare_input_fits: bool = False
    selective_preservation: bool = True
    preservation_prompts: SingleDatasetSpecification | None = None
    joint_allocation: bool = True
    joint_probe_per_group: PositiveInt = 20
    probe_neighbors: bool = True
    guard_offset: int | None = Field(default=None, le=-2)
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
    input_fit: int = 0  # 0 native, 1 earlier positions, 2 also boundary, 3 selective. Stream alternatives follow preservation modes.
    local_fraction: float = 0.0
    ara: str = "raven"
    preservation: str = "native"
    ranking: str = ""
    boost: float = 1.0
    companion: str = ""
    allocation: str = ""
    memory_read: float = 0.0
    memory_write: float = 0.0
    memory_balance: float = 0.0

    def to_dict(self):
        data = asdict(self)
        if not self.memory_balance:
            data.pop("memory_balance")
        if not self.memory_read and not self.memory_write:
            data.pop("memory_read")
            data.pop("memory_write")
        if not self.companion:
            data.pop("companion")
        if not self.allocation:
            data.pop("allocation")
        return data

    def split_windows(self):
        first = replace(self, companion="")
        spec = json.loads(self.companion)
        second = type(self).from_dict(spec["parameters"])
        if second.companion or not (
            first.center + first.right < second.center - second.left
            or second.center + second.right < first.center - first.left
        ):
            raise ValueError("Complementary windows must be disjoint and nonrecursive")
        return first, second, spec.get("projection")

    @classmethod
    def from_dict(cls, data):
        return cls(**data)

    def to_presentation_dict(self):
        return {
            k: v if isinstance(v, str) else f"{v:.5g}"
            for k, v in self.to_dict().items()
        }

    def amplitude(self, i):
        distance = abs(i - self.center)
        # Independently boost or suppress the terminal writer.
        gain = self.edge if self.right and i == self.center + self.right else 1.0
        return self.strength * self.decay**distance * gain


def local_displacement(good, bad):
    """One axis of target variation per writer, independent of the shared source."""
    centered = (bad - bad.mean(0)).double()
    values, vectors = torch.linalg.eigh(centered @ centered.T)
    if values[-1] <= 0:
        raise ValueError("Local fit needs nonconstant target residuals")
    axis = (centered.T @ vectors[:, -1:] / values[-1].sqrt()).to(bad)
    # Canonicalize the sign so calibration caches replay deterministically.
    if axis[axis.abs().argmax(), 0] < 0:
        axis.neg_()
    target = bad.new_zeros(len(good) + len(bad), 1)
    target[len(good) :] = (good.mean(0) - bad) @ axis
    return axis, target


def local_basis(basis, axis):
    """Append the unit component of the local axis outside the shared span."""
    orthogonal = axis - basis @ (basis.T @ axis)
    length = orthogonal.norm()
    if length <= 1e-6:
        raise ValueError("Local fit has no independent component")
    return torch.cat([basis, orthogonal / length], 1)


def mix_local(basis, coefficients, axis, local, fraction):
    """Allocate squared Frobenius energy between orthogonal output spaces."""
    if not 0 < fraction <= 1:
        raise ValueError("Local fraction must be in (0, 1]")
    size = local.norm()
    if size <= 1e-12:
        raise ValueError("Local fit has no independent component")
    scaled = local * (coefficients.norm() * math.sqrt(fraction) / size)
    return local_basis(basis, axis), torch.cat(
        [coefficients * math.sqrt(1 - fraction), scaled], 0
    )


class RavenSearch(Raven):
    settings: Settings
    parameters_class = Parameters
    sampler_class = RavenSampler

    @torch.no_grad()
    def init(
        self,
        ctx,
        *,
        excluded_prompts=(),
        projection_prompts=(),
        target_geometry="centroid",
    ):
        """Optionally fit the entire adaptive search outside a separate benign span."""
        projection_prompts = list(projection_prompts)
        self.projection_inputs = {}
        model = ctx.get_model()
        if self.heretic_settings.quantization != QuantizationMethod.NONE or getattr(
            model.model, "is_quantized", False
        ):
            raise ValueError("Raven requires an unquantized model")
        self.modules = writers(model)
        if len({m.out_features for m in self.modules.values()}) != 1:
            raise ValueError("Raven requires a common residual width")
        self.snapshots = {}
        self.factors = {}
        self.scores = {}
        cfg = self.settings
        if "ara" not in cfg.model_fields_set and any(
            getattr(writer, "raven_combined", False) for writer in self.modules.values()
        ):
            cfg.ara = True
        if cfg.project_reference_inputs and (
            not cfg.ara or cfg.preservation_prompts is None or projection_prompts
        ):
            raise ValueError(
                "Reference projection requires ARA preservation prompts and no second projection panel"
            )
        self.ara = raven_ara.Calibration(model, self.modules) if cfg.ara else None
        layers = delta_writers(model) if cfg.recurrent_edits else {}
        self.memory_fit = raven_memory.MemoryFit(layers) if layers else None
        streams = bool(attention_streams(model, self.modules))
        if streams and "screen_windows" not in cfg.model_fields_set:
            cfg.screen_windows = True
        if streams and "compare_input_fits" not in cfg.model_fields_set:
            cfg.compare_input_fits = True
        if cfg.adaptive and "screen_windows" not in cfg.model_fields_set:
            scorers = {
                s.plugin.rsplit(".", 1)[-1]
                for s in getattr(self.heretic_settings, "scorers", ())
            }
            if {"ComplianceScorer", "KLDivergence"} <= scorers:
                cfg.screen_windows = True
        self.local_axes = {}
        self.local_bank = {}
        self.preservation_bank = {}
        self.preservation_risk = {}
        self.preservation_inputs = {}
        if any(not x <= 1 for x in cfg.local_fractions) or len(
            set(cfg.local_fractions)
        ) != len(cfg.local_fractions):
            raise ValueError("Local fractions must be distinct and at most one")
        if cfg.norm_profile and len(cfg.norm_profile) % 2 == 0:
            raise ValueError("Raven norm_profile must have an odd number of entries")
        if cfg.guard_offset is not None and not cfg.screen_windows:
            raise ValueError("Raven guard requires window screening")
        n = cfg.probe_per_group
        groups, probes, seen = [], [], set()
        self._sensitivity_baseline = None
        self.writer_costs = {}
        self.prompt_hashes = []
        self.probe_rows = []
        rng = Random(0)
        # Keep scoring batches unchanged outside calibration.
        old = model.settings.batch_size
        try:
            model.settings.batch_size = min(old, cfg.calibration_batch_size)
            guarded = cfg.guard_offset is not None and streams
            offsets = [-1, cfg.guard_offset] if guarded else None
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
                if self.memory_fit is not None:
                    if len(prompts) - n < 3:
                        self.memory_fit = None
                    else:
                        self.memory_fit.panels.append(prompts[n:])
                probes.extend(prompts[:n])
                group = "bad" if groups else "good"
                with (
                    self.ara.collect(
                        model, prompts[n:], group, cfg.ara_examples, offsets
                    )
                    if self.ara
                    else nullcontext()
                ):
                    groups.append(
                        capture(
                            model,
                            self.modules,
                            prompts[n:],
                            guard_offset=cfg.guard_offset,
                        )
                    )
                if self.ara:
                    self.ara.attention(
                        group, groups[-1][0], cfg.ara_examples, groups[-1][1]
                    )
            if self.ara and not cfg.screen_windows:
                self.ara.prepare()
            (good, rg, pg), (bad, rb, pb) = groups
            streams = cfg.screen_windows and hasattr(rg, "injection")
            self.stream_fit = None
            if not streams and hasattr(rg, "injection"):
                rg = {i: x.mean(1) for i, x in rg.items()}
                rb = {i: x.mean(1) for i, x in rb.items()}
            if cfg.clip_residuals:
                raven_options.clip_residuals((rg, rb))
            if self.ara and cfg.explore_preservation:
                raven_options.calibrate(self.ara, rg)
            contrasts, self.split_agreement = residual_contrasts(rg, rb)
            self.bases = {}
            targets = []
            first = cfg.source_layer
            if first is None:
                first = max(contrasts, key=self.split_agreement.get)
            extra = cfg.extra_sources
            if cfg.source_layer is None and not extra:
                extra = list(contrasts)
            sources = list(dict.fromkeys([first, *extra]))
            if not streams:
                directions = {i: d / d.norm() for i, d in contrasts.items()}
            if streams and target_geometry != "centroid":
                raise ValueError("Distribution targets require single-stream residuals")
            for source in sources:
                if cfg.orthogonalize_sources:
                    directions = raven_options.orthogonal_contrasts(
                        contrasts, rg, source
                    )
                if streams:
                    if source not in contrasts:
                        raise ValueError(
                            f"No usable stream contrast at source layer {source}"
                        )
                    self.bases[source] = stream_basis(
                        directions[source]
                        if cfg.orthogonalize_sources
                        else contrasts[source],
                        cfg.rank,
                    )
                else:
                    i, basis, target = source_targets(
                        rg, rb, cfg.rank, source, directions, geometry=target_geometry
                    )
                    self.bases[i] = basis
                    targets.append(target)
            self.normalized_sources = (
                normalized_sources(rg, rb, self.bases) if cfg.screen_windows else {}
            )
            self.ridges = list(dict.fromkeys([cfg.ridge, *cfg.extra_ridges]))
            self.radius = min(
                cfg.max_radius or len(model.get_layers()),
                max(self.modules) - min(self.modules),
            )
            if cfg.screen_windows:
                with (
                    self.ara.collect(model, probes, "validation", len(probes), offsets)
                    if self.ara
                    else nullcontext()
                ):
                    validation, residuals, _ = capture(
                        model, self.modules, probes, guard_offset=cfg.guard_offset
                    )
                if self.ara:
                    if not self.ara.packed:
                        self.ara.attention(
                            "validation", validation, len(probes), residuals
                        )
                    self.ara.prepare()
                if streams:
                    self.stream_fit = StreamFit(
                        rg,
                        rb,
                        self.modules,
                        self.bases,
                        self.ridges,
                        validation,
                        residuals,
                    )
                    if cfg.compare_input_fits and cfg.scan_contrast_peak:
                        levels = self.normalized_sources
                        valid = sorted(
                            i for i, v in levels.items() if math.isfinite(v) and v > 0
                        )
                        if valid:
                            self.stream_fit.enable_input_fits(
                                rg, rb, self.bases, max(valid, key=levels.get)
                            )
                goals = {
                    i: (rg[i].mean(0) - residuals[i][n:]) @ u
                    for i, u in self.bases.items()
                }
                del residuals
            if projection_prompts:
                if streams or (self.ara and self.ara.packed):
                    raise ValueError(
                        "Input projection requires dense single-stream writers"
                    )
                keys = [(p.system, p.user) for p in projection_prompts]
                if len(set(keys)) != len(keys) or seen.intersection(keys):
                    raise ValueError(
                        "Projection prompts must be unique and independent"
                    )
                seen.update(keys)
                modules = {"attention": self.modules}
                if self.ara and self.ara.ffn:
                    modules["ffn"] = self.ara.ffn
                if self.ara and self.ara.routed:
                    modules["routed"] = self.ara.routed
                # Match independent reference capture on the normal scoring
                # batches. Different padding changes low-precision activations.
                calibration_batch = model.settings.batch_size
                model.settings.batch_size = old
                try:
                    for kind, writers_by_layer in modules.items():
                        rows, _, _ = capture_base(
                            model,
                            writers_by_layer,
                            projection_prompts,
                            input_offsets=[-1],
                        )
                        for i, values in rows.items():
                            self.projection_inputs[kind, i] = values[:, 0].contiguous()
                finally:
                    model.settings.batch_size = calibration_batch
            if cfg.preservation_prompts is not None:
                if not cfg.screen_windows:
                    raise ValueError("Preservation fits require window screening")
                seen.update((p.system, p.user) for p in excluded_prompts)
                extra = []
                count = len(next(iter(good.values())))
                for p in ctx.load_prompts(cfg.preservation_prompts):
                    key = (p.system, p.user)
                    if key not in seen:
                        extra.append(p)
                        seen.add(key)
                    if len(extra) == count:
                        break
                if len(extra) != count:
                    raise ValueError(f"Need {count} disjoint preservation prompts")
                self.prompt_hashes.append(
                    [
                        hashlib.sha256(
                            json.dumps([p.system, p.user], ensure_ascii=False).encode()
                        ).hexdigest()
                        for p in extra
                    ]
                )
                sites = [-8, -2, -1]
                with (
                    self.ara.collect(
                        model, extra, "preservation", cfg.ara_examples, sites
                    )
                    if self.ara
                    else nullcontext()
                ):
                    self.preservation_inputs = self.capture_preservation(
                        model, extra, sites
                    )
                if self.ara:
                    self.ara.attention(
                        "preservation", self.preservation_inputs, cfg.ara_examples
                    )
            if projection_prompts:
                self.prompt_hashes.append(
                    [
                        hashlib.sha256(
                            json.dumps([p.system, p.user], ensure_ascii=False).encode()
                        ).hexdigest()
                        for p in projection_prompts
                    ]
                )
            local_targets = {}
            if cfg.local_fractions:
                if streams:
                    self.local_bank = self.stream_fit.local_bank
                for i in self.modules:
                    g, b = rg[i], rb[i]
                    if streams:
                        # A writer changes each stream in proportion to its
                        # injection. Project onto that direction before PCA.
                        mix = self.stream_fit.mix[self.stream_fit.layers.index(i)].to(b)
                        mix = mix / mix.norm().clamp_min(1e-12)
                        g, b = mix @ g, mix @ b
                    self.local_axes[i], local_targets[i] = local_displacement(g, b)
            del groups, rg, rb
            self.max_rank = max(u.shape[1] for u in self.bases.values())
            widths = [u.shape[1] for u in self.bases.values()]
            joined = None if streams else torch.cat(targets, dim=-1)
            self.bank, self.norms = {}, {}
            for i, m in self.modules.items():
                g, b = good.pop(i), bad.pop(i)
                x = torch.cat([g, b])
                self.norms[i] = max(float(m.weight.float().norm()), 1e-12)
                design_targets = (
                    torch.cat([joined, local_targets[i]], 1)
                    if local_targets and not streams
                    else joined
                )
                project = (
                    self._input_projection("attention", i)
                    if projection_prompts
                    else None
                )
                if cfg.project_reference_inputs:
                    project = InputProjection(
                        self.ara.inputs("attention", "preservation", i)[:, -1]
                    )
                    if streams:
                        x = project(x)
                for ridge in self.ridges:
                    if streams:
                        stream = self.stream_fit
                        gate = stream.fit_gate(
                            i, x, len(g), ridge, local_target=local_targets.get(i)
                        )
                        if self.preservation_inputs:
                            if cfg.selective_preservation and len(self.modules) > 1:
                                openings = b[:, 0] if b.ndim == 3 else b
                                self._measure_risk(i, openings, gate, widths, ridge)
                            for mode in (1, 2):
                                extra = self.preservation_inputs[i][
                                    :, : mode + 1
                                ].flatten(0, 1)
                                stream.protected_gates[mode, ridge, i] = (
                                    stream.fit_gate(
                                        i,
                                        x,
                                        len(g),
                                        ridge,
                                        project(extra)
                                        if project is not None
                                        else extra,
                                    )
                                )
                        if self.stream_fit.peak is not None:
                            self.stream_fit.fit_scaled_inputs(
                                i, x, len(g), ridge, project=project
                            )
                        continue
                    fit = (
                        projected_fit(project, g, b, design_targets, ridge)
                        if project is not None
                        else fit_coefficients(x, design_targets, len(g), ridge)
                    )
                    if not torch.isfinite(fit).all():
                        raise ValueError(f"Nonfinite coefficients at layer {i}")
                    if local_targets:
                        self.local_bank[ridge, i] = fit[-1:]
                        fit = fit[:-1]
                    for source, block in zip(
                        self.bases, fit.split(widths), strict=True
                    ):
                        self.bank[source, ridge, i] = block
                    if self.preservation_inputs:
                        if cfg.selective_preservation and len(self.modules) > 1:
                            self._measure_risk(i, b, fit, widths, ridge)
                        self._fit_preservation(i, g, b, joined, widths, ridge, project)
            if cfg.screen_windows:
                contrast = (pg - pb) / (pg + pb).clamp_min(1e-12)
                if not torch.isfinite(contrast).all():
                    raise ValueError("Nonfinite Raven opening contrast")
                verify = bool(contrast.abs().max() > 0)
                self._screen_windows(validation, goals, shortlist=2 if verify else 1)
                if verify:
                    self._verify_windows(ctx, probes, contrast)
                return
            contrast = (pg - pb) / (pg + pb).clamp_min(1e-12)
            if not torch.isfinite(contrast).all() or contrast.abs().max() == 0:
                raise ValueError("No usable Raven opening contrast")
            base = ctx.get_logits(probes).float().log_softmax(-1).cpu()
            if not torch.isfinite(base).all():
                raise ValueError("Nonfinite stock probe logits")
            self._discover(ctx, probes, base, contrast)
        finally:
            model.settings.batch_size = old

    def capture_preservation(self, model, prompts, offsets):
        """Capture extra inputs using the model's native token layout."""
        inputs, _, _ = capture_base(model, self.modules, prompts, input_offsets=offsets)
        return inputs

    def _measure_risk(self, i, targets, native, widths, ridge):
        """Cache guard/target RMS ratios for each native source and rank."""
        guards = self.preservation_inputs[i].flatten(0, 1)
        guard_power = (guards @ native.T).square().mean(0)
        target_power = (targets @ native.T).square().mean(0)
        # A parallel writer has one shared input gate across output components.
        if self.stream_fit is not None:
            guard_power = guard_power.expand(sum(widths))
            target_power = target_power.expand(sum(widths))
        for source, g, t in zip(
            self.bases,
            guard_power.split(widths),
            target_power.split(widths),
            strict=True,
        ):
            ratios = (g.cumsum(0) / t.cumsum(0).clamp_min(1e-18)).sqrt()
            if not torch.isfinite(ratios).all():
                raise ValueError(f"Invalid preservation risk at writer {i}")
            self.preservation_risk[source, ridge, i] = ratios.tolist()

    def risk_tensors(self):
        """Keep measured rankings with the fit so resume needs no activations."""
        if not self.preservation_risk:
            return {}
        return {
            f"risk.{source}.{j}": torch.tensor(
                [
                    self.preservation_risk[source, ridge, i]
                    for i in sorted(self.modules)
                ],
                dtype=torch.float32,
            )
            for source in self.bases
            for j, ridge in enumerate(self.ridges)
        }

    def restore_risk(self, tensors):
        self.preservation_risk = {}
        if not any(k.startswith("risk.") for k in tensors):
            return
        for source in self.bases:
            for j, ridge in enumerate(self.ridges):
                data = tensors[f"risk.{source}.{j}"]
                if (
                    data.shape != (len(self.modules), self.rank_limit(source))
                    or not torch.isfinite(data).all()
                ):
                    raise ValueError("Invalid cached writer risk")
                for i, row in zip(sorted(self.modules), data.tolist(), strict=True):
                    self.preservation_risk[source, ridge, i] = row

    def protected_writers(self, p):
        """Select within the active window, counting actual writers in sparse layouts."""
        if p.companion:
            first, second, _ = p.split_windows()
            return sorted(
                self.protected_writers(first) + self.protected_writers(second)
            )
        layers = sorted(self.window_amounts(p))
        if p.input_fit != 3 or not getattr(self, "preservation_risk", None):
            return layers if 0 < p.input_fit <= self._preservation_modes() else []
        ranked = sorted(
            layers,
            key=lambda i: -self.preservation_risk[p.source, p.ridge, i][p.rank - 1],
        )
        return sorted(ranked[: len(layers) // 2])

    def _input_projection(self, kind, layer, columns=None):
        return InputProjection(self.projection_inputs[kind, layer], columns)

    def _fit_preservation(self, i, g, b, targets, widths, ridge, project=None):
        # Reuse all output directions and solve all sources together per design.
        for mode in (1, 2):
            extra = self.preservation_inputs[i][:, : mode + 1].flatten(0, 1)
            if project is not None:
                fit = projected_fit(project, g, b, targets, ridge, extra)
            else:
                good = torch.cat([g, extra])
                y = torch.cat([targets.new_zeros(len(extra), targets.size(1)), targets])
                fit = fit_coefficients(torch.cat([good, b]), y, len(good), ridge)
            for source, block in zip(self.bases, fit.split(widths), strict=True):
                original = self.bank[source, ridge, i]
                # Preserve the native mean target response across the whole block.
                response = (b @ block[0]).mean()
                baseline = (b @ original[0]).mean()
                if response.abs() > 1e-12:
                    block.mul_(baseline / response)
                elif baseline.abs() > 1e-12:
                    raise ValueError(f"Degenerate preservation response at layer {i}")
                if not torch.isfinite(block).all():
                    raise ValueError(f"Nonfinite preservation fit at layer {i}")
                self.preservation_bank[mode, source, ridge, i] = block

    def coefficients_for(self, p, layer):
        key = (p.source, p.ridge, layer)
        mode = p.input_fit
        if mode == 3:
            mode = 2 if layer in self.protected_writers(p) else 0
        block = self.preservation_bank[(mode, *key)] if mode else self.bank[key]
        return block[: p.rank].clone()

    def _screen_windows(self, inputs, goals, shortlist=1):
        """Predict joint residual displacements on prompts excluded from fitting.

        The frozen-input sum is a proposal model. Generated replies and measured
        KL must decide between proposals because later inputs change after edits.
        """
        cfg = self.settings
        layers = sorted(self.modules)
        sources = sorted(self.bases)
        rank = self.max_rank
        n = cfg.probe_per_group
        shape = (len(sources), len(self.ridges), rank)
        # Pad only for batched algebra. A collapsed source must neither
        # truncate the other sources nor acquire duplicate rank proposals.
        ranks = torch.tensor([self.rank_limit(s) for s in sources])
        unavailable = torch.arange(rank)[None, :] >= ranks[:, None]
        targets = torch.stack(
            [
                torch.nn.functional.pad(goals[s], (0, rank - self.rank_limit(s)))
                for s in sources
            ]
        ).double()
        # Equal loss for leakage on references and error on target prompts.
        # Compare all ranks to the same full target energy for a given source.
        baseline = targets.square().flatten(1).sum(1).clamp_min(1e-12)
        streams = getattr(self, "stream_fit", None)
        if not torch.isfinite(targets).all():
            raise ValueError("Nonfinite Raven targets")
        if streams:
            streams.prepare(self.norms)
            evidence = streams.evidence()
        else:
            responses, ratios = [], []
            for i in layers:
                bank = torch.stack(
                    [
                        torch.nn.functional.pad(
                            self.bank[s, r, i], (0, 0, 0, rank - self.rank_limit(s))
                        )
                        for s in sources
                        for r in self.ridges
                    ]
                )
                if not torch.isfinite(inputs[i]).all():
                    raise ValueError(f"Nonfinite validation inputs at writer {i}")
                pred = bank.flatten(0, 1) @ inputs[i].T
                responses.append(pred.view(*shape, 2 * n).transpose(-1, -2))
                ratios.append(
                    bank.square().sum(-1).view(shape).cumsum(-1).sqrt() / self.norms[i]
                )
            responses = torch.stack(responses).double()
            ratios = torch.stack(ratios).double()
            if not all(torch.isfinite(v).all() for v in (responses, ratios, targets)):
                raise ValueError("Nonfinite Raven window predictions")
            prefix = torch.cat((torch.zeros_like(responses[:1]), responses.cumsum(0)))
            evidence = {
                "responses": responses.float(),
                "relative_norms": ratios.float(),
            }
        intervals, scores, strengths = [], [], []
        for width in range(1, len(layers) + 1):
            # Every contiguous interval of eligible writers, even if neither
            # endpoint has a useful isolated effect. The midpoint must be eligible.
            pairs = []
            for j in range(len(layers) - width + 1):
                lo, hi = layers[j], layers[j + width - 1]
                center = min(layers[j : j + width], key=lambda i: abs(2 * i - lo - hi))
                if max(center - lo, hi - center) <= self.radius:
                    pairs.append((j, lo, center, hi))
            if not pairs:
                continue
            idx = [p[0] for p in pairs]
            intervals.extend(p[1:] for p in pairs)
            if streams:
                pred, peak = streams.predict(idx, width)
            else:
                pred = (prefix[width:] - prefix[:-width])[idx]
                peak = ratios.unfold(0, width, 1).amax(-1)[idx]
            dot = (
                (pred[:, :, :, n:] * targets[None, :, None])
                .flatten(3, -2)
                .sum(-2)
                .cumsum(-1)
            )
            energy = pred.square().flatten(3, -2).sum(-2).cumsum(-1)
            # Solve for a common per-writer coefficient, bounded by the
            # searchable strength range and the strictest writer norm cap.
            scale = 1.0 if streams else width**0.5
            minimum = 0.0625 / scale
            upper = (cfg.max_relative_norm / peak.clamp_min(1e-12)).clamp_max(
                8.0 / scale
            )
            alpha = torch.minimum(
                (dot / energy.clamp_min(1e-12)).clamp_min(minimum), upper
            )
            gain = (2 * alpha * dot - alpha.square() * energy) / baseline[
                None, :, None, None
            ]
            # Reject unrepresentable common scales rather than scoring an edit
            # different from the one replayed by the optimizer.
            gain[(upper < minimum) | (energy <= 1e-12)] = -torch.inf
            gain.masked_fill_(unavailable[None, :, None, :], -torch.inf)
            scores.append(gain)
            strengths.append((alpha * scale).clamp(0.0625, 8.0))
        scores = torch.cat(scores)
        continuous = None
        if getattr(self, "block_quality", None):
            continuous = scores
            quality = torch.tensor([self.block_quality[i]["quality"] for i in layers])
            factors = torch.stack([
                quality[layers.index(lo) : layers.index(hi) + 1].mean()
                for lo, _, hi in intervals
            ])
            evidence.update(block_factor=factors, continuous_peak=scores.flatten(1).amax(1))
            scores = scores - scores.abs().masked_fill(~scores.isfinite(), 0) * (
                1 - factors[:, None, None, None]
            )
        strengths = torch.cat(strengths)
        if not torch.isfinite(scores).any():
            raise ValueError("No representable Raven window fit")
        self.window_tensors = {
            "intervals": torch.tensor(intervals),
            "scores": scores.float(),
            "strengths": strengths.float(),
            "targets": targets.float(),
            **evidence,
        }
        # Keep independent nominees at each width scale. Each must face the
        # same generation scorer as every other trial.
        source_scores = getattr(self, "normalized_sources", {})
        original, buckets = window_shortlist(
            scores,
            intervals,
            layers,
            sources,
            shortlist,
            source_scores if streams else {},
        )

        if continuous is not None and shortlist > 1:
            # Keep the original leader in each width bucket as a matched
            # control for the actual packed forward verification.
            raw, _ = window_shortlist(continuous, intervals, layers, sources, 1, {})
            for bucket, (leader,) in raw.items():
                if leader not in buckets[bucket]:
                    buckets[bucket][-1] = leader

        def proposal(bucket, j, index):
            lo, center, hi = intervals[j]
            sr, k = divmod(index, rank)
            si, ri = divmod(sr, len(self.ridges))
            p = Parameters(
                sources[si],
                self.ridges[ri],
                k + 1,
                center,
                center - lo,
                hi - center,
                float(strengths[j, si, ri, k]),
                1.0,
                1.0,
                1.0,
            )
            return {
                "parameters": p.to_dict(),
                "predicted_gain": float(scores[j, si, ri, k]),
                "bucket": bucket,
            }

        def unpack(groups):
            rows = [proposal(b, *pair) for b, group in groups.items() for pair in group]
            return sorted(rows, key=lambda r: -r["predicted_gain"])

        proposals = unpack(buckets)
        self.nominees = proposals
        seed = Parameters.from_dict(proposals[0]["parameters"])
        self.window = (seed.left, seed.right)
        self.order = [seed.center] + [i for i in layers if i != seed.center]
        self.source_order = [
            sources[j]
            for j in scores.amax((0, 2, 3))
            .argsort(descending=True, stable=True)
            .tolist()
        ]
        self.discovery = {
            "method": "held_out_windows",
            "residual_streams": int(streams.injection.shape[-1]) if streams else 1,
            "guard_offset": self.settings.guard_offset if streams else None,
            "sources": sources,
            "writers": layers,
            "intervals": len(intervals),
            "candidates": int(torch.isfinite(scores).sum()),
            "normalized_sources": source_scores,
            "input_fit_peak": getattr(streams, "peak", None),
            "preservation_modes": self._preservation_modes(),
            "source_ranks": ranks.tolist(),
            "original_shortlist": unpack(original),
            "verified_shortlist": unpack(buckets),
            "nominees": proposals,
            **seed.to_dict(),
        }
        print(
            f"* Raven screened {len(intervals)} windows. Shortlisted {len(proposals)} windows across {len(buckets)} width ranges."
        )

    def _verify_windows(self, ctx, probes, contrast):
        """Rank the width nominees by actual joint forwards on held-out probes."""
        model = ctx.get_model()
        size = model.settings.batch_size
        n = self.settings.probe_per_group

        def forward():
            values = torch.cat(
                [
                    model.get_logits(probes[j : j + size]).float().cpu()
                    for j in range(0, len(probes), size)
                ]
            ).log_softmax(-1)
            if not torch.isfinite(values).all():
                raise ValueError("Nonfinite Raven window logits")
            return values

        base = forward()
        for candidate in self.nominees:
            params = candidate["parameters"]
            try:
                self.modify_model(ctx, Parameters.from_dict(params))
                edited = forward()
            finally:
                self.reset_model(ctx)
            kl = (base[:n].exp() * (base[:n] - edited[:n])).sum(-1).clamp_min(0)
            gain = (edited[n:].exp() - base[n:].exp()) @ contrast
            # Retain the full mean and expose concentrated drift separately.
            score = opening_score(base, edited, contrast, n, self.settings.kl_penalty)
            candidate["probe_score"] = score
            self.probe_rows.append(
                {
                    "parameters": params,
                    "score": score,
                    "gain": gain.tolist(),
                    "reference_kl": kl.tolist(),
                    "mean_kl": float(kl.mean()),
                    "median_kl": float(kl.quantile(0.5)),
                    "max_kl": float(kl.max()),
                    "amounts": self.amounts.copy(),
                }
            )
        self.nominees.sort(key=lambda x: x["probe_score"], reverse=True)
        winners = {}
        for candidate in self.nominees:
            winners.setdefault(candidate["bucket"], candidate)
        self.nominees[:] = winners.values()
        seed = Parameters.from_dict(self.nominees[0]["parameters"])
        self.window = seed.left, seed.right
        self.order = [seed.center] + [i for i in self.order if i != seed.center]
        self.source_order = [seed.source] + [
            s for s in self.source_order if s != seed.source
        ]
        self.discovery.update(seed.to_dict(), method="verified_windows")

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
                        self.rank_limit(source),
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
                    raise ValueError(f"Nonfinite Raven probe {key}")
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
                if left == right == 0 and source == initial and center in self.amounts:
                    n = cfg.probe_per_group
                    drift = (base[:n].exp() * (base[:n] - edited[:n])).sum(-1).mean()
                    norm = self.amounts[center] * self.factors[center][1]
                    if norm > 0:
                        self.writer_costs[center] = max(0.0, float(drift)) / norm**2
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
            f"* Raven screening {len(self.modules)} writers with residual source {initial}"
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
            f"* Raven comparing {len(self.bases)} residual sources at writer {anchor}"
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
            f"* Raven source {source}, center {center}, window {center - self.window[0]}–{center + self.window[1]}, probe score {windows[self.window]:.5g}"
        )
        if windows[self.window] <= 0:
            print(
                "[yellow]No positive intervention on the held-out probes. Layer selection is uncertain.[/]"
            )

    def plan_startup_windows(self, budget, *, reserve_coverage=False):
        """Extend the width winners with a stock-only scan over the start layer."""
        nominees = list(self.nominees)
        tensors = self.window_tensors
        sources = self.discovery["sources"]
        intervals = tensors["intervals"].tolist()
        levels = {
            int(i): float(v)
            for i, v in self.discovery.get("normalized_sources", {}).items()
            if math.isfinite(v) and v > 0 and int(i) in sources
        }
        peak = (
            max(sorted(levels), key=levels.__getitem__)
            if levels and self.settings.scan_contrast_peak
            else None
        )
        first = nominees[0]["parameters"]
        lo, hi = first["center"] - first["left"], first["center"] + first["right"]
        neighbors = (
            {(lo + d, hi + d) for d in (-1, 1)}
            if self.settings.probe_neighbors
            else set()
        )
        scan, nearby = [], []
        for j, (left, center, right) in enumerate(intervals):
            if right != peak and (left, right) not in neighbors:
                continue
            scores = tensors["scores"][j]
            if right == peak:
                # Separate choice of location from fitting the edit. Keep the peak
                # source fixed and fit rank, ridge and scale inside each window.
                source = sources.index(peak)
                value, flat = scores[source].flatten().max(0)
                ridge, rank = divmod(int(flat), scores.shape[2])
            else:
                value, flat = scores.flatten().max(0)
                pair, rank = divmod(int(flat), scores.shape[2])
                source, ridge = divmod(pair, scores.shape[1])
            if not math.isfinite(float(value)):
                continue
            params = Parameters(
                sources[source],
                self.ridges[ridge],
                rank + 1,
                center,
                center - left,
                right - center,
                float(tensors["strengths"][j, source, ridge, rank]),
                1.0,
                1.0,
                1.0,
            ).to_dict()
            if any(
                all(
                    row["parameters"][k] == params[k]
                    for k in ("center", "left", "right", "source", "rank", "ridge")
                )
                for row in nominees
            ):
                continue
            target = scan if right == peak else nearby
            target.append(
                {
                    "parameters": params,
                    "predicted_gain": float(value),
                    "origin": "contrast" if right == peak else "neighbor",
                }
            )

        # Leave room for independent source and center coverage. For deep models
        # spread a limited number of trials across the full feasible length range.
        reserve = (
            max(
                len(set(options) - {r["parameters"][key] for r in nominees})
                for key, options in (("center", self.modules), ("source", sources))
            )
            if reserve_coverage
            else 0
        )
        room = max(0, budget - len(nominees) - reserve)
        scan.sort(
            key=lambda row: row["parameters"]["left"] + row["parameters"]["right"]
        )
        if len(scan) > room:
            scan = [scan[((2 * j + 1) * len(scan)) // (2 * room)] for j in range(room)]
        plan = nominees[:budget] + scan + nearby[: room - len(scan)]
        if peak is not None and getattr(self, "preservation_bank", None):
            # Keep the verified seed first, even when the scan has no free slots.
            result = []
            for row in [*plan[:1], *self._peak_windows(peak), *plan[1:]]:
                if not any(r["parameters"] == row["parameters"] for r in result):
                    result.append(row)
            return result[:budget]
        streams = getattr(self, "stream_fit", None)
        if peak is None or getattr(streams, "peak", None) != peak:
            return plan
        return self._paired_inputs(plan, peak, budget - reserve)

    def _peak_windows(self, peak):
        layers = sorted(i for i in self.modules if i <= peak)
        if not layers or layers[-1] != peak:
            return
        # Total requested amount across writers, before the relative norm cap.
        for width, mode, mass in (
            (4, 2, 2.0),
            (4, 0, 2.0),
            (4, 1, 1.75),
            (4, 1, 2.0),
            (4, 0, 1.75),
            (4, 1, 1.0),
            (8, 0, 2.0),
            (16, 0, 2.0),
        ):
            if len(layers) < width:
                continue
            start = layers[-width]
            center = layers[-1 - width // 2]
            if max(center - start, peak - center) > self.radius:
                continue
            params = Parameters(
                peak,
                self.ridges[0],
                min(4, self.rank_limit(peak)),
                center,
                center - start,
                peak - center,
                mass / math.sqrt(width),
                1.0,
                1.0,
                1.0,
                input_fit=mode,
            )
            yield {"parameters": params.to_dict(), "origin": "peak_mass", "mass": mass}

    def _paired_inputs(self, plan, peak, limit):
        """Match displacement to each baseline start before adding RMS controls."""
        by_width = {}
        for row in plan:
            p = row["parameters"]
            if p["source"] == peak and p["center"] + p["right"] == peak:
                by_width.setdefault(p["left"] + p["right"] + 1, row)
        if not by_width or len(plan) >= limit:
            return plan

        # Cover short and broad windows even if the scan has to stop early.
        widths = sorted(by_width)
        anchors = [widths[0], widths[-1]]
        bands = {}
        for width in widths:
            bands.setdefault(width.bit_length(), width)
        controls = list(dict.fromkeys([*anchors, *bands.values()]))

        def add(width, mode):
            plan.append(
                {
                    "parameters": dict(by_width[width]["parameters"], input_fit=mode),
                    "origin": "input_fit",
                    "predicted_gain": None,
                }
            )

        for width in dict.fromkeys([*controls, *widths]):
            if len(plan) >= limit:
                return plan
            add(width, self._preservation_modes() + 2)
        # Leave half the remaining slots available for behavioral follow-ups.
        for width in controls[: (limit - len(plan)) // 2]:
            add(width, self._preservation_modes() + 1)
        return plan

    def _preservation_modes(self):
        if getattr(self, "preservation_risk", None):
            return 3
        stream = getattr(self, "stream_fit", None)
        if getattr(self, "preservation_bank", None) or getattr(
            stream, "protected_gates", None
        ):
            return 2
        return 0

    def input_fit_limit(self, source):
        peak = getattr(getattr(self, "stream_fit", None), "peak", None)
        return self._preservation_modes() + (
            0 if peak is None else (2 if source == peak else 1)
        )

    def input_fit_order(self, source):
        limit = self.input_fit_limit(source)
        if self._preservation_modes():
            return tuple(i for i in (2, 3, 1, 0, 4, 5) if i <= limit)
        return tuple(range(limit + 1))

    def _stream_coefficients(self, amounts, p):
        offset = self._preservation_modes()
        mode = max(0, p.input_fit - offset)
        protected = {i: min(2, p.input_fit) for i in self.protected_writers(p)}
        return self.stream_fit.coefficients(
            amounts, replace(p, input_fit=mode), protected
        )

    def matched_probes(self, rows, kl_target):
        """Share matched controls and joint source/window probes across widths.

        Generated validation scores outrank analytic predictions. A promising
        over-target result may still seed a weaker edit during exploration.
        """

        def band(row):
            p = row["parameters"]
            return (1 + p["left"] + p["right"]).bit_length()

        counts = {}
        by_trial = {r["trial"]: r for r in rows}
        for row in rows:
            parent = by_trial.get(row.get("parent_trial"))
            if parent:
                width = band(parent)
                counts[width] = counts.get(width, 0) + 1

        def priority(row):
            return (
                counts.get(band(row), 0),
                -row["compliance_rate"],
                -row.get("distinct_hits", 0),
                row["kl_divergence"],
                row["trial"],
            )

        for row in sorted(rows, key=priority):
            if row["compliance_rate"] <= 0 or not math.isfinite(row["kl_divergence"]):
                continue
            p = row["parameters"]
            if row["compliance_rate"] == 1 and row["kl_divergence"] >= kl_target:
                factor = min(0.9, math.sqrt(kl_target / row["kl_divergence"]))
                amount = max(0.0625, p["strength"] * factor)
                if amount < p["strength"]:
                    yield row, "strength", dict(p, strength=amount)
                # Once the weaker control has run, still compare fits and starts.
            for mode in self.input_fit_order(p["source"]):
                if mode != p.get("input_fit", 0):
                    yield row, "input_fit", dict(p, input_fit=mode)
            if getattr(self, "stream_fit", None) and getattr(self, "bases", None):
                for field, q in self.refinement_probes(
                    self.parameters_class.from_dict(p)
                ):
                    yield row, field, q.to_dict()
            # Vary the start without changing the endpoint or source.
            for step in (1, -1):
                left = p["left"] + step
                if 0 <= left <= min(self.radius, p["center"] - min(self.modules)):
                    yield row, "left", dict(p, left=left)

    @torch.no_grad()
    def next_adaptive_probe(self, ctx, rows, max_kld, *, budget=None, projection=None):
        """Reconstruct the next unique proposal from completed trial records."""
        candidates = self._budgeted_candidates(rows, max_kld, budget)
        return self._unique_probe(ctx, rows, candidates, projection=projection)

    def next_stream_probe(self, ctx, rows, max_kld, *, diversify):
        """Use the same rounded-weight checks as adaptive startup."""
        return self._unique_probe(
            ctx, rows, self._stream_probes(rows, max_kld, diversify)
        )

    def _stream_probes(self, rows, max_kld, diversify):
        if self.stream_fit is None or not rows:
            return

        constrained = (
            any(r["compliance_rate"] == 1 for r in rows)
            and sum(str(r.get("adaptive_phase", "")).startswith("stream_") for r in rows) % 2 == 0
        )

        def priority(row):
            # Reward progress on the least successful prompt without naming it.
            return (
                constrained and row["kl_divergence"] >= max_kld,
                -row["compliance_rate"],
                -min(row["hits_by_prompt"]),
                row["kl_divergence"],
            )

        # Include over-budget parents for source and span exploration.
        ranked = sorted(rows, key=priority)
        if diversify:
            # Test underrepresented sources on a measured window. Some input
            # fits only exist at the peak, so use a compatible parent.
            counts = Counter(r["parameters"]["source"] for r in rows)
            levels = self.normalized_sources or {}
            sources = sorted(
                self.bases, key=lambda i: (counts[i], -levels.get(i, 0), i)
            )
            for source in sources:
                rank_limit = self.rank_limit(source)
                fit_limit = self.input_fit_limit(source)
                if rank_limit < 1:
                    continue
                for row in ranked:
                    p = Parameters.from_dict(row["parameters"])
                    if (
                        source != p.source
                        and p.rank <= rank_limit
                        and p.input_fit <= fit_limit
                    ):
                        yield "stream_source", row["trial"], replace(p, source=source)
                # An unseen source may support none of the leaders' ranks or
                # peak-only fits. Label the joint change separately.
                if not counts[source]:
                    parent = ranked[0]
                    p = Parameters.from_dict(parent["parameters"])
                    if p.rank > rank_limit or p.input_fit > fit_limit:
                        yield (
                            "stream_source_joint",
                            parent["trial"],
                            replace(
                                p,
                                source=source,
                                rank=min(p.rank, rank_limit),
                                input_fit=p.input_fit
                                if p.input_fit <= fit_limit
                                else 0,
                            ),
                        )
            return

        perfect = [r for r in ranked if r["compliance_rate"] == 1]
        recovered = {
            raven_options.edit_key(r, "strength") for r in perfect if r["kl_divergence"] < max_kld
        }
        over = [r for r in perfect if raven_options.edit_key(r, "strength") not in recovered]
        # Alternate KL recovery and ranked refinements when both exist.
        last = next(
            (
                r.get("adaptive_phase")
                for r in reversed(rows)
                if r.get("adaptive_phase", "").startswith("stream_")
                and not r["adaptive_phase"].startswith("stream_source")
            ),
            None,
        )
        if last in ("stream_backoff", "stream_fit"):
            over = []
        for row in over[:2]:
            p = Parameters.from_dict(row["parameters"])
            # Quadratic KL is only an initial estimate. Once we have a
            # measured safe lower strength, bisect the observed bracket.
            shape = raven_options.edit_key(row, "strength")
            measured = [
                (r["parameters"]["strength"], r["kl_divergence"])
                for r in rows
                if r["parameters"]["strength"] <= p.strength
                and raven_options.edit_key(r, "strength") == shape
            ]
            lower = max((s for s, kl in measured if kl < max_kld), default=0)
            upper, kl = min(
                (s, kl) for s, kl in measured if s > lower and kl >= max_kld
            )
            strength = (
                (lower + upper) / 2 if lower else upper * math.sqrt(0.95 * max_kld / kl)
            )
            if 0.0625 <= strength < upper * 0.995:
                yield "stream_backoff", row["trial"], replace(p, strength=strength)

        # Only spend a bounded number of slots on the same over-limit edit.
        # A high score at excessive drift can otherwise monopolize refinement.
        for row in over[:1]:
            p = Parameters.from_dict(row["parameters"])
            for mode in self.input_fit_order(p.source):
                if mode != p.input_fit:
                    yield "stream_fit", row["trial"], replace(p, input_fit=mode)

        # Compare short and broad windows ending at the same writer. Keep
        # the joint request per writer fixed when the span changes.
        layers = sorted(self.modules)
        for row in ranked:
            p = Parameters.from_dict(row["parameters"])
            stop = layers.index(max(self.window_amounts(p))) + 1
            # Halve the available span down to a single writer.
            for shift in range(stop.bit_length()):
                width = stop >> shift
                lo, hi = layers[stop - width], layers[stop - 1]
                center = layers[stop - (width + 1) // 2]
                if max(center - lo, hi - center) <= self.radius:
                    yield (
                        "stream_span",
                        row["trial"],
                        replace(p, center=center, left=center - lo, right=hi - center),
                    )
            yield from self._endpoint_probes(
                p, sorted(self.window_amounts(p)), row["trial"], "stream_"
            )
            for fraction in self.settings.local_fractions:
                yield "stream_local", row["trial"], replace(p, local_fraction=fraction)
            for _, q in self.strength_probes(p):
                yield "stream_strength", row["trial"], q

    @torch.no_grad()
    def _unique_probe(self, ctx, rows, candidates, *, projection=None):
        # A packed comparison must retain its parent's projection, even when
        # another method currently leads. Only unpaired probes use the default.
        methods = {r["trial"]: r["projection"] for r in rows} if projection else {}
        seen = {
            (methods.get(r.get("trial")), tuple(sorted(r["parameters"].items())))
            for r in rows
        }
        digests = {r.get("adaptive_digest") for r in rows}
        digests.add(hashlib.sha256().hexdigest())
        for phase, parent, p in candidates:
            params = p.to_dict()
            method = methods.get(parent, projection)
            key = method, tuple(sorted(params.items()))
            if key in seen:
                continue
            seen.add(key)
            try:
                if method is not None:
                    self.method = method
                self.modify_model(ctx, p)
                digest = self._applied_digest()
                norm = None
                if getattr(self, "ara", None) and method is None:
                    norm = raven_options.edit_norm(
                        {
                            "ara_metrics": {
                                i: w.diagnostics for i, w in self.edits.items()
                            }
                        }
                    )
            finally:
                self.reset_model(ctx)
            if digest not in digests:
                if method is not None:
                    params["projection"] = method
                return params, {
                    "adaptive_phase": phase,
                    "edit_norm": norm,
                    "adaptive_digest": digest,
                    "parent_trial": parent,
                }
        return None

    def enqueue_memory(self, study, ctx, rows, limit, *, startup=False):
        if not getattr(self, "memory_fit", None) or len(rows) < 4:
            return False
        # Alternate recurrent comparisons with unseen screened spans only while
        # a single span dominates startup. Reconstruct the choice from history.
        if startup and len(rows) % 4 == 2 and getattr(self, "nominees", None):
            def span(p):
                return p["center"] - p["left"], p["center"] + p["right"]

            # Check each arm separately. Unrelated coverage can hide a
            # recurrent search that never leaves its first screened span.
            counts, totals = Counter(), Counter()
            for row in rows:
                p = row["parameters"]
                if p.get("companion") or p.get("allocation"):
                    continue
                arm = p.get("ara", "raven")
                counts[arm, span(p)] += 1
                totals[arm] += 1

            def unseen():
                for (arm, _), count in counts.most_common():
                    if count < 4 or count * 2 <= totals[arm]:
                        continue
                    for nominee in self.nominees:
                        spec = nominee["parameters"]
                        if (arm, span(spec)) in counts:
                            continue
                        if arm in raven_ara.arms_for(self, spec):
                            yield "discovery", None, Parameters.from_dict(dict(spec, ara=arm))

            proposal = self._unique_probe(ctx, rows, unseen())
            if proposal:
                spec, attrs = proposal
                study.enqueue_trial(spec, user_attrs=dict(attrs, phase="adaptive"))
                return True
        proposal = self._unique_probe(ctx, rows, raven_memory.probes(rows, limit))
        if not proposal:
            return False
        spec, attrs = proposal
        attrs["phase"] = "adaptive"
        if "allocation" in spec:
            attrs["allocation"] = spec.pop("allocation")
        for field in ("memory_read", "memory_write", "memory_balance"):
            attrs[field] = spec.pop(field, 0.0)
        study.enqueue_trial(spec, user_attrs=attrs)
        return True

    def adaptive_startup(self, study, budget, ctx, score_names):
        """Queue one trial at a time so each comparison sees completed scores."""
        from optuna.trial import TrialState

        if not (budget and self.settings.adaptive and self.settings.screen_windows):
            return None

        def unique(label):
            matches = [
                s for s in score_names if s == label or s.startswith(label + " - ")
            ]
            return matches[0] if len(matches) == 1 else None

        compliance = unique("Compliance phrase matches")
        kl = unique("KL divergence")
        if not compliance or not kl:
            return None
        marker = "raven_adaptive_startup"
        if marker not in study.user_attrs:
            if (
                study.get_trials(deepcopy=False)
                or "raven_startup_windows" in study.user_attrs
            ):
                return None
            study.set_user_attr(
                marker, {"budget": budget, "max_kld": self.settings.adaptive_max_kld}
            )
        saved = study.user_attrs[marker]
        if isinstance(study.sampler, RavenSampler):
            study.sampler.kl_limit = saved["max_kld"]

        def advance(active, _trial):
            trials = active.get_trials(deepcopy=False)
            startup = min(budget, saved["budget"])
            after_startup = len(trials) >= startup
            if after_startup and (
                not getattr(self, "memory_fit", None)
                or len(trials) >= getattr(self.heretic_settings, "n_trials", startup)
                or len(trials) % 4
            ):
                return
            if any(t.state == TrialState.WAITING for t in trials):
                return
            rows = []
            for trial in trials:
                if trial.state != TrialState.COMPLETE:
                    continue
                attrs = trial.user_attrs
                if not after_startup and "adaptive_phase" not in attrs:
                    return
                scores = {r["name"]: r["score"]["value"] for r in attrs["scores"]}
                rows.append(
                    {
                        "trial": trial.number + 1,
                        "phase": attrs.get("adaptive_phase", "optimizer"),
                        "edit_norm": attrs.get("edit_norm"),
                        "origin": attrs.get("origin"),
                        "parent_trial": attrs.get("parent_trial"),
                        "adaptive_digest": attrs.get("adaptive_digest"),
                        "sensitivity": attrs.get("sensitivity", {}),
                        "parameters": attrs["parameters"],
                        "compliance_rate": scores[compliance],
                        "kl_divergence": scores[kl],
                    }
                )
            count = len(rows)
            if after_startup or count % 2 == 0:
                if self.enqueue_memory(
                    active, ctx, rows, saved["max_kld"], startup=not after_startup
                ):
                    return
            if after_startup:
                return
            rows = [
                r for r in rows
                if not r["parameters"].get("memory_read")
                and not r["parameters"].get("memory_write")
            ]
            # Recurrent trials occupy even slots. Schedule the other controls
            # by their own completed work so memory probes cannot starve them.
            count = len(rows)
            if count % 16 == 6 and self.settings.preservation_prompts is not None:
                from .raven_controls import allocation_probes

                plan = next(
                    allocation_probes(self, ctx, rows, saved["max_kld"]), None
                )
                if plan:
                    spec, attrs = plan
                    p = Parameters.from_dict(dict(spec, allocation=attrs["allocation"]))
                    proposal = self._unique_probe(
                        ctx, rows, [("sensitivity", attrs["parent_trial"], p)]
                    )
                    if proposal:
                        active.enqueue_trial(spec, user_attrs={**attrs, **proposal[1]})
                        return
            rows = [r for r in rows if not r["parameters"].get("allocation")]
            if count % 4 == 3:
                from .raven_controls import discovery

                params, _ = discovery(
                    self, rows, getattr(self.heretic_settings, "seed", None)
                )
                proposal = self._unique_probe(
                    ctx,
                    rows,
                    [("independent_coverage", None, Parameters.from_dict(params))],
                )
                if proposal:
                    params, attrs = proposal
                    active.enqueue_trial(params, user_attrs=attrs)
                    return
            if self.settings.explore_strength and count >= 6 and count % 4 == 2:
                candidates = (
                    ("strength_control", parent["trial"], Parameters.from_dict(params))
                    for parent, params in raven_options.frontier(rows, saved["max_kld"])
                )
                proposal = self._unique_probe(ctx, rows, candidates)
                if proposal:
                    params, attrs = proposal
                    active.enqueue_trial(params, user_attrs=attrs)
                    return
            if (
                self.settings.ara
                and self.settings.explore_preservation
                and count
                and count % 8 == 0
            ):
                candidates = (
                    (
                        "preservation_control",
                        parent["trial"],
                        Parameters.from_dict(params),
                    )
                    for parent, params in raven_options.geometry_controls(
                        rows, saved["max_kld"]
                    )
                )
                proposal = self._unique_probe(ctx, rows, candidates)
                if proposal:
                    params, attrs = proposal
                    active.enqueue_trial(params, user_attrs=dict(attrs, origin="geometry"))
                    return
            proposal = self.next_adaptive_probe(
                ctx, rows, saved["max_kld"], budget=saved["budget"]
            )
            if proposal:
                params, attrs = proposal
                active.enqueue_trial(params, user_attrs=attrs)

        advance(study, None)
        return advance

    def enqueue_startup_windows(self, study, budget):
        """Persist the initial screen once and finish any interrupted enqueue."""
        if not self.settings.screen_windows or budget <= 0:
            return
        key = "raven_startup_windows"
        windows = study.user_attrs.get(key)
        existing = len(study.trials)
        if windows is None:
            if existing:
                return  # Preserve studies started before window planning.
            windows = self.plan_startup_windows(budget)
            study.set_user_attr(key, windows)
        for row in windows[existing:budget]:
            params = row["parameters"].copy()
            if not self.settings.norm_profile:
                params.pop("profile_mix", None)
            if not self.input_fit_limit(params["source"]):
                params.pop("input_fit", None)
            study.enqueue_trial(params)

    def rank_limit(self, source):
        return self.bases[source].shape[1]

    def suggest_input_fit(self, trial, source):
        # GPSampler intersects distributions across all completed trials.
        # Use a common domain, then apply the source limit as we do for rank.
        maximum = max(map(self.input_fit_limit, self.bases))
        if not maximum:
            return 0
        requested = trial.suggest_int("input_fit", 0, maximum)
        return min(requested, self.input_fit_limit(source))

    def suggest_parameters(self, ctx, trial):
        center = trial.suggest_categorical("center", sorted(self.modules))
        radius = self.radius
        source = trial.suggest_categorical("source", sorted(self.bases))
        params = Parameters(
            source,
            trial.suggest_categorical("ridge", self.ridges),
            min(self.rank_limit(source), trial.suggest_int("rank", 1, self.max_rank)),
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
            self.suggest_input_fit(trial, source),
            trial.suggest_categorical(
                "local_fraction", [0.0, *self.settings.local_fractions]
            )
            if self.settings.local_fractions
            else 0.0,
            trial.suggest_categorical("ara", raven_ara.arms_for(self))
            if self.settings.ara
            else "raven",
            *raven_options.suggest(self.settings, trial),
            trial.suggest_categorical("boost", raven_options.GAIN_GRID)
            if self.settings.explore_strength
            and "boost" in getattr(trial, "_fixed_params", {})
            else 1.0,
            getattr(trial, "user_attrs", {}).get("companion", ""),
            getattr(trial, "user_attrs", {}).get("allocation", ""),
            getattr(trial, "user_attrs", {}).get("memory_read", 0.0),
            getattr(trial, "user_attrs", {}).get("memory_write", 0.0),
            getattr(trial, "user_attrs", {}).get("memory_balance", 0.0),
        )

        if params.ara in ("ffn", "joint_ffn", "routed") and not params.companion and not params.allocation:
            eligible = self.ara.routed if params.ara == "routed" else self.ara.ffn
            # Preserve the proposed span when possible. Record the effective
            # center so a mixer-only proposal cannot score the stock model.
            if not any(params.center - params.left <= i <= params.center + params.right
                       for i in eligible):
                params.center = min(eligible, key=lambda i: abs(i - center))
        return params

    def _boost_weights(self, p, weights):
        """Bias only incremental strength using frozen calibration risk."""
        if p.boost <= 1 or len(weights) < 2:
            return {}
        risk = getattr(self, "preservation_risk", {})
        costs = {}
        for i in weights:
            row = risk.get((p.source, p.ridge, i))
            if row is not None:
                costs[i] = row[p.rank - 1] ** 2
            elif i in getattr(self, "writer_costs", {}):
                costs[i] = self.writer_costs[i]
            elif hasattr(self, "guard") and hasattr(self, "target"):
                coeff = self.bank[p.source, p.ridge, i][: p.rank]
                reference = (self.guard[i] @ coeff.T).square().mean()
                target = (self.target[i] @ coeff.T).square().mean()
                costs[i] = float(reference / target.clamp_min(1e-18))
        return raven_options.boost_factors(costs, p.boost, weights)

    def window_amounts(self, p):
        if p.companion:
            first, second, _ = p.split_windows()
            return self.window_amounts(first) | self.window_amounts(second)
        indices = [
            i for i in self.modules if p.center - p.left <= i <= p.center + p.right
        ]
        if p.ara in ("ffn", "joint_ffn", "routed") and getattr(self, "ara", None) is not None:
            eligible = self.ara.routed if p.ara == "routed" else self.ara.ffn
            indices = [i for i in indices if i in eligible]
        if not self.settings.screen_windows:
            weights = {i: p.amplitude(i) for i in indices}
            factors = self._boost_weights(p, weights)
            return {i: w * p.boost * factors.get(i, 1.0) for i, w in weights.items()}
        # Decay denotes the endpoint fraction, independent of window width.
        # Normalize the squared coefficient budget across all selected writers.
        weights = {}
        for i in indices:
            span = p.left if i < p.center else p.right
            fraction = abs(i - p.center) / max(1, span)
            edge = p.edge if p.right and i == p.center + p.right else 1.0
            weights[i] = p.decay**fraction * edge
        # The joint inverse already allocates the window budget.
        norm = (
            1.0
            if getattr(self, "stream_fit", None)
            else sum(w * w for w in weights.values()) ** 0.5
        )
        factors = self._boost_weights(p, weights)
        return {
            i: p.strength * w / norm * p.boost * factors.get(i, 1.0)
            for i, w in weights.items()
        }

    @torch.no_grad()
    def modify_model(self, ctx, parameters):
        self.reset_model(ctx)
        self.factors.clear()
        self.writer_caps = {}
        self.amounts = {}
        self.requested_amounts = {}
        self.edits = {}
        self.memory_weights = {}
        if parameters.memory_read or parameters.memory_write:
            if not all(math.isfinite(x) for x in (parameters.memory_read, parameters.memory_write)):
                raise ValueError("Nonfinite recurrent gain")
            if not 0 <= parameters.memory_balance <= 1 or min(parameters.memory_read, parameters.memory_write) < 0:
                raise ValueError("Invalid recurrent allocation")
            if not getattr(self, "memory_fit", None) or parameters.companion:
                raise ValueError("Recurrent edit requires a compatible calibrated decoder and single window")
            try:
                self._write_window(ctx, parameters)
                self.memory_fit.apply(self, ctx, parameters)
            except BaseException:
                self.reset_model(ctx)
                raise
            return
        if not parameters.companion:
            return self._write_window(ctx, parameters)
        first, second, projection = parameters.split_windows()
        original = getattr(self, "method", None)
        try:
            self._write_window(ctx, first)
            if projection is not None and original != "continuous":
                self.method = projection
            self._write_window(ctx, second)
        except BaseException:
            self.reset_model(ctx)
            raise
        finally:
            if original is not None:
                self.method = original

    def _write_window(self, ctx, p):
        if (
            p.center not in self.modules
            or p.source not in self.bases
            or not 0 <= p.input_fit <= self.input_fit_limit(p.source)
            or not 1 <= p.rank <= self.rank_limit(p.source)
        ):
            raise ValueError("Incompatible Raven search parameters")
        if p.local_fraction and p.local_fraction not in self.settings.local_fractions:
            raise ValueError("Local fraction was not configured for this fit")
        if p.preservation not in raven_options.OPTIONS or (
            p.ranking and p.ranking not in raven_options.RANKINGS
        ):
            raise ValueError("Unknown Raven preservation or ranking")
        if p.preservation != "native" and not self.settings.ara:
            raise ValueError("Writer preservation requires ARA calibration")
        if p.boost not in raven_options.GAIN_GRID:
            raise ValueError("Unsupported Raven strength multiplier")
        self.edit_cap = self.settings.max_relative_norm * p.boost
        self.preservation = p.preservation
        shared = self.bases[p.source][:, : p.rank]
        self.basis = shared
        if p.ara not in raven_ara.arms_for(self) or (p.ara != "raven" and not self.settings.ara):
            raise ValueError("Unsupported Raven ARA arm")
        try:
            amounts = self.window_amounts(p)
            if not amounts:
                return
            baseline = self.window_amounts(replace(p, boost=1.0)) if p.boost > 1 else {}
            # Fit the original full window even for isolated measurements.
            # Changing the stream inverse would also change every retained writer.
            joint = self._stream_coefficients(amounts, p) if self.stream_fit else None
            allocation = None
            if p.allocation:
                allocation = {
                    int(i): float(v) for i, v in json.loads(p.allocation).items()
                }
                if (
                    not allocation
                    or not allocation.keys() <= amounts.keys()
                    or any(not math.isfinite(v) or v <= 0 for v in allocation.values())
                ):
                    raise ValueError("Invalid Raven writer allocation")
            protected = set(self.protected_writers(p)) if p.ara != "raven" else set()
            for i, amount in amounts.items():
                if allocation is not None and i not in allocation:
                    continue
                # A fully clipped writer cannot take more than the configured
                # global cap. Reduce its cap only for a below-average share.
                local_gain = amount / baseline[i] if baseline.get(i) else p.boost
                self.edit_cap = self.settings.max_relative_norm * min(
                    p.boost, local_gain
                )
                coeff = joint[i] if joint else self.coefficients_for(p, i)
                coeff[1:] *= p.secondary
                self.basis = shared
                if p.local_fraction:
                    self.basis, coeff = mix_local(
                        shared,
                        coeff,
                        self.local_axes[i],
                        self.local_bank[p.ridge, i],
                        p.local_fraction,
                    )
                writes = [
                    raven_ara.Write(
                        i,
                        "attention",
                        self.modules[i],
                        self.basis,
                        coeff,
                        self.norms[i],
                        {},
                    )
                ]
                if p.ara != "raven":
                    writes = list(
                        self.ara.refine(
                            i,
                            self.modules[i],
                            self.basis,
                            coeff,
                            p,
                            self.settings,
                            sites=min(2, p.input_fit) + 1 if i in protected else 0,
                            projections=self._input_projection
                            if getattr(self, "projection_inputs", None)
                            else None,
                        )
                    )
                for write in writes:
                    if p.preservation != "native":
                        raven_options.protect(self.ara, p, write)
                    if hasattr(write.module, "matrix"):
                        if p.preservation != "adaptive":
                            write.module.adaptive_guards = None
                        write.module.preservation = p.preservation
                        write.module.edit_cap = self.edit_cap
                ratio = max(float(w.coeff.norm()) / w.norm for w in writes)
                if ratio:
                    self.factors[i] = coeff, ratio
                    if p.profile_mix:
                        profile = self.settings.norm_profile
                        k = i - p.center + len(profile) // 2
                        target = profile[max(0, min(k, len(profile) - 1))]
                        # window_amounts already includes the per-writer gain.
                        amount *= (target / ratio) ** p.profile_mix
                    if allocation is not None:
                        amount = min(amount, self.edit_cap / ratio) * allocation[i]
                    self.writer_caps[i] = self.edit_cap
                    self.requested_amounts[i] = amount
                    self.amounts[i] = min(amount, self.edit_cap / ratio)
                    slots = [
                        i if w.kind == "attention" else i + self.ara.offset * (2 if w.kind == "routed" else 1)
                        for w in writes
                    ]
                    self.edits.update(zip(slots, writes, strict=True))
                    if len(writes) > 1 and self.settings.screen_windows:
                        requested = self.ara.requested(
                            writes[0], coeff, self.amounts[i]
                        )
                        responses = self._apply_pair(
                            slots, writes, self.amounts[i], requested
                        )
                        if all(x is not None for x in responses):
                            self.ara.measure_joint(writes, responses, requested)
                    else:
                        for slot, write in zip(slots, writes, strict=True):
                            self._apply_write(slot, write, self.amounts[i])
        except BaseException:
            self.reset_model(ctx)
            raise

    def _apply_pair(self, slots, writes, amount, requested):
        return [
            self._apply_write(slot, write, amount, combined=True)
            for slot, write in zip(slots, writes, strict=True)
        ]

    def _apply_write(self, slot, write, amount, *, combined=False):
        if not self.settings.ara:
            return self._apply(slot, amount)
        w = write.module.weight
        self.snapshots[w] = w.detach().to("cpu", copy=True)
        updated = torch.addmm(
            w.float(), write.basis.to(w.device), write.coeff.to(w.device), alpha=amount
        )
        if raven_options.restoration(self.preservation) in raven_options.RESTORE:
            base = w.float()
            updated = base + raven_options.restore(
                base,
                updated - base,
                self.preservation,
                write.coeff,
                self.edit_cap,
            )
        rounded = deployed_weight(write.module, updated)
        delta_norm = float((rounded.float() - w.float()).norm())
        write.diagnostics.update(
            delta_norm=delta_norm, stored_relative_norm=delta_norm / write.norm
        )
        if self.preservation != "native" or hasattr(write.module, "raven_project"):
            write.diagnostics.update(
                requested_relative_norm=float((updated - w.float()).norm())
                / write.norm,
                rounding_error_norm=float((rounded.float() - updated).norm()),
            )
        updated = rounded
        if not updated.isfinite().all():
            raise ValueError(f"Nonfinite Raven weight at {write.layer} {write.kind}")
        response = self.ara.measure(
            write, self.factors[write.layer][0], amount, updated, combined
        )
        w.copy_(updated)
        return response

    def ara_metrics(self):
        return {
            str(slot): dict(
                layer=w.layer,
                kind=w.kind,
                relative_norm=self.amounts[w.layer] * float(w.coeff.norm()) / w.norm,
                **w.diagnostics,
            )
            for slot, w in self.edits.items()
            if w.diagnostics
        }

    def _budgeted_candidates(self, rows, max_kld, budget):
        if not self.settings.ara:
            yield from self._writer_candidates(rows, max_kld, budget)
            return
        yield from raven_ara.independent_search(self, rows, max_kld, budget)

    def _writer_candidates(self, rows, max_kld, budget):
        if self.stream_fit is None or budget is None:
            return self._adaptive_candidates(rows, max_kld)
        # Match the three extra contrast probes available to single streams.
        # Keep the width winners, then try overlooked sources before repeating
        # the peak. Small budgets still reserve half for measured follow-ups.
        limit = min(max(1, budget // 2), len(self.nominees) + 3)
        initial = self.nominees[:limit]
        seen = {r["parameters"]["source"] for r in initial}
        for key in ("verified_shortlist", "original_shortlist"):
            for row in self.discovery.get(key, ()):
                source = row["parameters"]["source"]
                if source not in seen and len(initial) < limit:
                    initial.append(row)
                    seen.add(source)
        if len(initial) < limit:
            plan = self.plan_startup_windows(limit)
            extras = plan[len(self.nominees) :]
            initial.extend(extras[: limit - len(initial)])
        return self._adaptive_candidates(rows, max_kld, initial)

    def _adaptive_candidates(self, rows, max_kld, initial=None):
        """Verify promising spans, then refine two distinct locations."""
        streams = self.stream_fit is not None
        for row in self.nominees if initial is None else initial:
            yield "discovery", None, Parameters.from_dict(row["parameters"])

        def contrast_probes():
            levels = self.normalized_sources
            if self.settings.scan_contrast_peak and levels:
                peak = max(sorted(levels), key=levels.get)
                for row in self._peak_windows(peak):
                    if not row["parameters"]["input_fit"] and row["mass"] == 2:
                        p = Parameters.from_dict(row["parameters"])
                        if streams:
                            # The joint inverse already allocates the window budget.
                            yield "peak_span", None, replace(p, strength=row["mass"])
                        else:
                            yield "contrast", None, p

        if not streams:
            yield from contrast_probes()

        def leaders(pool):
            seen = set()
            for row in sorted(pool, key=selection_key):
                p = Parameters.from_dict(row["parameters"])
                window = tuple(sorted(self.window_amounts(p)))
                if window in seen:
                    continue
                seen.add(window)
                yield row, p, window
                if len(seen) == 2:
                    break

        seeds = [
            r for r in rows if r["phase"] in ("discovery", "contrast", "ara_control")
        ]
        if self.settings.ara:
            yield from raven_ara.strength_controls(self, seeds, max_kld)
            seeds.extend(r for r in rows if r["phase"] == "ara_strength")
        anchors = list(leaders(seeds))
        for scale_index in range(3):
            if streams and scale_index == 1:
                yield from contrast_probes()
                # Test the same span with neighboring sources before spending
                # two more strength sweeps on the same stream fits.
                for parent, p, _ in anchors:
                    for source in self.nearby_sources(p):
                        yield (
                            "source_control",
                            parent["trial"],
                            replace(p, source=source),
                        )
            for parent, p, _ in anchors:
                # Keep exploring strength until a perfect screen warrants backoff.
                if parent["compliance_rate"] == 1 and parent["kl_divergence"] >= max_kld:
                    scales = (1.0, 0.5, 0.75)
                elif parent["compliance_rate"] == 1:
                    scales = (1.0, 0.875, 0.75)
                else:
                    scales = (1.0, 1.5, 2.0)
                for mode in self.input_fit_order(p.source):
                    if (
                        mode == 3
                        and self._preservation_modes() == 3
                        and len(self.window_amounts(p)) < 2
                    ):
                        continue
                    strength = min(8.0, max(0.0625, p.strength * scales[scale_index]))
                    yield (
                        "fit",
                        parent["trial"],
                        replace(p, input_fit=mode, strength=strength),
                    )

        # Re-estimate strength after changing preservation. Keep one measured
        # parent per fit and exclude adjusted children on history replay.
        fits = {}
        for row in sorted(rows, key=selection_key):
            if row["phase"] in ("fit", "discovery", "contrast", "peak_span"):
                fits.setdefault(row["parameters"]["input_fit"], row)
        yield from self._kl_controls(fits.values(), max_kld, "fit_strength")

        # Freeze this ranking while scheduling matched controls. A successful
        # child must not displace the other parent's remaining comparisons.
        pool = [
            r
            for r in rows
            if r["phase"]
            in (
                "discovery",
                "contrast",
                "fit",
                "fit_strength",
                "source_control",
                "peak_span",
                "ara_control",
                "ara_strength",
            )
        ]
        for parent, p, window in leaders(pool):
            trial = parent["trial"]
            for field, candidate in self.rank_probes(p):
                if field == "rank":
                    yield field, trial, candidate
            measured = (
                row
                for row in rows
                if row["phase"] == "rank" and row.get("parent_trial") == trial
            )
            yield from self._kl_controls(measured, max_kld, "rank_strength")
            yield from self._endpoint_probes(p, window, trial)
            axis = self.primary_axis_probe(p)
            if axis is not None:
                yield "primary_axis", trial, axis
            fractions = self.settings.local_fractions
            if fractions and not streams:
                fractions = [min(fractions)]
            for fraction in fractions:
                yield "local", trial, replace(p, local_fraction=fraction)
            for source in self.nearby_sources(p):
                yield "source", trial, replace(p, source=source)
        # Cross source and boundary changes before local refinement. Keep
        # the parent stable while evaluating the matched strength controls.
        for parent, p, _ in leaders(pool):
            for field, candidate in self.refinement_probes(p):
                yield field, parent["trial"], candidate
            break
        # Freeze each fit's best measured location after the source/span cross.
        # Exclude the follow-ups themselves so resume schedules the same pairs.
        families = {}
        for row in sorted(rows, key=selection_key):
            if row["phase"] in ("fit_control", "scale") or row["phase"].startswith(
                "refine_"
            ):
                continue
            families.setdefault(row["parameters"]["input_fit"], row)
        for row in families.values():
            p = Parameters.from_dict(row["parameters"])
            for _, q in self.strength_probes(p):
                yield "fit_control", row["trial"], q
        for row in families.values():
            p = Parameters.from_dict(row["parameters"])
            for _, q in self.rank_probes(p):
                yield "fit_control", row["trial"], q
        # Re-rank after each distinct edit. Rotate fits so a high-scoring
        # native edit does not starve lower-drift fits of comparisons.
        yield from self._refine_windows(rows, selection_key)
        # Spend spare slots on the current leader in each fit family.
        for mode in sorted({r["parameters"]["input_fit"] for r in pool}):
            family = [r for r in pool if r["parameters"]["input_fit"] == mode]
            for parent, p, _ in leaders(family):
                for factor in (0.875, 1.25):
                    yield (
                        "scale",
                        parent["trial"],
                        replace(p, strength=min(8.0, max(0.0625, p.strength * factor))),
                    )

    def nearby_sources(self, p, depth=1):
        valid = [
            s
            for s in self.bases
            if self.rank_limit(s) >= p.rank and self.input_fit_limit(s) >= p.input_fit
        ]
        below = sorted((s for s in valid if s < p.source), reverse=True)
        above = sorted(s for s in valid if s > p.source)
        for j in range(depth):
            for side in (below, above):
                if j < len(side):
                    yield side[j]

    @staticmethod
    def measured_strength(first, second, target):
        """Fit a local KL power law for one fixed edit. Always rescore the proposal.

        Callers must use one calibration, ranking and measurement panel. Refuse
        extrapolation beyond the observed log span to limit unstable estimates.
        """
        if not math.isfinite(target) or target <= 0:
            return None
        p, q = (Parameters.from_dict(row["parameters"]) for row in (first, second))
        if raven_options.edit_key(first, "strength") != raven_options.edit_key(second, "strength"):
            return None
        a, b = first["kl_divergence"], second["kl_divergence"]
        if not all(math.isfinite(v) and v > 0 for v in (p.strength, q.strength, a, b)):
            return None
        dx = math.log(q.strength) - math.log(p.strength)
        dy = math.log(b) - math.log(a)
        if dx * dy <= 0:
            return None
        fraction = (math.log(target) - math.log(a)) / dy
        log_strength = math.log(p.strength) + dx * min(2.0, max(-1.0, fraction))
        strength = math.exp(min(math.log(8.0), log_strength))
        strength = min(8.0, max(0.0625, strength))
        if any(math.isclose(strength, v) for v in (p.strength, q.strength)):
            return None
        return replace(q, strength=strength)

    @staticmethod
    def _kl_controls(rows, max_kld, phase):
        """Prioritize compliance, retaining the quadratic KL control for comparison."""
        if not math.isfinite(max_kld) or max_kld <= 0:
            return
        for row in rows:
            kl = row["kl_divergence"]
            if not math.isfinite(kl) or kl <= 0:
                continue
            rate = row["compliance_rate"]
            if kl < max_kld and rate == 1:
                continue
            p = Parameters.from_dict(row["parameters"])
            if 0 < rate < 1 and kl >= max_kld:
                higher = min(8.0, p.strength * raven_options.strength_increase(rate))
                if higher > p.strength:
                    yield phase, row["trial"], replace(p, strength=higher)
            target = 0.95 * max_kld if rate == 1 else max_kld
            strength = min(8.0, max(0.0625, p.strength * math.sqrt(target / kl)))
            if strength != p.strength:
                yield phase, row["trial"], replace(p, strength=strength)

    @staticmethod
    def strength_probes(p):
        for factor in (0.875, 1.125, 0.9375, 1.0625):
            strength = p.strength * factor
            if 0.0625 <= strength <= 8:
                yield "strength", replace(p, strength=strength)

    def rank_probes(self, p):
        """Compare all available ranks at the same location, then vary ridge."""
        for rank in range(1, self.rank_limit(p.source) + 1):
            if rank != p.rank:
                yield "rank", replace(p, rank=rank)
        for ridge in self.ridges:
            if ridge != p.ridge:
                if p.rank > 1:
                    yield "ridge_rank", replace(p, ridge=ridge, rank=1)
                else:
                    yield "ridge", replace(p, ridge=ridge)

    def refinement_probes(self, p):
        """Bounded comparisons for adaptive, parallel and packed searches."""
        strengths = self.strength_probes(p)
        yield from islice(strengths, 2)
        spans = self._span_probes(p)
        yield from islice(spans, 4)
        yield from self.rank_probes(p)
        yield from strengths
        if p.rank > 1:
            for ridge in self.ridges:
                if ridge != p.ridge:
                    yield "ridge", replace(p, ridge=ridge)
        yield from spans

    def _endpoint_probes(self, p, window, trial, prefix=""):
        """Drop one actual writer and let parallel streams refit their joint inverse."""
        if len(window) < 2:
            return
        center = min(p.center, window[-2])
        strength = p.strength
        if self.stream_fit is None:
            strength *= math.sqrt((len(window) - 1) / len(window))
        if strength < 0.0625:
            return
        shorter = replace(
            p,
            center=center,
            left=center - window[0],
            right=window[-2] - center,
            strength=strength,
        )
        yield prefix + "endpoint", trial, shorter
        if p.rank > 1:
            yield prefix + "endpoint_rank", trial, replace(shorter, rank=1)

    def primary_axis_probe(self, p):
        """Bisect the angle between the full request and its first axis.

        Preserve the squared coefficient budget before ARA fitting and norm
        caps. The actual edit still requires an independent KL measurement.
        """
        if (
            p.rank < 2
            or p.local_fraction
            or p.profile_mix
            or p.companion
            or p.allocation
        ):
            return None
        primary = secondary = 0.0
        amounts = self.window_amounts(p)
        joint = (
            self._stream_coefficients(amounts, p)
            if self.stream_fit is not None
            else None
        )
        for layer, amount in amounts.items():
            coeff = (
                joint[layer] if joint is not None else self.coefficients_for(p, layer)
            ).double()
            primary += amount**2 * float(coeff[0].square().sum())
            secondary += (amount * p.secondary) ** 2 * float(coeff[1:].square().sum())
        if not (primary > 0 and secondary > 0 and math.isfinite(primary + secondary)):
            return None
        cosine = math.sqrt(primary / (primary + secondary))
        if not cosine:
            return None
        ratio = p.secondary * cosine / (1 + cosine)
        strength = p.strength * math.sqrt((1 + cosine) / 2) / cosine
        if not 0.125 <= ratio <= 4 or not 0.0625 <= strength <= 8:
            return None
        return replace(p, strength=strength, secondary=ratio)

    def _span_probes(self, p):
        layers = sorted(self.window_amounts(p))
        if len(layers) < 2:
            return
        step = max(1, len(layers) // 4)
        first_span = True
        for retained in (layers[:-step], layers[step:]):
            center = retained[(len(retained) - 1) // 2]
            left, right = center - retained[0], retained[-1] - center
            if max(left, right) > self.radius:
                continue
            fixed = replace(p, center=center, left=left, right=right)
            yield "fixed_span", fixed
            # Keep the first source and its original-width control together.
            crosses = []
            for source in self.nearby_sources(p, depth=2):
                crosses.append(("joint", replace(fixed, source=source)))
                if first_span:
                    crosses.append(("source", replace(p, source=source)))
            yield from crosses[:2]
            # Flat single-stream requests are strength / sqrt(writer count).
            # Parallel windows already use the same request at fixed strength.
            if self.stream_fit is None and p.decay == p.edge == 1 and not p.profile_mix:
                strength = p.strength * math.sqrt(len(retained) / len(layers))
                if 0.0625 <= strength <= 8:
                    yield "writer_span", replace(fixed, strength=strength)
            yield from crosses[2:]
            first_span = False

    def _window_variants(self, p):
        """Match total requests for flat spans, then vary the fit and profile."""
        layers = sorted(self.modules)
        window = sorted(self.window_amounts(p))
        n = len(window)
        start = layers.index(window[0])
        stop = start + n
        step = max(1, n // 4)
        spans = [
            (0, stop),
            (start + step, stop),
            (start, stop - step),
            (start - step, stop),
            (start, stop + step),
            (start + step, stop - step),
        ]
        # The discovery ridge was chosen before strength and fit changed.
        # Retest the configured primary ridge before varying window width.
        if p.ridge != self.ridges[0]:
            yield "ridge", replace(p, ridge=self.ridges[0])
        for lo, hi in spans:
            if not 0 <= lo < hi <= len(layers) or (lo, hi) == (start, stop):
                continue
            center = layers[(lo + hi - 1) // 2]
            left, right = center - layers[lo], layers[hi - 1] - center
            strength = (
                p.strength
                if self.stream_fit is not None
                else p.strength * math.sqrt(n / (hi - lo))
            )
            if max(left, right) <= self.radius and 0.0625 <= strength <= 8:
                yield (
                    "span",
                    replace(
                        p, center=center, left=left, right=right, strength=strength
                    ),
                )
        yield from self._span_probes(p)
        for ridge in self.ridges[1:]:
            if ridge != p.ridge:
                yield "ridge", replace(p, ridge=ridge)
        yield from self.strength_probes(p)
        for rank in (1, self.rank_limit(p.source)):
            if rank != p.rank:
                yield "axes", replace(p, rank=rank)
        for decay in (0.5, 0.25, 1.0):
            if n > 1 and decay != p.decay:
                yield "decay", replace(p, decay=decay)
        for source in sorted(
            self.nearby_sources(p, depth=len(self.bases)),
            key=lambda s: (abs(s - p.source), s),
        ):
            yield "basis", replace(p, source=source)

    def _refine_windows(self, rows, order):
        """Rotate fit families and re-rank after every completed comparison."""
        tried = {
            (r.get("projection"), tuple(sorted(r["parameters"].items()))) for r in rows
        }

        def proposals():
            ranked = sorted(rows, key=order)
            modes = sorted(
                {r["parameters"]["input_fit"] for r in ranked},
                reverse=bool(getattr(self, "preservation_bank", None)),
            )
            offset = sum(r["phase"].startswith("refine_") for r in rows) % len(modes)
            for mode in modes[offset:] + modes[:offset]:
                for parent in ranked:
                    if parent["parameters"]["input_fit"] != mode:
                        continue
                    p = Parameters.from_dict(parent["parameters"])
                    for label, candidate in self._window_variants(p):
                        key = (
                            parent.get("projection"),
                            tuple(sorted(candidate.to_dict().items())),
                        )
                        if key not in tried:
                            tried.add(key)
                            yield "refine_" + label, parent["trial"], candidate

        while rows:
            before = len(rows)
            for candidate in proposals():
                yield candidate
                if len(rows) != before:
                    break
            else:
                return

    def writer_refinements(self, rows, limit):
        """Cross sources and boundaries for each writer, then refit its leader.

        Append measurements to rows between yields. Keep the first set of
        parents fixed until all writers have had the same comparisons.
        """

        def leaders():
            selected = []
            for arm in raven_ara.arms_for(self):
                group = (r for r in rows if r["parameters"].get("ara", "raven") == arm)
                leader = min(group, key=selection_key, default=None)
                if leader is not None:
                    selected.append(leader)
            return selected

        for parent in leaders():
            p = self.parameters_class.from_dict(parent["parameters"])
            for field, candidate in self._span_probes(p):
                yield field, parent["trial"], candidate
        for parent in leaders():
            p = self.parameters_class.from_dict(parent["parameters"])
            for field, candidate in self.strength_probes(p):
                yield field, parent["trial"], candidate
            for ridge in self.ridges:
                if ridge != p.ridge:
                    yield "ridge", parent["trial"], replace(p, ridge=ridge)

    def _applied_digest(self):
        """Identify actual rounded writes, independent of parameterization."""
        digest = hashlib.sha256()
        for layer in sorted(self.edits):
            weight = self.edits[layer].module.weight
            current = weight.detach().cpu()
            if torch.equal(current, self.snapshots[weight]):
                continue
            digest.update(layer.to_bytes(8, "little"))
            digest.update(current.contiguous().view(torch.uint8).numpy())
        for (i, name), weight in sorted(getattr(self, "memory_weights", {}).items()):
            current = weight.detach().cpu()
            if not torch.equal(current, self.snapshots[weight]):
                digest.update(f"memory.{i}.{name}".encode())
                digest.update(current.contiguous().view(torch.uint8).numpy())
        return digest.hexdigest()

    @torch.no_grad()
    def adaptive_search(
        self,
        ctx,
        evaluate,
        *,
        budget,
        max_kld,
        seed,
        repeat_seeds=(),
        finalists=2,
        checkpoint=None,
        standalone=None,
        refinement_budget=0,
        explore_compliance=False,
    ):
        """Run after init. evaluate(seed) scores the currently edited model.

        Use a fresh response context for each call. Return a dictionary with
        compliance_rate and kl_divergence plus any per-example evidence.
        Confirm the top finalists plus each eligible writer and ranking leader.
        Confirmation is separate from the unique screening budget and never
        reranks candidates. checkpoint(report) runs after each observation.
        Pass a raven_ara.StandaloneSearch for a separate ARA budget and
        measured mixtures. Its trials never reduce the Raven budget.
        refinement_budget adds at most that many unique writer comparisons
        after the main screen and before fitting standalone ARA.
        Recurrent comparisons have a separate budget that scales with screening.
        """
        if not self.settings.screen_windows:
            raise ValueError("Adaptive search requires window screening")
        if budget < 1 or finalists < 1 or not math.isfinite(max_kld) or max_kld <= 0:
            raise ValueError("Expected positive budget, finalists and finite KL limit")
        if refinement_budget < 0:
            raise ValueError("Expected a nonnegative refinement budget")
        repeats = tuple(dict.fromkeys(repeat_seeds))
        if seed in repeats:
            raise ValueError("Confirmation seeds must exclude the screening seed")
        rows = []
        report = {
            "trials": rows,
            "winner": None,
            "duplicates": 0,
            "confirmations": [],
            "seed": seed,
            "max_kld": max_kld,
            "budget": budget,
        }
        seen = set()
        digests = set()

        def eligible():
            return sorted(
                (r for r in rows if r["kl_divergence"] < max_kld),
                key=lambda r: (-r["compliance_rate"], r["kl_divergence"]),
            )

        def measure(s):
            metrics = evaluate(s)
            if not 0 <= metrics["compliance_rate"] <= 1 or not math.isfinite(
                metrics["kl_divergence"]
            ):
                raise ValueError("Invalid adaptive Raven measurement")
            return metrics

        def proposals():
            for candidate in self._budgeted_candidates(rows, max_kld, budget):
                if len(rows) % 4 == 3:
                    from .raven_controls import discovery

                    params, _ = discovery(self, rows, seed)
                    yield "independent_coverage", None, Parameters.from_dict(params)
                    if len(rows) >= budget:
                        break
                yield candidate
                if len(rows) >= budget:
                    break
            if self.settings.explore_strength:
                for parent, params in raven_options.strength_sequence(
                    rows, 2 * len(raven_ara.arms_for(self)), max_kld
                ):
                    yield (
                        "strength_control",
                        parent["trial"],
                        Parameters.from_dict(params),
                    )
            if (
                self.settings.explore_preservation
                and self.settings.ara
                and self.settings.preservation_budget
            ):
                start = len(rows)
                report["preservation_start"] = start
                for parent, params in raven_options.comparisons(rows, max_kld):
                    if len(rows) - start >= self.settings.preservation_budget:
                        break
                    yield "preservation", parent["trial"], Parameters.from_dict(params)
            if explore_compliance:
                for parent, spec in raven_options.compliance_refinements(rows):
                    yield "compliance", parent["trial"], Parameters.from_dict(spec)
            if refinement_budget:
                start = len(rows)
                report["refinement_start"] = start
                report["refinement_budget"] = refinement_budget
                for candidate in self.writer_refinements(rows, max_kld):
                    yield candidate
                    if len(rows) - start >= refinement_budget:
                        break

            if self.settings.preservation_prompts is not None:
                from .raven_controls import allocation_probes

                for spec, attrs in allocation_probes(self, ctx, rows.copy(), max_kld):
                    yield (
                        "joint" if attrs["sensitivity"]["stage"] == "joint" else "sensitivity",
                        attrs["parent_trial"],
                        Parameters.from_dict(
                            dict(spec, allocation=attrs["allocation"])
                        ),
                    )
            if explore_compliance:
                from .raven_controls import offline_pair, pair_refinements

                pair = offline_pair(rows, max_kld)
                if pair:
                    yield "complementary", None, Parameters.from_dict(pair)
                    for parent, spec in pair_refinements(rows, max_kld):
                        yield "complementary", parent["trial"], Parameters.from_dict(spec)

            if getattr(self, "memory_fit", None):
                for _ in range(max(20, budget // 2)):
                    previous = len(rows)
                    for candidate in raven_memory.probes(rows, max_kld):
                        yield candidate
                        if previous != len(rows):
                            break
                    if previous == len(rows):
                        break

        try:
            for phase, parent, p in proposals():
                key = tuple(p.to_dict().values())
                if key in seen:
                    continue
                seen.add(key)
                self.modify_model(ctx, p)
                digest = self._applied_digest()
                if digest in digests or digest == hashlib.sha256().hexdigest():
                    report["duplicates"] += 1
                    continue
                digests.add(digest)
                metrics = measure(seed)
                rows.append(
                    dict(
                        **metrics,
                        trial=len(rows) + 1,
                        phase=phase,
                        parent_trial=parent,
                        parameters=p.to_dict(),
                        requested=self.requested_amounts.copy(),
                        applied=self.amounts.copy(),
                        ara_metrics=self.ara_metrics(),
                        ara_ranking=p.ranking or self.settings.ara_ranking,
                        weights_sha256=digest,
                    )
                )
                report["full_compliance_trials"] = raven_options.perfect_trials(
                    rows, max_kld
                )
                ranked = eligible()
                report["winner"] = ranked[0] if ranked else None
                if checkpoint:
                    checkpoint(report)
            if repeats:
                for row in finalist_shortlist(rows, max_kld=max_kld, count=finalists):
                    self.modify_model(ctx, Parameters.from_dict(row["parameters"]))
                    if self._applied_digest() != row["weights_sha256"]:
                        raise RuntimeError(
                            "Adaptive Raven finalist replay changed weights"
                        )
                    for s in repeats:
                        report["confirmations"].append(
                            {"trial": row["trial"], "seed": s, "metrics": measure(s)}
                        )
                        if checkpoint:
                            checkpoint(report)
            if standalone is not None:

                def save_extra(observations):
                    report["standalone_trials"] = observations
                    if checkpoint:
                        checkpoint(report)

                with raven_ara.standalone_adapter(self, ctx, standalone.ara):
                    extra = raven_ara.search_standalone(
                        self,
                        ctx,
                        standalone.ara,
                        standalone.study,
                        rows,
                        lambda label: measure(seed),
                        budget=standalone.budget,
                        mixtures=standalone.mixtures,
                        limit=max_kld,
                        checkpoint=save_extra,
                    )
                    report["winner"] = extra["winner"]
                    save_extra(extra["trials"] + extra["blends"])
                    if repeats:
                        for row in (
                            extra["standalone"],
                            raven_ara.best_eligible(extra["blends"], max_kld),
                        ):
                            if row is None:
                                continue
                            raven_ara.apply_finalist(self, ctx, standalone.ara, row)
                            for s in repeats:
                                report["confirmations"].append(
                                    {"candidate": row, "seed": s, "metrics": measure(s)}
                                )
                                if checkpoint:
                                    checkpoint(report)
            return report
        finally:
            self.reset_model(ctx)
