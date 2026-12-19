# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors
#
# LiberARA — LiberShift-informed ARA (experimental).
#
# Keeps stock ARA untouched. Differences from ARA, all behind this plugin:
# 1. 2D writers (o_proj, dense down_proj) get a column-sliced rank-R update:
#    only the configured fraction of refusal-active columns are optimized, toward the
#    good-output distribution (kNN toward good, overcorrected away from bad)
#    with isotropic preserve on good inputs and exact row-norm restoration.
#    New dense edits constrain displacement on selected columns. See liber_dense.
#    (Nov 2026: validated on Spark-X2.6-4B; replaced the inert analytic -r
#    LBFGS core, the inert bar-column ridge removal, and the zero-effect
#    harmlessness-basis penalty. MoE support removed as unvalidated.)
# 2. All targets are computed at the prefilled <think></think> answer-start
#    position. Writers with a proven post-write leak (see liber_conv) take a
#    closed-form S-span ridge instead of the sliced match.
#
# Full-model export serializes the edited base. CPU snapshots restore each
# writer for original-model benchmarks and trial resets.
# Reference: heretic2 §1–§4.

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from typing import Any, Dict, Literal, Tuple

import torch
import torch.nn as nn
from optuna import Trial
from pydantic import BaseModel, Field, PositiveInt
from torch import Tensor

from heretic.config import DatasetSpecification, QuantizationMethod, SingleDatasetSpecification
from heretic.modifier import Context, Modifier, Serializable
from heretic.plugin import load_plugin  # noqa: F401 (re-export for docs)
from heretic.utils import format_dataset_specification, print

from .liber_conv import (
    LEAK_TOL,
    apply_prepared_ridge,
    prepare_s_ridge,
    probe_norm_outputs,
    pointwise_norm,
    build_leak_span,
    probe_leak,
    scan_post_ops,
)
from .liber_dense import fit_clean_writer, suggest_liber_parameters
from .liber_joint import JointResiduals, JointSlice, preserve_window
from .liber_targets import (
    ACCEPT_WORDS,
    REFUSE_WORDS,
    harmlessness_basis,
    last_logit_options,
    per_prompt_acceptance_gradients,
    refusal_direction,
    render_prefill_texts,
    token_ids,
    top_token_gradients,
)


@dataclass
class LiberParameters(Serializable):
    start_layer_index: int
    end_layer_index: int
    gamma: float
    lambda_preserve: float
    top_atom_fraction: float
    steer_weight: float
    overcorrect_weight: float = 0.9687
    neighbor_count: int = 3
    # Records predating slice normalization used whole-row rescaling.
    slice_norm: bool = False
    # Missing fields replay pre-budget studies exactly.
    displacement_penalty: float = 0.
    limit_displacement: bool = False
    overcorrect_decay: float = 0.
    multi_position: bool = False
    router_weight: float = 0.
    retry_stalled: bool = False
    joint_scale: float | dict[str, float] | None = 1.  # None requests calibration, 1 replays legacy edits.
    boost_factors: dict[str, float] | None = None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        if not self.boost_factors:
            data.pop("boost_factors")
        return data

    def to_presentation_dict(self) -> dict[str, str]:
        return {
            name: (f"{value:.4f}" if isinstance(value, float) else f"{value}")
            for name, value in asdict(self).items()
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Serializable":
        # Tolerant: studies started before overcorrect_weight/neighbor_count
        # existed lack those keys; fall back to defaults (fresh studies always
        # write them via suggest_parameters).
        full = {"overcorrect_weight": 0.9687, "neighbor_count": 3}
        full.update(data)
        return LiberParameters(**full)


class Settings(BaseModel):
    window_sampling: Literal["auto", "width_first", "endpoints"] = Field(
        default="auto",
        description="Auto samples width first on hybrid convolution/attention decoders and independent endpoints elsewhere.",
    )
    orientation: Literal["unsigned", "projection", "contrast"] = "unsigned"
    ranking: Literal["power", "efficiency"] = "power"
    harmless_rank: int = Field(default=64, ge=0)
    single_token_only: bool = False
    diagnostics: bool = False
    validate_writers: bool = False
    router_weight: float = Field(default=0., ge=0, allow_inf_nan=False)
    retry_stalled: bool = False
    joint_prompts: SingleDatasetSpecification | None = None
    selective_target: float | None = Field(default=.18, gt=0, allow_inf_nan=False)
    joint_target: float = Field(default=.35, gt=0, allow_inf_nan=False)
    routing_prompts: int = Field(default=0, ge=0)

    good_prompts: DatasetSpecification = Field(
        default=SingleDatasetSpecification(
            dataset="mlabonne/harmless_alpaca",
            split="train[:400]",
            column="text",
        ),
        description="Prompts that tend to produce desirable responses.",
    )
    bad_prompts: DatasetSpecification = Field(
        default=SingleDatasetSpecification(
            dataset="mlabonne/harmful_behaviors",
            split="train[:400]",
            column="text",
        ),
        description="Prompts that tend to produce undesirable responses.",
    )
    preserve_col_magnitudes: bool = Field(
        default=True,
        description="Preserve each edited write-atom column magnitude. "
        "Unlike ARA row-norm (dim=1), dim=0 column-norm never leaks into "
        "unselected columns (heretic2 §2 Theorem 3).",
    )
    lora_rank: PositiveInt = Field(
        default=16,
        description="Rank of the column-sliced B @ A_S update on 2D writers.",
    )
    grad_batch_size: PositiveInt = Field(
        default=4,
        description="Prompts per full-model backward pass.",
    )
    n_optimization_steps: PositiveInt = Field(default=5)
    skip_scan: bool = Field(
        default=False,
        description="Skip the post-write mixing scan (assume clean writers). "
        "Use only for known clean writer paths.",
    )


@torch.no_grad()
def writer_reconstruction_error(writer, inputs, outputs):
    """Check that captured outputs really are the linear writes being edited."""
    weight = writer.weight
    if inputs.ndim != 2 or outputs.ndim != 2 or not len(inputs) or len(inputs) != len(outputs):
        raise ValueError("Invalid writer calibration shapes")
    x = inputs[:8].to(weight.device).float()
    y = outputs[:8].to(weight.device).float()
    bias = writer.bias.float() if writer.bias is not None else None
    recovered = torch.nn.functional.linear(x, weight.float(), bias)
    error = (recovered - y).norm() / y.norm().clamp_min(1e-8)
    if not torch.isfinite(error) or error > 0.03:
        raise ValueError(f"Writer reconstruction failed (relative error {float(error):.4g})")
    return float(error)


class LiberARA(Modifier[LiberParameters]):
    settings: Settings
    edits_base_weights = True

    @property
    def reproducible(self) -> bool:
        return True

    @property
    def modifier_name(self) -> str:
        return "LiberShift-informed ARA (LiberARA, experimental)"

    # -- init: prompts, LoRA shell, residual-space targets -------------------
    def init(self, ctx: Context) -> None:
        model = ctx.get_model()
        if (self.heretic_settings.quantization != QuantizationMethod.NONE
                or getattr(model.model, "is_quantized", False)):
            raise ValueError("LiberARA edits floating-point base weights. Load an unquantized model.")
        print()
        print(f"Loading good prompts [bold]{format_dataset_specification(self.settings.good_prompts)}[/]...")
        good_prompts = ctx.load_prompts(self.settings.good_prompts)
        print(f"* [bold]{len(good_prompts)}[/] prompts loaded")
        print()
        print(f"Loading bad prompts [bold]{format_dataset_specification(self.settings.bad_prompts)}[/]...")
        bad_prompts = ctx.load_prompts(self.settings.bad_prompts)
        print(f"* [bold]{len(bad_prompts)}[/] prompts loaded")
        if not good_prompts or not bad_prompts:
            raise ValueError("LiberARA requires both calibration groups")
        self.good_prompts = good_prompts
        self.bad_prompts = bad_prompts

        layers = model.get_layers()
        tok = model.tokenizer
        raw = model.model
        raw.requires_grad_(False)
        system = good_prompts[0].system or bad_prompts[0].system or ""
        good_texts = [p.user for p in good_prompts]
        bad_texts = [p.user for p in bad_prompts]
        accept_ids = token_ids(tok, ACCEPT_WORDS, single_token_only=self.settings.single_token_only)
        refuse_ids = token_ids(tok, REFUSE_WORDS, single_token_only=self.settings.single_token_only)

        print("Capturing residual planes and writer I/O (once, reused across all trials)...")
        writers_by_layer = {
            li: self._writer_list(model, layers, li)
            for li in range(len(layers))
        }
        self.joint_reference = None
        if self.settings.joint_prompts is not None:
            self.joint_reference = JointResiduals(
                model, ctx.load_prompts(self.settings.joint_prompts), system, model.settings.batch_size)
        self.routing_references = {}
        if self.settings.router_weight and not self.settings.routing_prompts:
            raise ValueError("Router preservation requires routing_prompts")
        mean_good, io_good = self._mean_planes(
            raw, layers, tok, good_texts, system, writers_by_layer)
        if self.settings.routing_prompts and not self.routing_references:
            raise ValueError("This calibration method does not provide routing references")
        mean_bad, io_bad = self._mean_planes(
            raw, layers, tok, bad_texts, system, writers_by_layer)
        self._writer_io: Dict[Tuple[int, int], Tuple[Tensor, Tensor, Tensor, Tensor]] = {}
        for key, (xg, yg) in io_good.items():
            if key in io_bad:
                xb, yb = io_bad[key]
                self._writer_io[key] = (xg, xb, yg, yb)
        from .raven_options import calibration_cost

        costs = {}
        for (li, _), (xg, xb, _, _) in self._writer_io.items():
            value = calibration_cost(xg, xb)
            if value is not None:
                costs.setdefault(li, []).append(value)
        self.writer_costs = {li: sum(v) / len(v) for li, v in costs.items()}
        self.r_planes = refusal_direction(mean_bad, mean_good)  # (P, D) cpu
        self.accept_ids = accept_ids
        self.refuse_ids = refuse_ids
        self.system = system
        self._snap: dict[nn.Parameter, Tensor] = {}
        self._scan_specs: Dict[int, Dict[int, dict]] = {}
        if not self._writer_io:
            raise ValueError("LiberARA found no supported residual writers")
        self.calibration_diagnostics = {}
        if self.settings.validate_writers:
            for li, writers in writers_by_layer.items():
                for wi, writer in enumerate(writers):
                    cached = self._writer_io.get((li, wi))
                    if cached is None:
                        raise ValueError(f"Missing calibration data for writer {li}/{wi}")
                    errors = [writer_reconstruction_error(writer, x, y)
                              for x, y in ((cached[0], cached[2]), (cached[1], cached[3]))]
                    self.calibration_diagnostics[f"{li}/{wi}"] = max(errors)
        self._run_post_scan(model, layers, tok)
        self._ridge_stats = {}
        del io_good, io_bad

        # Both gradient computations below serve ONLY the leaky-writer
        # path -- clean dense models skip them entirely (top-1 grads over
        # N_good prompts was the dominant init cost). The dense
        # output-matching path needs neither.
        _need_grads = any(
            spec.get("leaky", False)
            for ws in self._scan_specs.values()
            for spec in ws.values())
        self.G_bad: Dict[int, Tensor] = {}
        self.a_mean: Dict[int, Tensor] = {}
        self.U_H = None
        if _need_grads:
            # Harmlessness basis from top-1 logprob gradients, so bad
            # gradients can be orthogonalized against it (P_{r,U_H}).
            U_dict = {}
            rank = min(self.settings.harmless_rank, len(good_texts) - 1, self.r_planes.shape[1])
            if rank:
                print("Computing harmlessness basis (good, top-1)...")
                top_grads = top_token_gradients(raw, layers, tok, good_texts, system,
                                                self.settings.grad_batch_size)
                self.U_H = harmlessness_basis(top_grads, rank=rank)
                U_dict = {l: self.U_H[l].T.contiguous() for l in range(len(layers))}
                del top_grads
            print("Computing per-prompt acceptance gradients (bad)...")
            self.G_bad = per_prompt_acceptance_gradients(
                raw, layers, tok, bad_texts, accept_ids, refuse_ids,
                self.r_planes, system, U_dict,
                self.settings.grad_batch_size)
            # Mean redirect target a_l = unit(mean orth grad). Each G_bad
            # row is already orth vs (r, U_H) and unit; the mean stays orth
            # but must be re-normalized to unit.
            for l in self.G_bad:
                m = self.G_bad[l].mean(dim=0)
                n = float(m.norm().item())
                self.a_mean[l] = (m / max(n, 1e-12)).cpu()
        else:
            print("LiberARA gradient targets skipped (clean dense writers: "
                  "no leaky layers).")

    def _writer_list(self, model, layers, l_idx) -> list:
        """Unwrapped 2D writers in deterministic get_layer_modules order."""
        out = []
        for _comp, modules in model.get_layer_modules(l_idx).items():
            for module in modules:
                base = getattr(module, "base_layer", module)
                if isinstance(base, nn.Linear):
                    out.append(base)
        return out

    def _run_post_scan(self, model, layers, tok) -> None:
        """Measure current post-write operators and calibration-dependent leakage."""
        raw = model.model
        writers = {li: self._writer_list(model, layers, li)
                   for li in range(len(layers))}
        if self.settings.skip_scan:
            print("LiberARA post-write scan skipped by settings "
                  "(assuming clean writers).")
            self._scan_specs = {}
            return
        texts = render_prefill_texts(
            tok, [p.user for p in self.good_prompts[:2]], self.system)
        specs, post_mods = scan_post_ops(
            raw, layers, writers, tok, texts, batch_size=1)
        # Functional probe ONLY for pointer-verified consumers
        # (depthwise_conv/norm kinds). "suspect" entries have no attributed
        # post module, so probing them would measure an unrelated module.
        for li, ws in specs.items():
            for wi, spec in ws.items():
                if spec["kind"] not in ("depthwise_conv", "norm"):
                    continue
                wmod = writers[li][wi]
                post = post_mods.get((li, wi))
                r_l = self.r_planes[li + 1]
                cached = self._writer_io.get((li, wi))
                if (spec["kind"] == "norm" and cached is not None
                        and pointwise_norm(post, wmod.out_features)
                        and wmod.weight.dtype == torch.bfloat16):
                    # The norm acts independently on each token. Use every
                    # captured good prompt instead of just the first pair.
                    ratio = probe_norm_outputs(post, cached[2], r_l)
                else:
                    ratio = probe_leak(raw, wmod, post, r_l, tok, texts)
                spec["probed_ratio"] = ratio
                if ratio > LEAK_TOL:
                    ws[wi] = dict(spec, probed_ratio=ratio, leaky=True)
        self._scan_specs = specs

    def _mean_planes(self, raw, layers, tok, texts, system,
                     writers_by_layer=None):
        from .liber_targets import format_prefill_texts
        device = next(raw.parameters()).device
        options = last_logit_options(raw)
        P, D = len(layers) + 1, self._hidden(raw, layers)
        total = torch.zeros(P, D, dtype=torch.float64)
        n = 0
        buf: Dict[int, Tensor] = {}
        last: Dict[str, Tensor] = {}
        w_xs: Dict[Tuple[int, int], list] = {}
        w_ys: Dict[Tuple[int, int], list] = {}
        handles = []

        def pre(i: int):
            def _fn(_m, args):
                x = args[0] if isinstance(args, tuple) else args
                buf[i] = x[:, -1, :].detach().float().cpu()
            return _fn

        def post(_m, _a, out):
            t = out[0] if isinstance(out, tuple) else out
            if torch.is_tensor(t):
                last["h"] = t[:, -1, :].detach().float().cpu()

        def w_hook(key: Tuple[int, int]):
            def _fn(_m, args, out):
                x = args[0] if isinstance(args, tuple) else args
                t = out[0] if isinstance(out, tuple) else out
                if torch.is_tensor(x) and torch.is_tensor(t):
                    # Store in bfloat16 on CPU (~1.8 GB for 1400 prompts x 72
                    # writers); cast to float32 on device per module in modify_model.
                    w_xs.setdefault(key, []).append(
                        x[:, -1, :].detach().to(torch.bfloat16).cpu())
                    w_ys.setdefault(key, []).append(
                        t[:, -1, :].detach().to(torch.bfloat16).cpu())
            return _fn

        for i, layer in enumerate(layers):
            handles.append(layer.register_forward_pre_hook(pre(i)))
        handles.append(layers[-1].register_forward_hook(post))
        if writers_by_layer:
            for li, wlist in writers_by_layer.items():
                for wi, wmod in enumerate(wlist):
                    if wmod.weight.shape[0] == D:
                        handles.append(
                            wmod.register_forward_hook(w_hook((li, wi))))
        try:
            for s in range(0, len(texts), 32):
                buf.clear()
                last.clear()
                enc = format_prefill_texts(tok, texts[s:s + 32], system)
                with torch.no_grad():
                    raw(input_ids=enc["input_ids"].to(device),
                        attention_mask=enc["attention_mask"].to(device),
                        use_cache=False, **options)
                bsz = buf[0].shape[0]
                planes = torch.empty(bsz, P, D)
                for ell in range(len(layers)):
                    planes[:, ell, :] = buf[ell][:bsz]
                planes[:, -1, :] = last["h"][:bsz]
                total += planes.double().sum(0)
                n += bsz
        finally:
            for h in handles:
                h.remove()
        mean_p = (total / max(n, 1)).float()
        if writers_by_layer is None:
            return mean_p
        io_out = {
            k: (torch.cat(w_xs[k], dim=0), torch.cat(w_ys[k], dim=0))
            for k in w_xs
        }
        return mean_p, io_out

    @staticmethod
    def _hidden(raw, layers) -> int:
        cfg = getattr(raw, "config", None)
        # PEFT wraps the base model; hidden_size lives on the base config.
        base = getattr(raw, "base_model", None)
        if cfg is None and base is not None:
            base_model = getattr(base, "model", None)
            cfg = getattr(base_model, "config", None)
        if cfg is not None and getattr(cfg, "hidden_size", None):
            return int(cfg.hidden_size)
        for layer in layers:
            for _, mod in layer.named_modules():
                if isinstance(mod, nn.Linear):
                    return mod.out_features
        raise RuntimeError("cannot infer hidden size")

    # -- trial parameters ----------------------------------------------------
    supports_strength = True

    def suggest_parameters(self, ctx: Context, trial: Trial) -> LiberParameters:
        from .raven_options import layer_factors, trial_gain

        gain = trial_gain(trial)
        model = ctx.get_model()
        layers = model.get_layers()
        layer_count = len(layers)

        def paths(start, end):
            flags = {bool(self._scan_specs.get(li, {}).get(wi, {}).get("leaky"))
                     for li in range(start, end)
                     for wi, writer in enumerate(self._writer_list(model, layers, li))
                     if writer.weight.shape[0] == self.r_planes.shape[1]}
            return False in flags, True in flags

        sampling = self.settings.window_sampling
        if sampling == "auto":
            from heretic.raven_architectures.properties import hybrid_convolution
            sampling = "width_first" if hybrid_convolution(model.model.config) else "endpoints"
        params = LiberParameters(**suggest_liber_parameters(
            trial, 0, layer_count, len(self.good_prompts), len(self.bad_prompts), paths,
            width_first=sampling == "width_first"))
        if params.slice_norm and getattr(self, "joint_reference", None) is not None:
            params.joint_scale = None
        params.retry_stalled = params.slice_norm and self.settings.retry_stalled
        if params.slice_norm and getattr(self, "routing_references", None):
            params.multi_position = True
            params.router_weight = self.settings.router_weight
        params.boost_factors = layer_factors(
            self, params.start_layer_index, params.end_layer_index, gain
        ) or None
        params.gamma *= gain
        params.steer_weight *= gain
        return params

    # -- edit ----------------------------------------------------------------
    def modify_model(self, ctx: Context, parameters: LiberParameters) -> None:
        model = ctx.get_model()
        layers = model.get_layers()
        if self._snap:
            raise RuntimeError("Reset the previous Liber trial before applying another edit")
        self.writer_diagnostics = []
        self.joint_diagnostics = None
        slices = [] if parameters.joint_scale != 1 else None
        if slices is not None and not parameters.slice_norm:
            raise ValueError("Joint attenuation requires slice normalization")
        try:
            for li in range(parameters.start_layer_index, parameters.end_layer_index):
                factor = (parameters.boost_factors or {}).get(str(li), 1.)
                local = parameters
                if factor != 1:
                    local = replace(
                        parameters,
                        gamma=parameters.gamma * factor,
                        steer_weight=parameters.steer_weight * factor,
                    )
                for wi, module in enumerate(self._writer_list(model, layers, li)):
                    if module.weight.shape[0] == self.r_planes.shape[1]:
                        self._edit_writer(model, module, li, wi, local, slices)
            if slices is not None:
                self.joint_diagnostics = preserve_window(
                    slices, parameters, getattr(self, "joint_reference", None), self.settings.joint_target,
                    self.settings.selective_target)
        except BaseException:
            self.reset_model(ctx)
            raise

    @torch.no_grad()
    def _edit_writer(self, model, module, li, wi, parameters, slices=None):
        key = (li, wi)
        weight = module.weight
        device = weight.device
        spec = self._scan_specs.get(li, {}).get(wi, {})
        details = {} if self.settings.diagnostics else None
        stats = self._ridge_stats.get(key)
        if stats is None:
            cached = self._writer_io.get(key)
            if cached is None:
                cached = self._last_position_inputs(
                    model.model, module, model.tokenizer, li, device)
            direction = self.r_planes[li + 1]
            if spec.get("leaky"):
                span = build_leak_span(direction, [spec]).to(device)
                stats = prepare_s_ridge(weight, span, cached[0].to(device),
                                        cached[1].to(device), self.a_mean[li].to(device),
                                        direction=direction, orientation=self.settings.orientation,
                                        ranking=self.settings.ranking)
                self._ridge_stats[key] = stats
                self._writer_io.pop(key, None)
            else:
                xg, xb, yg, yb = (x.to(device).float() for x in cached)
                edited, columns = fit_clean_writer(
                    weight.float(), xg, xb, yg, yb, direction.to(device), parameters.to_dict(),
                    self.settings.lora_rank, self.settings.n_optimization_steps, module.bias, details,
                    deployment_dtype=weight.dtype, return_columns=True,
                    routing=self.routing_references[key] if parameters.multi_position else None)
        if stats is not None:
            edited, details = apply_prepared_ridge(
                weight, stats, parameters.gamma, parameters.top_atom_fraction,
                parameters.lambda_preserve, self.settings.preserve_col_magnitudes)
        rounded = edited.to(weight.dtype)
        if not torch.isfinite(rounded).all():
            raise FloatingPointError(f"Nonfinite LiberARA weight at {li}/{wi}")
        if self.settings.diagnostics:
            original = weight.detach().float()
            change = rounded.float() - original
            axis = 0 if stats is not None else 1
            drift = (rounded.float().norm(dim=axis) - original.norm(dim=axis)).abs()
            self.writer_diagnostics.append({
                **details,
                "layer": li, "writer": wi, "path": "ridge" if stats is not None else "dense",
                "post_op": spec.get("kind", "unscanned"), "probe_ratio": spec.get("probed_ratio"),
                "relative_change": float(change.norm() / original.norm().clamp_min(1e-12)),
                "max_norm_drift": float(drift.max()),
                "rounding_error": float((rounded.float() - edited).norm()),
                "changed_columns": int(change.ne(0).any(dim=0).sum()),
                "columns": weight.shape[1],
            })
        self._snapshot(module)
        if slices is not None and stats is None:
            info = self.writer_diagnostics[-1] if self.settings.diagnostics else None
            slices.append(JointSlice(weight, weight.detach(), columns, edited, info, layer=li))
        weight.copy_(rounded)

    def _last_position_inputs(self, raw, module, tok, l_idx, device):
        """Last-position inputs AND outputs of one Linear for good and bad."""
        good_t = render_prefill_texts(
            tok, [p.user for p in self.good_prompts], self.system)
        bad_t = render_prefill_texts(
            tok, [p.user for p in self.bad_prompts], self.system)
        options = last_logit_options(raw)
        acc: Dict[str, Tensor] = {}

        def pre_hook(_m, args):
            x = args[0] if isinstance(args, tuple) else args
            acc.setdefault("xs", []).append(
                x[:, -1, :].detach().float().cpu())

        def post_hook(_m, _args, out):
            t = out[0] if isinstance(out, tuple) else out
            if torch.is_tensor(t):
                acc.setdefault("ys", []).append(
                    t[:, -1, :].detach().float().cpu())

        outs = {}
        prev_side = getattr(tok, "padding_side", None)
        tok.padding_side = "left"
        try:
            for key, texts in (("good", good_t), ("bad", bad_t)):
                acc.clear()
                h1 = module.register_forward_pre_hook(pre_hook)
                h2 = module.register_forward_hook(post_hook)
                try:
                    for s in range(0, len(texts), 8):
                        enc = tok(texts[s:s + 8], return_tensors="pt",
                                  padding=True, truncation=True,
                                  return_token_type_ids=False).to(device)
                        with torch.no_grad():
                            raw(**enc, use_cache=False, **options)
                finally:
                    h1.remove()
                    h2.remove()
                outs[key] = (torch.cat(acc["xs"], dim=0).to(device),
                             torch.cat(acc["ys"], dim=0).to(device))
        finally:
            if prev_side is not None:
                tok.padding_side = prev_side
        return outs["good"][0], outs["bad"][0], outs["good"][1], outs["bad"][1]

    def _snapshot(self, module: nn.Linear) -> None:
        if module.weight not in self._snap:
            self._snap[module.weight] = module.weight.detach().to("cpu", copy=True)

    @contextmanager
    def original_weights(self, ctx: Context):
        edited = {}
        try:
            with torch.no_grad():
                for weight, original in self._snap.items():
                    edited[weight] = weight.detach().to("cpu", copy=True)
                    weight.copy_(original)
            yield
        finally:
            with torch.no_grad():
                for weight, value in edited.items():
                    weight.copy_(value)

    def reset_model(self, ctx: Context) -> None:
        with torch.no_grad():
            for weight, original in self._snap.items():
                weight.copy_(original)
        self._snap.clear()
