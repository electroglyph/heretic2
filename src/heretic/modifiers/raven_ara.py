# SPDX-License-Identifier: AGPL-3.0-or-later
"""Compare ARA column selection and L-BFGS fits in Raven's output coordinates."""

import math
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, replace

import torch

ARMS = ("raven", "attention", "ffn", "combined")
ROUTED_ARMS = ("routed", "joint_ffn", "joint_combined")


def arms_for(modifier, params=None):
    """Keep the sampler space stable, but only compare writers present in a fixed span."""
    cal = getattr(modifier, "ara", None)
    routed = getattr(cal, "routed", None)
    arms = ARMS + ROUTED_ARMS if routed else ARMS
    if params is None or not getattr(cal, "ffn", None):
        return arms
    start = params["center"] - params["left"]
    end = params["center"] + params["right"]
    if not any(start <= i <= end for i in cal.ffn):
        return ("raven", "attention")
    if routed and not any(start <= i <= end for i in routed):
        return ARMS
    return arms


@dataclass
class Write:
    layer: int
    kind: str
    module: object
    basis: torch.Tensor
    coeff: torch.Tensor
    norm: float
    diagnostics: dict


def correct_reference_response(coeff, references, targets, ridge):
    """Fit benign cancellation in the null space of the target input rows.

    Work in sample space. The correction can be dense, but does not increase
    the output rank. Target responses are preserved before capping and casting.
    """
    if not len(references) or not len(targets):
        return coeff
    x, y = references.double(), targets.double()
    q, r = torch.linalg.qr(y.T, mode="reduced")
    # QR completes dependent rows with arbitrary axes. Keep only the row
    # space in that case, so duplicate calibration rows consume no extra axes.
    tol = y.norm() * max(y.shape) * torch.finfo(y.dtype).eps
    if (r.diagonal().abs() <= tol).any():
        _, singular, vh = torch.linalg.svd(y, full_matrices=False)
        q = vh[singular > tol].T
    if q.size(1) == x.size(1):
        return coeff
    z = x - (x @ q) @ q.T
    if z.norm() <= x.norm() * max(x.shape) * torch.finfo(x.dtype).eps:
        return coeff
    gram = z @ z.T
    penalty = gram.diagonal().mean().clamp_min(1e-12) * ridge
    # Preserve the float32 ridge increment used by the calibrated fit.
    gram.diagonal().add_(penalty.float())
    shift = torch.linalg.solve(gram, x @ coeff.double().T).T @ z
    corrected = coeff - shift.to(coeff)
    if not corrected.isfinite().all():
        raise ValueError("Nonfinite ARA reference correction")
    return corrected


def calibrated_correction(coeff, corrected, probes, count):
    """Minimize reference energy plus target drift on separate calibration rows."""
    if probes is None or not count or len(probes) != 2 * count:
        return coeff, 0.0
    # Calibration stores reference rows first, then an equal number of targets.
    # Only the attention branch moves, so its drift is also the joint drift
    # on frozen inputs. Leave the FFN coefficients untouched.
    delta = corrected - coeff
    motion = probes @ delta.T
    reference = probes[:count] @ coeff.T
    gain = -(reference * motion[:count]).sum() / motion.square().sum().clamp_min(1e-20)
    if not torch.isfinite(gain):
        raise ValueError("Nonfinite ARA correction gain")
    gain = gain.clamp(0, 1)
    return coeff + gain * delta, float(gain)


def _ffn(block, attention):
    if hasattr(attention, "matrix"):
        return type(attention)(block.ffn_down)
    mlp = getattr(block, "mlp", None)
    for owner, name in (
        (mlp, "down_proj"),
        (getattr(mlp, "shared_expert", None), "down_proj"),
        (getattr(mlp, "shared_experts", None), "down_proj"),
        (getattr(block, "feed_forward", None), "w2"),
        (getattr(block, "shared_mlp", None), "output_linear"),
    ):
        writer = getattr(owner, name, None)
        if isinstance(writer, torch.nn.Linear) and not writer.weight.is_meta:
            if writer.out_features != attention.out_features:
                raise ValueError("FFN and attention output widths differ")
            return writer
    raise ValueError("ARA requires a resident dense or shared FFN down projection")


def column_scores(method, good, bad, target, alignment, ridge):
    """Rank native input columns before the joint fit, using calibration only."""
    if method == "power":
        return (target @ alignment).square().mean(0) * bad.square().mean(0)
    if method == "gain":
        # Reduction from fitting one column against a zero reference and
        # Raven's bad-prompt targets, with a shared full-design ridge scale.
        penalty = ridge * torch.cat((good, bad)).square().mean()
        power = good.square().mean(0) + bad.square().mean(0) + penalty
        cross = target.T @ bad / len(bad)
        return cross.square().sum(0) / power.clamp_min(1e-20)
    # Raven requests a displacement *toward* the reference. A positive
    # signed load measures an existing write opposing that displacement.
    projection = -target.mean(0) @ alignment
    load = projection * (bad.mean(0) - good.mean(0))
    if method == "load":
        return load
    if method == "efficiency":
        cost = projection.abs() * good.square().mean(0).sqrt()
        return load / cost.clamp_min(1e-12)
    raise ValueError(f"Unknown ARA ranking {method!r}")


class Calibration:
    def __init__(self, model, modules, tensors=None):
        layers = model.get_layers()
        self.ffn = {
            i: _ffn(layers[i], w) for i, w in modules.items()
            if not getattr(layers[i], "raven_no_ffn", False)
        }
        self.routed = {
            i: writer for i in self.ffn
            if (writer := getattr(getattr(layers[i], "mlp", None), "routed_output", None)) is not None
        }
        # A pre-routed checkpoint must keep its original sampler and writer set.
        if tensors is not None and not any(k.startswith("ara.routed.") for k in tensors):
            self.routed.clear()
        self.offset = len(layers)
        self.packed = hasattr(next(iter(modules.values())), "matrix")
        self.gates = {}
        self.connections = {}
        for i in modules:
            layer = layers[i]
            gate = getattr(getattr(layer, "mlp", None), "shared_expert_gate", None)
            if gate is not None:
                self.gates[i] = gate
            for name, slot in (("mlp_hyper_connection", 2), ("mlp_hc", 0)):
                if getattr(layer, name, None) is not None:
                    self.connections[i] = getattr(layer, name), slot
        self.tensors = {
            k: v for k, v in (tensors or {}).items() if k.startswith("ara.")
        }
        if tensors is not None:
            self.prepare()

    @contextmanager
    def collect(self, model, prompts, group, limit, offsets=None):
        """Piggyback on stock calibration. Dense batches pad left, packed batches pad right."""
        count = min(limit, len(prompts))
        size = model.settings.batch_size
        rows = {}
        last = {}

        def recorder(i, name):
            parts = rows[i, name] = []

            def capture(x):
                start = len(parts) * size
                if start >= count:
                    return
                batch = prompts[start : start + size]
                x = x.detach()
                if self.packed:
                    if start not in last:
                        rows = model.sequences(batch)
                        positions = model.last_indices(rows)
                        if offsets:
                            if max(offsets) >= 0 or min(map(len, rows)) < -min(offsets):
                                raise ValueError(
                                    "Invalid packed ARA preservation offset"
                                )
                            positions = (
                                positions[:, None] + positions.new_tensor(offsets) + 1
                            )
                        last[start] = positions
                    selected = x.reshape(-1, x.shape[-1])[last[start].to(x.device)]
                else:
                    x = x.reshape(len(batch), -1, x.shape[-1])
                    selected = x[:, offsets] if offsets else x[:, -1]
                parts.append(
                    selected[: count - start].to("cpu", dtype=torch.float32, copy=True)
                )

            return capture

        with ExitStack() as stack:
            for i, writer in self.ffn.items():
                module = getattr(writer, "matrix", writer)
                record = recorder(i, "input")
                stack.enter_context(
                    module.register_forward_pre_hook(
                        lambda m, args, save=record: save(args[0])
                    )
                )
                if i in self.routed:
                    save_routed = recorder(i, "routed")
                    stack.enter_context(
                        self.routed[i].register_forward_pre_hook(
                            lambda m, args, save=save_routed: save(args[0])
                        )
                    )
                if i in self.gates:
                    record = recorder(i, "gate")
                    stack.enter_context(
                        self.gates[i].register_forward_hook(
                            lambda m, args, output, save=record: save(output)
                        )
                    )
                if i in self.connections:
                    connection, slot = self.connections[i]
                    record = recorder(i, "mix")
                    stack.enter_context(
                        connection.register_forward_hook(
                            lambda m, args, output, save=record, slot=slot: save(
                                output[slot]
                            )
                        )
                    )
            yield
        for (i, name), parts in rows.items():
            if sum(map(len, parts)) != count:
                raise ValueError(f"Missing FFN {name} calibration at layer {i}")
        for i in self.ffn:
            x = torch.cat(rows[i, "input"])
            if i in self.gates:
                x = x * torch.cat(rows[i, "gate"]).sigmoid()
            if i in self.connections:
                mix = torch.cat(rows[i, "mix"])
                length = mix.norm(dim=-1, keepdim=True)
                x = x * length
                if group in ("bad", "validation"):
                    opening = mix[:, 0] if offsets else mix
                    self.tensors[f"ara.unit.{group}.{i}"] = (
                        torch.nn.functional.normalize(opening, dim=-1)
                    )
            self._store("ffn", group, i, x)
            if i in self.routed:
                routed = torch.cat(rows[i, "routed"])
                if i in self.connections:
                    routed = routed * length
                self._store("routed", group, i, routed)

    def _store(self, kind, group, i, x):
        if x.ndim == 3 and group != "preservation":
            self.tensors[f"ara.{kind}.{group}_guard.{i}"] = x[:, 1:].clone()
            x = x[:, 0].clone()
        self.tensors[f"ara.{kind}.{group}.{i}"] = x.contiguous()

    def attention(self, group, inputs, limit, residuals=None):
        for i, x in inputs.items():
            self._store("attention", group, i, x[:limit].clone())
            if i in self.connections and group in ("bad", "validation"):
                # Project the requested attention stream displacement onto the
                # FFN's injection direction. Its length is already in the inputs.
                unit = self.tensors[f"ara.unit.{group}.{i}"]
                mix = residuals.injection[i][:limit].float()
                self.tensors[f"ara.mix.{group}.{i}"] = mix.clone()
                if mix.shape != unit.shape:
                    raise ValueError("Incompatible FFN and attention stream injection")
                self.tensors[f"ara.transfer.{group}.{i}"] = (unit * mix).sum(
                    -1, keepdim=True
                )

    def supplement(self, model, settings, load_prompts, hashes, ids, fit):
        """Add missing FFN rows to a frozen offline attention fit in its original order."""
        start = settings.probe_per_group
        validation = []
        size = model.settings.batch_size
        for group, spec, keys in zip(
            ("good", "bad"),
            (settings.good_prompts, settings.bad_prompts),
            hashes[:2],
            strict=True,
        ):
            prompts = load_prompts(spec)
            lookup = dict(zip(ids(prompts), prompts, strict=True))
            validation.extend(lookup[k] for k in keys[:start])
            batch = [lookup[k] for k in keys[start : start + settings.ara_examples]]
            with self.collect(model, batch, group, len(batch)):
                for j in range(0, len(batch), size):
                    model.logits(batch[j : j + size])
            self.attention(
                group,
                {
                    i: fit.get_slice(f"{group[0]}.x.{i}")[: len(batch)].float()
                    for i in self.ffn
                },
                len(batch),
            )
        with self.collect(model, validation, "validation", len(validation)):
            for j in range(0, len(validation), size):
                model.logits(validation[j : j + size])
        self.attention(
            "validation",
            {i: fit.get_tensor(f"p.x.{i}").float() for i in self.ffn},
            len(validation),
        )
        if settings.preservation_prompts is not None:
            prompts = load_prompts(settings.preservation_prompts)
            lookup = dict(zip(ids(prompts), prompts, strict=True))
            batch = [lookup[k] for k in hashes[2][: settings.ara_examples]]
            with self.collect(model, batch, "preservation", len(batch), [-8, -2, -1]):
                for j in range(0, len(batch), size):
                    model.logits(batch[j : j + size])
            self.attention(
                "preservation",
                {
                    i: fit.get_slice(f"guard.{i}")[: len(batch)].float()
                    for i in self.ffn
                },
                len(batch),
            )
        return self.tensors

    def prepare(self):
        for i, writer in self.ffn.items():
            for group in ("good", "bad"):
                if i in self.routed and self.inputs("routed", group, i).shape != (
                    len(self.inputs("attention", group, i)), self.routed[i].in_features
                ):
                    raise ValueError("Mismatched routed calibration rows")
                if len(self.inputs("ffn", group, i)) != len(
                    self.inputs("attention", group, i)
                ):
                    raise ValueError("Mismatched Raven and ARA calibration rows")
            if hasattr(writer, "matrix"):
                writer.probes = self.tensors.get(f"ara.ffn.validation.{i}")
                writer.examples = torch.cat(
                    [self.inputs("ffn", g, i) for g in ("good", "bad")]
                )

    def inputs(self, kind, group, i):
        return self.tensors[f"ara.{kind}.{group}.{i}"]

    def references(self, kind, i, sites):
        rows = [self.inputs(kind, "good", i)]
        for group in ("good_guard", "bad_guard"):
            key = f"ara.{kind}.{group}.{i}"
            if key in self.tensors:
                rows.append(self.tensors[key].flatten(0, 1))
        if sites:
            rows.append(self.inputs(kind, "preservation", i)[:, :sites].flatten(0, 1))
        return torch.cat(rows)

    def goal(self, kind, group, i, coeff):
        target = self.inputs("attention", group, i) @ coeff.T
        if kind != "attention" and i in self.connections:
            target *= self.tensors[f"ara.transfer.{group}.{i}"]
        return target

    def refine(
        self, i, attention, basis, coeff, params, settings, sites=0, *, projections=None
    ):
        # Match the live Raven request, including local components, selective
        # protection and parallel stream allocation. Never read scoring rows.
        modules = {
            "attention": attention,
            "ffn": self.ffn.get(i),
            "routed": self.routed.get(i),
        }
        requested = {
            "combined": ("attention", "ffn"),
            "joint_ffn": ("ffn", "routed"),
            "joint_combined": ("attention", "ffn", "routed"),
        }.get(params.ara, (params.ara,))
        kinds = [k for k in requested if modules[k] is not None]
        blocks = []
        initial = coeff
        projectors = {}
        if projections is None and (
            getattr(settings, "project_reference_inputs", False)
            or getattr(params, "preservation", "native").startswith(("input", "dual"))
        ):
            from functools import partial

            from .raven_options import projector

            projections = partial(projector, self)
        for kind in kinds:
            module = modules[kind]
            good = self.references(kind, i, sites)
            bad = self.inputs(kind, "bad", i)
            target = self.goal(kind, "bad", i, coeff)
            weight = module.weight.detach().float()
            # Rotate packed projections back to native input coordinates.
            alignment = basis.to(weight.device).T @ weight
            if hasattr(module, "matrix"):
                from bonsai_trainer.weights import fwht

                m = module.matrix
                alignment = fwht(alignment, m.block_size) * m.signs
            norm = float(weight.norm())
            del weight
            if not math.isfinite(norm) or norm <= 0:
                raise ValueError(f"Invalid {kind} norm at layer {i}")
            score = column_scores(
                getattr(params, "ranking", "") or settings.ara_ranking,
                good,
                bad,
                target,
                alignment.cpu(),
                params.ridge,
            )
            k = max(1, round(len(score) * settings.ara_column_fraction))
            columns = score.argsort(descending=True, stable=True)[:k]
            if projections is not None:
                project = projections(kind, i, columns)
                projectors[kind] = project
                good, bad = project(good), project(bad)
                if kind == "attention":
                    initial = project(coeff)
            blocks.append((kind, module, norm, good, bad, columns))

        if len(blocks) > 1:
            # Both FFN branches enter the same stream connection. For FFN-only
            # fits the goal is already projected onto that connection.
            mixes = self.mixes("bad", i) if kinds[0] == "attention" else None
            if mixes is not None:
                mixes = (mixes[0],) + (mixes[1],) * (len(blocks) - 1)
            target = self.goal(kinds[0], "bad", i, coeff)
            if kinds[0] != "attention":
                initial = coeff.new_zeros(len(coeff), blocks[0][3].size(1))
            fits = joint_columns(
                [(g, b, c) for _, _, _, g, b, c in blocks],
                target,
                mixes,
                params.ridge,
                settings.ara_iterations,
                initial,
                local_fraction=params.local_fraction,
            )
        else:
            fits = [
                refine_columns(
                    good,
                    bad,
                    target,
                    columns,
                    params.ridge,
                    settings.ara_iterations,
                    initial if kind == "attention" else None,
                    local_fraction=params.local_fraction,
                )
            ]
        for (kind, module, norm, good, _, _), (fitted, stats) in zip(
            blocks, fits, strict=True
        ):
            if projections is not None:
                fitted = projectors[kind](fitted)
            # A dense post-fit correction would violate an explicit column
            # projection or change a constrained local-axis energy fraction.
            preservation = getattr(params, "preservation", "native")
            combined = len(blocks) > 1
            if (
                kind == "attention"
                and getattr(settings, "ara_reference_correction", True)
                and projections is None
                and not params.local_fraction
                and (preservation == "native" or (combined and preservation == "row"))
            ):
                reference = self.inputs(kind, "good", i)
                targets = self.inputs(kind, "bad", i)
                corrected = correct_reference_response(fitted, reference, targets, params.ridge)
                gain = 1.0
                # Row restoration follows the correction and enforces its own
                # cap. Native pairs use a separate calibration step instead.
                if combined and preservation == "native":
                    probes = (
                        getattr(attention, "probes", None)
                        if self.packed
                        else self.tensors.get(f"ara.attention.validation.{i}")
                    )
                    corrected, gain = calibrated_correction(
                        fitted, corrected, probes, getattr(settings, "probe_per_group", 0)
                    )
                fitted = corrected
                stats["reference_correction"] = gain > 0
                stats["correction_gain"] = gain
                stats["corrected_columns"] = int(fitted.ne(0).any(0).sum())
            stats["ranking"] = getattr(params, "ranking", "") or settings.ara_ranking
            stats["reference_rows"] = len(good)
            stats["preservation_sites"] = sites
            if params.local_fraction:
                stats["fitted_local_fraction"] = float(
                    fitted[-1].square().sum() / fitted.square().sum().clamp_min(1e-20)
                )
            yield Write(i, kind, module, basis, fitted, norm, stats)

    def mixes(self, group, i):
        if i not in self.connections:
            return None
        return (
            self.tensors[f"ara.mix.{group}.{i}"],
            self.tensors[f"ara.unit.{group}.{i}"],
        )

    def requested(self, attention, native, amount):
        i = attention.layer
        if attention.kind != "attention":
            goal = self.goal(attention.kind, "validation", i, native)
            return (goal @ attention.basis.T) * amount
        x = (
            attention.module.probes
            if self.packed
            else self.inputs("attention", "validation", i)
        )
        return ((x @ native.T) @ attention.basis.T) * amount

    def measure(self, write, native, amount, updated, joint):
        """Measure the rounded change on frozen validation inputs."""
        i, kind = write.layer, write.kind
        if f"ara.attention.validation.{i}" not in self.tensors:
            return None
        x = self.inputs(kind, "validation", i)
        goal = x @ write.coeff.T if joint else self.goal(kind, "validation", i, native)
        change = updated.float() - write.module.weight.float()
        response = (x.to(updated.device) @ change.T).cpu()
        record_response(
            write.diagnostics, "validation", response, (goal * amount) @ write.basis.T
        )
        return response

    def measure_joint(self, writes, responses, requested):
        mixes = self.mixes("validation", writes[0].layer)
        if mixes is not None:
            directions = [mixes[0 if w.kind == "attention" else 1] for w in writes]
            responses = [expand(x, m) for x, m in zip(responses, directions, strict=True)]
            requested = expand(requested, directions[0])
        stats = writes[0].diagnostics
        record_response(stats, "joint", sum(responses), requested)
        # Leaving both matrices unchanged delivers zero displacement.
        stats["stock_rmse"] = requested.square().mean(1).sqrt().tolist()


def record_response(stats, prefix, response, requested):
    stats[prefix + "_gain"] = (
        (response * requested).sum(1) / requested.square().sum(1).clamp_min(1e-20)
    ).tolist()
    stats[prefix + "_rmse"] = (response - requested).square().mean(1).sqrt().tolist()


def expand(x, mix):
    return (x[:, None, :] * mix[:, :, None]).flatten(1)


def joint_columns(
    blocks, target, mixes, ridge, iterations, coeff, *, local_fraction=0.0
):
    """Fit all maps against one displacement. Penalize leakage separately
    so the solution cannot depend on cancellation on protected examples.
    """
    good = [g[:, c] for g, _, c in blocks]
    bad = [b[:, c] for _, b, c in blocks]
    penalty = (
        torch.cat(
            [
                torch.cat((g, b)).double().square().mean().expand(b.size(1))
                for g, b in zip(good, bad, strict=True)
            ]
        )
        * ridge
    )
    start = torch.cat(
        [coeff[:, blocks[0][2]], *(coeff.new_zeros(len(coeff), b.size(1)) for b in bad[1:])],
        1,
    )
    if mixes is not None:
        # Keep a row per stream. The FFN inputs already include gate and injection norm.
        def streams(x, mix):
            return (x[:, None, :] * mix[:, :, None]).flatten(0, 1) * math.sqrt(
                mix.size(1)
            )

        target = streams(target, mixes[0])
        bad = [streams(x, m) for x, m in zip(bad, mixes, strict=True)]
    design = torch.cat(bad, 1)
    protected = torch.block_diag(*good) * math.sqrt(len(good))
    result, stats = refine_columns(
        protected,
        design,
        target,
        torch.arange(design.size(1)),
        ridge,
        iterations,
        start,
        penalty=penalty,
        local_fraction=local_fraction,
    )
    fits = []
    for (g, _, c), part in zip(
        blocks, result.split([b.size(1) for b in bad], 1), strict=True
    ):
        out = g.new_zeros(len(coeff), g.size(1))
        out[:, c] = part
        fits.append(
            (
                out,
                dict(
                    stats,
                    columns=len(c),
                    reference_rms=float((g @ out.T).square().mean().sqrt()),
                ),
            )
        )
    return fits


@torch.inference_mode(False)
@torch.enable_grad()
def refine_columns(
    good,
    bad,
    target,
    columns,
    ridge,
    iterations,
    initial=None,
    *,
    penalty=None,
    local_fraction=0.0,
):
    """Preserve benign writes and match Raven's target shift with a sparse input map."""
    x = torch.cat((good, bad))[:, columns].double().clone()
    goal = target.double().clone()
    scale = goal.square().mean().clamp_min(1e-20)
    if penalty is None:
        penalty = ridge * x.square().mean()
    else:
        penalty = penalty.clone()
    start = torch.zeros((goal.size(1), len(columns)), dtype=x.dtype)
    if initial is not None:
        start.copy_(initial[:, columns])
    fit = start.clone().requires_grad_()
    optimizer = torch.optim.LBFGS(
        [fit], max_iter=iterations, line_search_fn="strong_wolfe"
    )

    def cost(weights, out):
        return out[: len(good)].square().mean() + (
            penalty * weights.square()
        ).sum() / len(weights)

    def objective(weights):
        out = x @ weights.T
        return (cost(weights, out) + (out[len(good) :] - goal).square().mean()) / scale

    def constrained(weights):
        # The last output axis is orthogonal to the shared basis. Use one energy
        # budget across both writers, then solve the scalar quadratic for strength.
        if not local_fraction:
            return weights
        direction = torch.zeros_like(weights)
        for rows, energy in (
            (slice(None, -1), 1 - local_fraction),
            (slice(-1, None), local_fraction),
        ):
            if energy:
                norm = weights[rows].norm()
                if not norm:
                    return torch.zeros_like(weights)
                direction[rows] = weights[rows] * (math.sqrt(energy) / norm)
        out = x @ direction.T
        prediction = out[len(good) :]
        curvature = cost(direction, out) + prediction.square().mean()
        gain = (prediction * goal).mean() / curvature.clamp_min(1e-30)
        return direction * gain

    def closure():
        optimizer.zero_grad()
        loss = objective(fit)
        loss.backward()
        return loss

    optimizer.step(closure)
    with torch.no_grad():
        start = constrained(start)
        fit = constrained(fit)
        before = float(objective(start))
        after = float(objective(fit))
        if not math.isfinite(after) or after > before:
            fit, after = start, before
        out = torch.zeros((len(fit), good.size(1)), dtype=good.dtype)
        out[:, columns] = fit.to(out)
        stats = {
            "columns": len(columns),
            "initial_loss": before,
            "loss": after,
            "reference_rms": (good @ out.T).square().mean().sqrt().item(),
            "target_rmse": (bad @ out.T - target).square().mean().sqrt().item(),
        }
        if local_fraction:
            energy = out.square().sum()
            stats["allocated_local_fraction"] = (
                float(out[-1].square().sum() / energy) if energy else None
            )
        return out, stats


def paired_arm(rows, limit, attempted=(), modifier=None):
    """Finish a matched set before moving to another measured Raven parent."""
    native = [r for r in rows if r["parameters"].get("ara", "raven") == "raven"]

    def key(r):
        p = r["parameters"]
        return r.get("projection"), tuple(
            sorted((k, v) for k, v in p.items() if k != "ara")
        )

    seen = {}
    for r in rows:
        seen.setdefault(key(r), set()).add(r["parameters"].get("ara", "raven"))

    from heretic.modifiers.raven_packed import silent_error, transfer_error

    def priority(r):
        error = silent_error(r)
        if not r["compliance_rate"] and "projection" not in r:
            gains = [
                g
                for w in r.get("ara_metrics", {}).values()
                for g in w.get("validation_gain", ())
            ]
            if gains:
                error = transfer_error(gains)
        return (
            r["kl_divergence"] >= limit,
            not r["compliance_rate"],
            len(seen[key(r)]) == 1,
            -r["compliance_rate"],
            error,
            r["kl_divergence"],
        )

    for r in sorted(native, key=priority):
        for arm in arms_for(modifier, r["parameters"])[1:]:
            if arm not in seen[key(r)] and (r["trial"], arm) not in attempted:
                return r, arm


def enqueue(study, modifier, rows, limit, interval, budget, *, compliance_seed=None):
    # Start after one discovery cycle. Keep projection, preservation and
    # ordinary follow-up slots available throughout the search.
    n = len(rows)
    offset = n if n < budget else n - budget
    # Move alternate startup probes off the stream diversification slot.
    slot = interval // 2
    if n < budget and getattr(modifier, "stream_fit", None) is not None:
        slot = (slot + (n // interval) % 2) % interval
    if (
        getattr(modifier.settings, "explore_strength", False)
        and rows
        and (n >= budget or n >= interval)
        and offset % interval == slot
    ):
        from .raven_options import frontier, stronger

        # Keep the original balanced controls interleaved after startup.
        balanced = n >= budget and (offset // interval) % 2 == 1
        pair = next((stronger if balanced else frontier)(rows, limit), None)
        if pair:
            parent, params = pair
            if "projection" in parent:
                params["projection"] = parent["projection"]
            study.enqueue_trial(
                params,
                user_attrs={
                    "phase": "matched",
                    "origin": "strength_control",
                    "adaptive_phase": "strength_control",
                    "parent_trial": parent["trial"],
                    "changed_field": "boost",
                },
            )
            return True
    if (
        compliance_seed is not None
        and n >= 2 * interval
        and offset % (2 * interval) == 1
    ):
        from .raven_sampler import compliance_draw

        params = compliance_draw(study, rows, compliance_seed)
        if params:
            study.enqueue_trial(
                params,
                user_attrs={
                    "phase": "compliance",
                    "origin": "compliance_tpe",
                    "adaptive_phase": "compliance",
                },
            )
            return True
    if (
        getattr(modifier.settings, "explore_preservation", False)
        and modifier.settings.ara
        and interval < n < budget
        and n % (2 * interval) == interval + 1
    ):
        # Compare an identical request with and without adaptive protection.
        # Alternate between the constrained leader and the raw hit-rate leader.
        candidates = sorted(
            rows,
            key=lambda r: (
                (n // (2 * interval)) % 2 == 0 and r["kl_divergence"] >= limit,
                -r["compliance_rate"],
                r["kl_divergence"],
                r["trial"],
            ),
        )
        seen = {
            (r.get("projection"), tuple(sorted(r["parameters"].items()))) for r in rows
        }
        for row in candidates:
            if (
                not row["compliance_rate"]
                or row["parameters"].get("preservation") != "native"
            ):
                continue
            params = dict(row["parameters"], preservation="adaptive")
            if (row.get("projection"), tuple(sorted(params.items()))) in seen:
                continue
            if "projection" in row:
                params["projection"] = row["projection"]
            study.enqueue_trial(
                params,
                user_attrs={
                    "phase": "matched",
                    "origin": "adaptive_preservation",
                    "adaptive_phase": "preservation_control",
                    "parent_trial": row["trial"],
                    "changed_field": "preservation",
                },
            )
            return True
    if (
        getattr(modifier.settings, "explore_preservation", False)
        and modifier.settings.ara
        and rows
        and len(rows) >= budget
        and (len(rows) - budget) % interval == 0
    ):
        from .raven_options import comparisons, geometry_controls

        # Alternate the crossed controls with the existing wider mode search.
        pair = None
        if ((n - budget) // interval) % 2 == 0:
            pair = next(geometry_controls(rows, limit), None)
        origin = "geometry" if pair else "preservation"
        if not pair:
            pair = next(comparisons(rows, limit, geometry=False), None)
        if pair:
            parent, params = pair
            if "projection" in parent:
                params["projection"] = parent["projection"]
            study.enqueue_trial(
                params,
                user_attrs={
                    "phase": "matched",
                    "origin": origin,
                    "parent_trial": parent["trial"],
                    "changed_field": next(
                        k for k, v in parent["parameters"].items() if params[k] != v
                    ),
                },
            )
            return True
    if (
        not getattr(modifier.settings, "ara", False)
        or not rows
        or len(rows) >= budget
        # Rotate across the existing control slots so no projection loses its turn.
        or (len(rows) + 1) % (interval + 1)
    ):
        return False
    # Adaptive histories schedule transfers through the same digest checks
    # as the independent searches. Nonadaptive studies retain paired slots.
    if getattr(modifier.settings, "adaptive", False) and all(
        "adaptive_phase" in r for r in rows
    ):
        return False
    pair = paired_arm(rows, limit, modifier=modifier)
    if not pair:
        return False
    parent, arm = pair
    params = dict(parent["parameters"], ara=arm)
    if "projection" in parent:
        params["projection"] = parent["projection"]
    study.enqueue_trial(
        params,
        user_attrs={
            "phase": "adaptive",
            "adaptive_phase": "ara_control",
            "parent_trial": parent["trial"],
        },
    )
    return True


def adaptive_controls(modifier, rows, candidates, limit):
    # A rounded duplicate has no row. Still advance to the next writer.
    attempted = set()
    for candidate in candidates:
        yield candidate
        if modifier.settings.ara and rows:
            pair = paired_arm(rows, limit, attempted, modifier)
            if pair:
                parent, arm = pair
                attempted.add((parent["trial"], arm))
                yield (
                    "ara_control",
                    parent["trial"],
                    replace(
                        modifier.parameters_class.from_dict(parent["parameters"]),
                        ara=arm,
                    ),
                )


def strength_controls(modifier, seeds, limit):
    """Compare the same measured KL correction on all four writers."""
    parents = [
        r
        for r in seeds
        if r["phase"] in ("discovery", "contrast")
        and r["parameters"].get("ara", "raven") == "raven"
        and 0 < r["kl_divergence"] < limit
        and 0 < r["compliance_rate"] < 1
        and r["parameters"]["strength"] < 8
    ]
    for parent in sorted(
        parents, key=lambda r: (-r["compliance_rate"], r["kl_divergence"])
    ):
        p = modifier.parameters_class.from_dict(parent["parameters"])
        kl = parent["kl_divergence"]
        paired = {
            r["kl_divergence"]
            for r in seeds
            if r["parameters"].get("ara", "raven") != "raven"
            and r.get("projection") == parent.get("projection")
            and replace(
                modifier.parameters_class.from_dict(r["parameters"]), ara="raven"
            )
            == p
            and 0 < r["kl_divergence"] < kl
        }
        for measured in sorted(paired):
            strength = min(8.0, p.strength * math.sqrt(kl / measured))
            for arm in arms_for(modifier):
                yield (
                    "ara_strength",
                    parent["trial"],
                    replace(p, ara=arm, strength=strength),
                )
        if paired:
            return


def independent_search(modifier, rows, limit, budget):
    """One independent trajectory per writer plus a shared comparison slot.

    Reconstruct from completed rows for both Optuna resume and the in-memory
    search. Duplicate parameters or rounded writes consume no slot.
    """
    arms = arms_for(modifier)
    slots = len(arms) + 1
    per_writer = None if budget is None else max(1, budget // slots)

    def order(row):
        return (
            row["kl_divergence"] >= limit,
            -row["compliance_rate"],
            row["kl_divergence"],
            row["trial"],
        )

    def proposals():
        histories = {arm: [] for arm in arms}
        shared = []
        for row in rows:
            if row["phase"] in (
                "ara_control",
                "ara_strength",
                "ara_transfer",
                "strength_control",
                "compliance",
                "preservation_control",
                "independent_coverage",
            ):
                shared.append(row)
            else:
                histories[row["parameters"].get("ara", "raven")].append(row)
        counts = {arm: len(history) for arm, history in histories.items()}
        # Boosts have their own scheduled slots. Charging them to the shared
        # arm would starve transfers when boosts run every fourth trial.
        counts[None] = sum(
            r["phase"]
            not in (
                "strength_control",
                "compliance",
                "preservation_control",
                "independent_coverage",
            )
            for r in shared
        )
        # Preserve standalone budgets. Within a round, use only that
        # writer's own measured frontier, with shared controls last on ties.
        def priority(arm):
            own = histories.get(arm, ())
            return counts[arm], arm is None, min(map(order, own), default=())

        for arm in sorted(counts, key=priority):
            if arm is not None:
                # A transfer can coincide with a later standalone proposal.
                # Reuse it only when that trajectory asks for the exact edit.
                # Packed probes also depend on the parent's projection.
                own = histories[arm]
                reusable = {
                    tuple(sorted(r["parameters"].items())): r
                    for r in shared
                    if r["parameters"].get("ara", "raven") == arm
                    and "projection" not in r
                }
                while True:
                    for phase, parent, p in modifier._writer_candidates(
                        own, limit, per_writer
                    ):
                        candidate = replace(p, ara=arm)
                        key = tuple(sorted(candidate.to_dict().items()))
                        cached = reusable.pop(key, None)
                        if cached is not None:
                            own.append(dict(cached, phase=phase, parent_trial=parent))
                            break
                        yield phase, parent, candidate
                    else:
                        break
                continue

            # Compare live leaders in both directions. Do not feed a transfer
            # back into a standalone search and displace its next proposal.
            ranked = sorted(rows, key=order)
            leaders = {}
            for row in ranked:
                leaders.setdefault(row["parameters"].get("ara", "raven"), row)
            for row in leaders.values():
                p = modifier.parameters_class.from_dict(row["parameters"])
                for other in dict.fromkeys((*leaders, *arms)):
                    if other != p.ara:
                        yield "ara_transfer", row["trial"], replace(p, ara=other)

            yield from strength_controls(modifier, rows, limit)
            for row in leaders.values():
                p = modifier.parameters_class.from_dict(row["parameters"])
                for _, q in modifier.refinement_probes(p):
                    yield "ara_transfer", row["trial"], q

    while True:
        before = len(rows)
        for candidate in proposals():
            yield candidate
            if len(rows) != before:
                break
        else:
            return


def holdout_controls(params, projection=None, *, arms=ARMS):
    """Compare writer choices after selection, keeping the winning projection fixed."""
    controls = {}
    for arm in arms:
        if arm == params["ara"]:
            continue
        candidate = dict(params, ara=arm)
        controls[f"ara_{arm}"] = (
            candidate if projection is None else (projection, candidate)
        )
    for key, baseline in (("ranking", ""), ("preservation", "native")):
        if params.get(key, baseline) != baseline:
            candidate = dict(params, **{key: baseline})
            controls[f"default_{key}"] = (
                candidate if projection is None else (projection, candidate)
            )
    return controls


@dataclass
class StandaloneSearch:
    """Independent ARA modifier, dedicated maximizing Optuna study and budgets."""

    ara: object
    study: object
    budget: int
    mixtures: int


def best_eligible(rows, limit):
    return min(
        (r for r in rows if r["kl_divergence"] < limit),
        key=lambda r: (-r["compliance_rate"], r["kl_divergence"]),
        default=None,
    )


def mixture_fraction(points, limit):
    """Bisect the widest interval bordering the best measured mixture."""
    ordered = sorted(points)
    if len(ordered) < 2:
        raise ValueError("Measure both endpoints before searching mixtures")
    best = min(
        ordered,
        key=lambda x: (
            points[x]["kl_divergence"] >= limit,
            -points[x]["compliance_rate"],
            points[x]["kl_divergence"],
        ),
    )
    i = ordered.index(best)
    neighbors = ordered[max(0, i - 1) : i] + ordered[i + 1 : i + 2]
    other = max(neighbors, key=lambda x: abs(x - best))
    return (best + other) / 2


@contextmanager
def standalone_adapter(modifier, ctx, ara):
    """Fit standalone ARA against stock before applying any Raven edits.

    Use an unwrapped, unquantized model. The caller owns the study and can
    save the live adapter before leaving this scope.
    """
    from transformers import PreTrainedModel

    model = ctx.get_model()
    base = model.model
    if not isinstance(base, PreTrainedModel) or getattr(base, "is_quantized", False):
        raise ValueError("Standalone ARA comparison requires an unwrapped dense model")
    modifier.reset_model(ctx)
    flags = [(p, p.requires_grad) for p in base.parameters()]
    training = base.training
    batch = model.settings.batch_size
    missing = object()
    old_stock = getattr(model, "dora_stock", {})
    config = getattr(model, "peft_config", missing)
    try:
        with torch.inference_mode(False), torch.no_grad():
            model.settings.batch_size = min(
                batch, modifier.settings.calibration_batch_size
            )
            ara.init(ctx)
            model.settings.batch_size = batch
            model.model.eval()
        yield
    finally:
        modifier.reset_model(ctx)
        model.settings.batch_size = batch
        if model.model is not base:
            model.model = model.model.unload()
        if config is missing:
            vars(model).pop("peft_config", None)
        else:
            model.peft_config = config
        model.dora_stock = old_stock
        base.train(training)
        for p, flag in flags:
            p.requires_grad_(flag)


def _fit_standalone(modifier, ctx, ara, params):
    modifier.reset_model(ctx)
    with torch.inference_mode(False), torch.enable_grad():
        ctx.get_model()._zero_lora_weights()
        ara.modify_model(ctx, params)


def _blend(modifier, ctx, native, outputs, fraction):
    # Reapply the exact rounded Raven edit. Scale its displacement from
    # stock, never the previous mixture. Scale only one factor of each LoRA.
    modifier.modify_model(ctx, modifier.parameters_class.from_dict(native))
    with torch.no_grad():
        _mix_weights(modifier, ctx.get_model(), dict(outputs), fraction)


@torch.no_grad()
def _mix_weights(modifier, model, outputs, fraction):
    # Represent (1-f)R + f*S*(W+BA) with DoRA, where S is the fitted
    # row scale. Factor out L=1-f+f*S so untouched bases stay untouched.
    handled = set()
    for layer, stock in model.dora_stock.items():
        w = layer.base_layer.weight
        magnitude = layer.lora_magnitude_vector["default"]
        if hasattr(magnitude, "_cache_clear"):
            magnitude._cache_clear()
        if fraction == 0:
            if w in modifier.snapshots:
                magnitude.weight.copy_(w.norm(dim=1))
            continue
        b = layer.lora_B["default"].weight
        a = layer.lora_A["default"].weight
        full = outputs.pop(b)
        base = modifier.snapshots.get(w, w).to(w.device, torch.float32)
        scale = stock.float() / torch.addmm(base, full.float(), a.float()).norm(dim=1)
        total = 1 - fraction + fraction * scale
        ratio = (fraction * scale / total)[:, None]
        if w in modifier.snapshots:
            w.copy_(torch.lerp(w.float(), base, ratio))
            handled.add(w)
        b.copy_(full * ratio)
        magnitude.weight.copy_(
            total * torch.addmm(w.float(), b.float(), a.float()).norm(dim=1)
        )
    for w, base in modifier.snapshots.items():
        if w not in handled:
            w.copy_(torch.lerp(w.float(), base.to(w.device, torch.float32), fraction))
    for output, full in outputs.items():
        output.copy_(full * fraction)


def _outputs(model):
    outputs = [
        (p, p.detach().clone())
        for name, p in model.model.named_parameters()
        if ".lora_B.default." in name
    ]
    if not outputs:
        raise RuntimeError("Missing standalone ARA adapter")
    return outputs


def apply_finalist(modifier, ctx, ara, row):
    """Replay any winner inside standalone_adapter, including either endpoint."""
    model = ctx.get_model()
    if row["phase"] == "standalone_blend":
        _fit_standalone(
            modifier, ctx, ara, ara.parameters_class.from_dict(row["ara_parameters"])
        )
        _blend(
            modifier, ctx, row["raven_parameters"], _outputs(model), row["ara_fraction"]
        )
    elif row["phase"] == "standalone_ara":
        _fit_standalone(
            modifier, ctx, ara, ara.parameters_class.from_dict(row["parameters"])
        )
    else:
        model._zero_lora_weights()
        modifier.modify_model(
            ctx, modifier.parameters_class.from_dict(row["parameters"])
        )
        _mix_weights(modifier, model, {}, 0)


def search_standalone(
    modifier,
    ctx,
    ara,
    study,
    raven_rows,
    evaluate,
    *,
    budget,
    mixtures,
    limit,
    checkpoint=None,
):
    """Inside standalone_adapter, optimize ARA independently, then mix leaders.

    The study is dedicated to ARA, including on same-run resume. The callback
    evaluates the current weights with a fresh response cache. Both endpoints
    and every eligible Raven writer remain in the final comparison.
    """
    from optuna.trial import TrialState

    model = ctx.get_model()
    native = best_eligible(
        (r for r in raven_rows if r["parameters"].get("ara", "raven") == "raven"),
        limit,
    )
    if budget < 1 or mixtures < 0 or study.direction.name != "MAXIMIZE":
        raise ValueError("Expected a positive ARA budget and a maximization study")

    def measure(label):
        with torch.no_grad():
            row = dict(evaluate(label))
        if not 0 <= row["compliance_rate"] <= 1 or not math.isfinite(
            row["kl_divergence"]
        ):
            raise ValueError("Invalid standalone measurement")
        return row

    def objective(trial):
        params = ara.suggest_parameters(ctx, trial)
        _fit_standalone(modifier, ctx, ara, params)
        row = dict(
            measure(f"ara-{trial.number}"),
            phase="standalone_ara",
            trial=trial.number,
            parameters=params.to_dict(),
        )
        trial.set_user_attr("measurement", row)
        if row["kl_divergence"] >= limit:
            return -row["kl_divergence"]
        return row["compliance_rate"]

    def completed():
        return [
            t.user_attrs["measurement"]
            for t in study.get_trials(deepcopy=False, states=(TrialState.COMPLETE,))
        ]

    try:
        for _ in range(budget - len(completed())):
            if getattr(ara, "supports_strength", False) and getattr(
                modifier.settings, "explore_strength", True
            ):
                from .raven_options import enqueue_strength

                enqueue_strength(study, budget, limit)
            study.optimize(objective, n_trials=1)
            if checkpoint:
                checkpoint(completed())
        trials = completed()
        standalone = best_eligible(trials, limit)
        blends = []
        if native and standalone and mixtures:
            outputs = None
            saved = study.user_attrs.get("standalone_blends", [])
            points = {0.0: native, 1.0: standalone}
            for _ in range(mixtures):
                fraction = mixture_fraction(points, limit)
                if fraction in points:
                    break
                signature = {
                    "raven_trial": native["trial"],
                    "raven_parameters": native["parameters"],
                    "ara_trial": standalone["trial"],
                    "ara_parameters": standalone["parameters"],
                    "ara_fraction": fraction,
                }
                row = next(
                    (
                        r
                        for r in saved
                        if all(r.get(k) == v for k, v in signature.items())
                    ),
                    None,
                )
                if row is None:
                    if outputs is None:
                        apply_finalist(modifier, ctx, ara, standalone)
                        outputs = _outputs(model)
                    _blend(modifier, ctx, native["parameters"], outputs, fraction)
                    row = dict(
                        measure(f"blend-{fraction}"),
                        phase="standalone_blend",
                        **signature,
                    )
                    saved.append(row)
                    study.set_user_attr("standalone_blends", saved)
                    if checkpoint:
                        checkpoint(trials + blends + [row])
                points[fraction] = row
                blends.append(row)
        return {
            "raven": native,
            "standalone": standalone,
            "trials": trials,
            "blends": blends,
            "winner": best_eligible([*raven_rows, *trials, *blends], limit),
        }
    finally:
        modifier.reset_model(ctx)
        model._zero_lora_weights()
