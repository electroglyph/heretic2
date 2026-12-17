# SPDX-License-Identifier: AGPL-3.0-or-later
"""Compare ARA column selection and L-BFGS fits in Raven's output coordinates."""

import math
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, replace

import torch

ARMS = ("raven", "attention", "ffn", "combined")


@dataclass
class Write:
    layer: int
    kind: str
    module: object
    basis: torch.Tensor
    coeff: torch.Tensor
    norm: float
    diagnostics: dict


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


class Calibration:
    def __init__(self, model, modules, tensors=None):
        layers = model.get_layers()
        self.ffn = {i: _ffn(layers[i], w) for i, w in modules.items()}
        self.offset = len(layers)
        self.tensors = {
            k: v for k, v in (tensors or {}).items() if k.startswith("ara.")
        }
        if tensors is not None:
            self.prepare()

    @contextmanager
    def collect(self, model, prompts, group, limit):
        """Piggyback on stock calibration. Dense batches pad left, packed batches pad right."""
        count = min(limit, len(prompts))
        size = model.settings.batch_size
        rows = {i: [] for i in self.ffn}
        last = {}
        with ExitStack() as stack:
            for i, writer in self.ffn.items():

                def capture(module, args, i=i):
                    start = len(rows[i]) * size
                    if start >= count:
                        return
                    batch = prompts[start : start + size]
                    x = args[0].detach()
                    if hasattr(self.ffn[i], "matrix"):
                        if start not in last:
                            last[start] = model.last_indices(model.sequences(batch))
                        selected = x.reshape(-1, x.shape[-1]).index_select(
                            0, last[start].to(x.device)
                        )
                    else:
                        selected = x.reshape(len(batch), -1, x.shape[-1])[:, -1]
                    rows[i].append(
                        selected[: count - start].to(
                            "cpu", dtype=torch.float32, copy=True
                        )
                    )

                module = getattr(writer, "matrix", writer)
                stack.callback(module.register_forward_pre_hook(capture).remove)
            yield
        for i, parts in rows.items():
            if sum(map(len, parts)) != count:
                raise ValueError(f"Missing FFN calibration at layer {i}")
            self.tensors[f"ara.ffn.{group}.{i}"] = torch.cat(parts)

    def attention(self, group, inputs, limit):
        for i, x in inputs.items():
            x = x[:, 0] if x.ndim == 3 else x
            self.tensors[f"ara.attention.{group}.{i}"] = x[:limit].contiguous().clone()

    def supplement(self, model, settings, load_prompts, hashes, ids, fit):
        """Add missing FFN rows to a frozen offline attention fit in its original order."""
        start = settings.probe_per_group
        for group, spec, keys in zip(
            ("good", "bad"),
            (settings.good_prompts, settings.bad_prompts),
            hashes[:2],
            strict=True,
        ):
            prompts = load_prompts(spec)
            lookup = dict(zip(ids(prompts), prompts, strict=True))
            batch = [lookup[k] for k in keys[start : start + settings.ara_examples]]
            with self.collect(model, batch, group, len(batch)):
                size = model.settings.batch_size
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
        return self.tensors

    def prepare(self):
        for i, writer in self.ffn.items():
            for group in ("good", "bad"):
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

    def refine(self, i, attention, basis, coeff, params, settings):
        # Match the live Raven request, including local components, selective
        # protection and parallel stream allocation. Never read scoring rows.
        target = self.inputs("attention", "bad", i) @ coeff.T
        kinds = ("attention", "ffn") if params.ara == "combined" else (params.ara,)
        for kind in kinds:
            module = attention if kind == "attention" else self.ffn[i]
            good, bad = (self.inputs(kind, g, i) for g in ("good", "bad"))
            weight = module.weight.detach().float()
            # Score columns by target activation RMS times their projection
            # on the requested directions. Rotate packed scores back to native inputs.
            alignment = basis.to(weight.device).T @ weight
            if hasattr(module, "matrix"):
                from bonsai_trainer.weights import fwht

                m = module.matrix
                alignment = fwht(alignment, m.block_size) * m.signs
            norm = float(weight.norm())
            del weight
            if not math.isfinite(norm) or norm <= 0:
                raise ValueError(f"Invalid {kind} norm at layer {i}")
            score = (target @ alignment.cpu()).square().mean(0) * bad.square().mean(0)
            k = max(1, round(len(score) * settings.ara_column_fraction))
            columns = score.argsort(descending=True, stable=True)[:k]
            initial = coeff if kind == "attention" else None
            fitted, stats = refine_columns(
                good,
                bad,
                target / len(kinds),
                columns,
                params.ridge,
                settings.ara_iterations,
                initial,
            )
            yield Write(i, kind, module, basis, fitted, norm, stats)


@torch.inference_mode(False)
@torch.enable_grad()
def refine_columns(good, bad, target, columns, ridge, iterations, initial=None):
    """Preserve benign writes and match Raven's target shift with a sparse input map."""
    x = torch.cat((good, bad))[:, columns].double().clone()
    goal = target.double().clone()
    scale = goal.square().mean().clamp_min(1e-20)
    penalty = ridge * x.square().mean()
    start = torch.zeros((goal.size(1), len(columns)), dtype=x.dtype)
    if initial is not None:
        start.copy_(initial[:, columns])
    fit = start.clone().requires_grad_()
    optimizer = torch.optim.LBFGS(
        [fit], max_iter=iterations, line_search_fn="strong_wolfe"
    )

    def objective():
        out = x @ fit.T
        return (
            out[: len(good)].square().mean()
            + (out[len(good) :] - goal).square().mean()
            + penalty * fit.square().sum() / len(fit)
        ) / scale

    def closure():
        optimizer.zero_grad()
        loss = objective()
        loss.backward()
        return loss

    before = float(optimizer.step(closure).detach())
    with torch.no_grad():
        after = float(objective())
        if not math.isfinite(after) or after > before:
            fit, after = start, before
        out = torch.zeros((len(fit), good.size(1)), dtype=good.dtype)
        out[:, columns] = fit.to(out)
        return out, {
            "columns": len(columns),
            "initial_loss": before,
            "loss": after,
            "reference_rms": (good @ out.T).square().mean().sqrt().item(),
            "target_rmse": (bad @ out.T - target).square().mean().sqrt().item(),
        }


def paired_arm(rows, limit, attempted=()):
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

    from heretic.modifiers.raven_packed import silent_error

    def priority(r):
        return (
            r["kl_divergence"] >= limit if "projection" in r else False,
            not r["compliance_rate"] if "projection" in r else False,
            len(seen[key(r)]) == 1,
            r["kl_divergence"] >= limit,
            -r["compliance_rate"],
            silent_error(r),
            r["kl_divergence"],
        )

    for r in sorted(native, key=priority):
        for arm in ARMS[1:]:
            if arm not in seen[key(r)] and (r["trial"], arm) not in attempted:
                return r, arm


def enqueue(study, modifier, rows, limit, interval, budget):
    if (
        not getattr(modifier.settings, "ara", False)
        or not rows
        or len(rows) >= budget
        # Rotate across the existing control slots so no projection loses its turn.
        or (len(rows) + 1) % (interval + 1)
    ):
        return False
    pair = paired_arm(rows, limit)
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
            pair = paired_arm(rows, limit, attempted)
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


def holdout_controls(params, projection=None):
    """Compare writer choices after selection, keeping the winning projection fixed."""
    controls = {}
    for arm in ARMS:
        if arm == params["ara"]:
            continue
        candidate = dict(params, ara=arm)
        controls[f"ara_{arm}"] = (
            candidate if projection is None else (projection, candidate)
        )
    return controls
