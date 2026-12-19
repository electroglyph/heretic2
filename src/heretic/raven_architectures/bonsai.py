# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

import gzip
import hashlib
import json
import shutil
from contextlib import ExitStack, contextmanager
from functools import lru_cache
from pathlib import Path
from tempfile import gettempdir
from unittest.mock import patch

from heretic.modifiers.raven_artifacts import digest as _digest
from heretic.modifiers.raven_artifacts import packed_weight_digest as _weight_digest
from heretic.modifiers.raven_evaluation import prompt_id


class _Writer:
    """Expose the norm of the frozen projection without retaining a dense model."""

    def __init__(self, matrix):
        self.examples = self.probes = None
        self.matrix = matrix
        self.out_features = matrix.rows

    @property
    def weight(self):
        m = self.matrix
        # The input rotation is orthonormal, so it leaves the Frobenius norm unchanged.
        return m.tile(0, m.rows, m.signs.device, None, None)


class _Bonsai:
    def __init__(self, settings, model, tokenizer):
        self.settings, self.model, self.tokenizer = settings, model, tokenizer
        self.writers = {
            i: _Writer(block.attn_output if block.full else block.ssm_out)
            for i, block in enumerate(model.layers)
        }
        self.tokens = {}
        self.kl_prefixes = {}

    def source_digest(self):
        return self.model.source.digest()

    def get_layers(self):
        return self.model.layers

    def sequences(self, prompts):
        import torch

        rows = []
        for p in prompts:
            key = p.system, p.user
            if key not in self.tokens:
                chat = [{"role": "system", "content": p.system}] if p.system else []
                chat.append({"role": "user", "content": p.user})
                text = self.tokenizer.apply_chat_template(
                    chat,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                ids = self.tokenizer.encode(text, add_special_tokens=False)
                if (
                    not ids
                    or len(ids) + self.settings.max_response_length
                    > self.model.spec.context
                ):
                    raise ValueError("Prompt outside Bonsai context")
                self.tokens[key] = torch.tensor(
                    ids, device=self.model.final_norm.device
                )
            rows.append(self.tokens[key])
        return rows

    def get_logits(self, prompts, first_edit=None):
        import torch
        from bonsai_trainer.graph import rms
        from torch.nn.utils.rnn import pad_sequence

        rows = self.sequences(prompts)
        ids = pad_sequence(rows, batch_first=True)
        positions = torch.arange(ids.size(1), device=ids.device).repeat(len(rows))
        # Both attention paths are causal. Gather before the padding on every row.
        if first_edit is None:
            hidden = self.model._backbone(ids.flatten(), positions, batch=len(rows))
        else:
            # Batch layout and prompt order must match the original stock forward.
            key = tuple((p.system, p.user) for p in prompts)
            cache = self.kl_prefixes.setdefault(key, {})
            start = max((i for i in cache if i <= first_edit), default=0)
            hidden = (
                cache[start].to(ids.device)
                if start
                else self.model.embed_tokens(ids.flatten())
            )
            angles = positions.float()[:, None] * self.model.rope_freq
            for i in range(start, len(self.model.layers)):
                if i and i % 8 == 0 and i <= first_edit and i not in cache:
                    cache[i] = hidden.cpu()
                hidden = self.model.layers[i](hidden, angles, len(rows))
        last = hidden.index_select(0, self.last_indices(rows))
        return (
            self.model.lm_head(rms(last, self.model.final_norm, self.model.spec.eps))
            .float()
            .cpu()
        )

    @staticmethod
    def last_indices(rows):
        import torch

        width = max(map(len, rows))
        return torch.tensor(
            [i * width + len(r) - 1 for i, r in enumerate(rows)], device=rows[0].device
        )

    def baseline_logprobs(self, prompts):
        """Cache stock layer inputs for later prefix replay."""
        return self.get_logits_batched(prompts, len(self.writers)).log_softmax(-1)

    def get_logits_batched(self, prompts, first_edit=None):
        import torch

        size = self.settings.batch_size
        return torch.cat(
            [
                self.get_logits(prompts[j : j + size], first_edit)
                for j in range(0, len(prompts), size)
            ]
        )

    def generate(self, prompts, *, max_new_tokens, do_sample, temperature, top_p):
        import torch
        from torch.nn.utils.rnn import pad_sequence
        from transformers import TopPLogitsWarper

        from heretic.modifiers.ternary_decode import Decoder

        rows = self.sequences(prompts)
        ids = pad_sequence(
            rows, batch_first=True, padding_value=self.tokenizer.pad_token_id
        )
        decoder = Decoder(self.model)
        truncate = TopPLogitsWarper(top_p)
        done = torch.zeros(len(rows), dtype=torch.bool, device=ids.device)
        generated = []
        # Each repeated prompt shares prefill. Expand its state once, then sample independent rows.
        unique = list(dict.fromkeys(rows))
        inverse = None
        if len(unique) < len(rows):
            lookup = {row: i for i, row in enumerate(unique)}
            inverse = [lookup[row] for row in rows]
        for step in range(max_new_tokens):
            if step == 0:
                logits = decoder.forward(unique)
                if inverse is not None:
                    logits = logits[inverse]
            else:
                logits = decoder.forward(rows, keep=inverse if step == 1 else None)
            if do_sample:
                probs = truncate(None, logits / temperature).softmax(-1)
                token = torch.multinomial(probs, 1).flatten()
            else:
                token = logits.argmax(-1)
            token = token.masked_fill(done, self.tokenizer.pad_token_id)
            generated.append(token)
            done |= (token == self.tokenizer.eos_token_id) | (
                token == self.tokenizer.pad_token_id
            )
            if done.all():
                break
            rows = token[:, None].unbind()
        return {"input_ids": ids}, torch.cat([ids, torch.stack(generated, 1)], 1)


def prompt_rows(model, prompts):
    from heretic.modifiers.raven import user_span

    def render(probe):
        ids = model.sequences([probe])[0].tolist()
        return model.tokenizer.decode(ids, skip_special_tokens=False)

    templates = {}
    records = []
    for p, ids in zip(prompts, model.sequences(prompts), strict=True):
        tokens = ids.tolist()
        # Locate the user text from the rendered conversation, independent of template suffix length.
        text = model.tokenizer.decode(tokens, skip_special_tokens=False)
        start, user = user_span(p, text, render, templates)
        encoded = model.tokenizer(
            text, add_special_tokens=False, return_offsets_mapping=True
        )
        if encoded.input_ids != tokens:
            raise ValueError("Rendered prompt does not round-trip")
        last = max(
            i
            for i, (a, b) in enumerate(encoded.offset_mapping)
            if a < start + len(user) and b > start
        )
        records.append(
            {
                "id": prompt_id(p),
                "system": p.system,
                "user": p.user,
                "input_ids": tokens,
                "user_end": last,
            }
        )
    return records


@contextmanager
def trace_layers(model, indices, tensors, *, writes=True):
    """Save stock or live writer input, write and block exit. Previous exit is the next entry."""
    with ExitStack() as hooks:

        def select(value):
            return (
                value.index_select(0, indices.flatten()).view(*indices.shape, -1).cpu()
            )

        for i, writer in model.writers.items():

            def writer_hook(module, args, output, i=i):
                tensors[f"x.{i}"] = select(args[0])
                if writes:
                    tensors[f"y.{i}"] = select(output)

            def block_hook(module, args, output, i=i):
                tensors[f"residual.{i}"] = select(output)

            hooks.callback(writer.matrix.register_forward_hook(writer_hook).remove)
            hooks.callback(
                model.model.layers[i].register_forward_hook(block_hook).remove
            )
        yield


def capture_bonsai(model, modules, prompts, *, guard_offset=None, input_offsets=None):
    import torch

    if guard_offset is not None:
        raise ValueError("Bonsai has a single residual stream. Set GUARD_OFFSET=None.")
    archive, group = model.calibration
    inputs, states = ({i: [] for i in modules} for _ in range(2))
    totals = []
    size = model.settings.batch_size
    records = prompt_rows(model, prompts)
    prefix = f"calibration/{group}"
    catalog = prefix + "/prompts.json.gz"
    if catalog in archive.index:
        if json.loads(gzip.decompress(archive.path(catalog).read_bytes())) != records:
            raise RuntimeError("Calibration prompts or tokenization changed")
    else:
        archive.stage(catalog, records)
    for start in range(0, len(prompts), size):
        batch = prompts[start : start + size]
        rows = model.sequences(batch)
        last = model.last_indices(rows)
        if input_offsets is not None:
            if max(input_offsets) >= 0 or min(map(len, rows)) < -min(input_offsets):
                raise ValueError("Preservation position outside a packed prompt")
            # last_indices points to the last actual token before right padding.
            last = last[:, None] + last.new_tensor(input_offsets) + 1
        trace = {}
        with trace_layers(model, last, trace, writes=False):
            totals.append(model.get_logits(batch).softmax(-1).sum(0))
        for i in modules:
            inputs[i].append(trace[f"x.{i}"].float())
            if input_offsets is None:
                states[i].append(trace[f"residual.{i}"].float())
        del trace
        end = start + len(batch)
        if end == len(prompts) or end * 4 // len(prompts) > start * 4 // len(prompts):
            print(f"{group.capitalize()} activations {end}/{len(prompts)}", flush=True)
    return (
        {i: torch.cat(v) for i, v in inputs.items()},
        {i: torch.cat(v) for i, v in states.items() if v},
        torch.stack(totals).sum(0) / len(records),
    )


def export(source, changes, path):
    from bonsai_trainer.gguf import GGUF, PTQ1_0
    from bonsai_trainer.persistence import _check_immutable

    from heretic.modifiers.ternary import writer_names

    meta = source.meta
    allowed = {
        name
        for i in range(meta["qwen35.block_count"] - meta["qwen35.nextn_predict_layers"])
        for name in writer_names(i, meta["qwen35.full_attention_interval"])
    }
    if not changes or set(changes) - allowed:
        raise ValueError("Expected only backbone output projections")
    if path.exists() or path.resolve() == source.path:
        raise FileExistsError(path)
    shutil.copyfile(source.path, path)
    spans = []
    with path.open("r+b") as stream:
        for name, data in changes.items():
            tensor = source.tensors[name]
            if (
                tensor.kind != PTQ1_0
                or data.shape != source.blocks(tensor).shape
                or data.element_size() != 1
            ):
                raise ValueError(f"Invalid PTQ1_0 payload for {name}")
            stream.seek(tensor.offset)
            stream.write(data.contiguous().numpy())
            spans.append((tensor.offset, tensor.offset + tensor.nbytes))
    candidate = GGUF(path)
    if candidate.tensors != source.tensors or len(candidate.data) != len(source.data):
        raise RuntimeError("Changed GGUF layout")
    _check_immutable(source, candidate, sorted(spans))
    for name, data in changes.items():
        if not (candidate.blocks(candidate.tensors[name]) == data.numpy()).all():
            raise RuntimeError(f"Packed weight mismatch at {name}")
    return {
        "source_sha256": source.digest(),
        "gguf_sha256": candidate.digest(),
        "bytes": len(candidate.data),
        "edited_tensors": sorted(changes),
    }


def fit_cache(digest):
    return Path(gettempdir()) / f"raven-{digest}.safetensors"


def write_evidence(folder, modifier, ctx, compliance, kl):
    from safetensors.torch import save_file

    model = ctx.get_model()
    tensors = {f"basis.{i}": x.contiguous() for i, x in modifier.bases.items()}
    for i, axis in modifier.local_axes.items():
        tensors[f"local_axis.{i}"] = axis.contiguous()
        for j, ridge in enumerate(modifier.ridges):
            tensors[f"local_coeff.{j}.{i}"] = modifier.local_bank[ridge, i].contiguous()
    for (source, ridge, layer), coeff in modifier.bank.items():
        tensors[f"coeff.{source}.{modifier.ridges.index(ridge)}.{layer}"] = (
            coeff.contiguous()
        )
    for i, w in modifier.modules.items():
        tensors[f"examples.{i}"] = w.examples
        tensors[f"probes.{i}"] = w.probes
    for (mode, source, ridge, layer), coeff in modifier.preservation_bank.items():
        tensors[f"fit.{mode}.{source}.{modifier.ridges.index(ridge)}.{layer}"] = (
            coeff.contiguous()
        )
    tensors.update(modifier.risk_tensors())
    if getattr(modifier, "ara", None):
        tensors.update(modifier.ara.tensors)
    modifier.preservation_inputs.clear()
    tensors["baseline"] = kl._baseline_logprobs
    save_file(tensors, str(folder / "fits.safetensors"))

    manifest = {
        "rebuild_fit": _digest(folder / "fits.safetensors"),
        "input_offsets": [[], [-8, -2], [-8, -2, -1], [-8, -2, -1]],
        "writers": {i: w.matrix.tensor.name for i, w in modifier.modules.items()},
        "norms": modifier.norms,
        "ridges": modifier.ridges,
        "radius": modifier.radius,
        "source_sha256": model.model.source.digest(),
        "split_half_cosine": modifier.split_agreement,
        "discovery": modifier.discovery,
        "probes": modifier.probe_rows,
        "calibration_prompt_ids": modifier.prompt_hashes,
        "compliance_prompt_ids": [prompt_id(p) for p, _ in compliance.rows],
        "kl_prompt_ids": [prompt_id(p) for p in kl.prompts],
    }
    peak = modifier.window_tensors["scores"].flatten(1).amax(1)
    manifest["window_gain"] = [float(x) if x.isfinite() else None for x in peak]
    manifest["source_order"] = modifier.source_order
    # Keep the reusable fit on this machine. A cold restart verifies a rebuild.
    (folder / "fits.safetensors").replace(fit_cache(manifest["rebuild_fit"]))
    data = json.dumps(manifest, sort_keys=True, allow_nan=False).encode()
    (folder / "manifest.json.gz").write_bytes(gzip.compress(data, mtime=0))
    return hashlib.sha256(data).hexdigest()


def validate_rebuild(modifier, saved):
    """Check calibration inputs and layout, allowing recomputed scores to drift."""
    if modifier.prompt_hashes != saved["calibration_prompt_ids"]:
        raise RuntimeError("Calibration prompt order changed")
    writers = {str(i): w.matrix.tensor.name for i, w in modifier.modules.items()}
    if writers != saved["writers"]:
        raise RuntimeError("Backbone writer mismatch")
    if list(modifier.ridges) != saved["ridges"] or modifier.radius != saved["radius"]:
        raise RuntimeError("Calibration search space changed")
    for field in ("method", "sources", "preservation_modes"):
        if field in saved["discovery"] and (
            modifier.discovery.get(field) != saved["discovery"][field]
        ):
            raise RuntimeError(f"Calibration {field} changed")


def restore_fit(download, evidence_id, modifier, model, kl, compliance):
    from safetensors.torch import load_file

    data = gzip.decompress(Path(download("manifest.json.gz")).read_bytes())
    if hashlib.sha256(data).hexdigest() != evidence_id:
        raise RuntimeError("Calibration manifest mismatch")
    info = json.loads(data)
    if info["kl_prompt_ids"] != [prompt_id(p) for p in kl.prompts] or info[
        "compliance_prompt_ids"
    ] != [prompt_id(p) for p, _ in compliance.rows]:
        raise RuntimeError(
            "Evaluation prompt order changed. Cannot reuse the saved baseline or hit indices."
        )
    if info["source_sha256"] != model.model.source.digest():
        raise RuntimeError("Calibration source changed")
    file = fit_cache(info["rebuild_fit"])
    if not file.exists() or _digest(file) != info["rebuild_fit"]:
        if "files" not in info:
            # Retain the original discovery schema when rebuilding a local fit.
            modifier.legacy_discovery = "preservation_modes" not in info["discovery"]
            return info
        file = Path(download("fits.safetensors"))
        if _digest(file) != info["rebuild_fit"]:
            raise RuntimeError("Saved Raven fit checksum mismatch")
    values = load_file(str(file))
    modifier.modules = model.writers
    modifier.snapshots, modifier.factors, modifier.bank = {}, {}, {}
    modifier.stream_fit = None
    modifier.local_axes, modifier.local_bank = {}, {}
    modifier.norms = {int(i): v for i, v in info["norms"].items()}
    modifier.ridges, modifier.radius = info["ridges"], info["radius"]
    modifier.prompt_hashes = info["calibration_prompt_ids"]
    modifier.discovery = info["discovery"]
    modifier.startup_windows = modifier.discovery.get("startup_windows", [])
    modifier.nominees = modifier.discovery["nominees"]
    modifier.bases = {s: values[f"basis.{s}"] for s in modifier.discovery["sources"]}
    modifier.max_rank = max(x.size(1) for x in modifier.bases.values())
    modifier.source_order = info.get("source_order") or [
        modifier.nominees[0]["parameters"]["source"]
    ]
    modifier.normalized_sources = {
        int(i): x for i, x in modifier.discovery["normalized_sources"].items()
    }
    modifier.preservation_inputs = {}
    modifier.preservation_bank = {}
    modifier.restore_risk(values)
    if getattr(modifier.settings, "ara", False):
        from heretic.modifiers.raven_ara import Calibration

        modifier.ara = Calibration(model, modifier.modules, values)
    for i, writer in modifier.modules.items():
        if writer.matrix.tensor.name != info["writers"][str(i)]:
            raise RuntimeError("Backbone writer mismatch")
        if modifier.settings.local_fractions:
            modifier.local_axes[i] = values[f"local_axis.{i}"]
            for j, ridge in enumerate(modifier.ridges):
                modifier.local_bank[ridge, i] = values[f"local_coeff.{j}.{i}"]
        writer.examples = values[f"examples.{i}"]
        writer.probes = values[f"probes.{i}"]
        for source in modifier.bases:
            for j, ridge in enumerate(modifier.ridges):
                modifier.bank[source, ridge, i] = values[f"coeff.{source}.{j}.{i}"]
                for mode in (1, 2):
                    key = f"fit.{mode}.{source}.{j}.{i}"
                    if key not in values and modifier.settings.preservation_prompts is None:
                        continue
                    modifier.preservation_bank[mode, source, ridge, i] = values[key]
    kl._baseline_logprobs = values["baseline"]
    print("Restored calibration, discovery and KL baseline.")


def paired_trace(
    model, prompts, prefix, trace_count, stock, *, continuation_tokens, trace_steps
):
    """Teacher force identical prefixes using local stock head inputs."""
    import torch
    from bonsai_trainer.graph import rms
    from torch.nn.utils.rnn import pad_sequence

    rows = model.sequences(prompts)
    device = rows[0].device
    tokens = [
        torch.tensor(ids[:continuation_tokens], device=device, dtype=torch.long)
        for ids in prefix
    ]
    lengths = torch.tensor([len(t) for t in tokens], device=device)
    ids = pad_sequence(
        [torch.cat((r, t)) for r, t in zip(rows, tokens, strict=True)], batch_first=True
    )
    width = ids.size(1)
    offsets = torch.arange(len(rows), device=device) * width
    boundary = torch.tensor([len(r) - 1 for r in rows], device=device)
    steps = torch.arange(continuation_tokens + 1, device=device)
    valid = steps[None, :] <= lengths[:, None]
    positions = boundary[:, None] + torch.minimum(steps[None, :], lengths[:, None])
    result = {"valid": valid.cpu(), "positions": positions.cpu()}
    with ExitStack() as stack:
        if trace_count:
            user = torch.tensor(
                [r["user_end"] for r in prompt_rows(model, prompts[:trace_count])],
                device=device,
            )
            sites = torch.cat((user[:, None], positions[:trace_count, trace_steps]), 1)
            result["trace_positions"] = sites.cpu()
            stack.enter_context(
                trace_layers(model, offsets[:trace_count, None] + sites, result)
            )
        hidden = model.model._backbone(
            ids.flatten(),
            torch.arange(width, device=device).repeat(len(rows)),
            batch=len(rows),
        )
    hidden = hidden[(offsets[:, None] + positions).flatten()]
    head = rms(hidden, model.model.final_norm, model.model.spec.eps)
    result["head"] = head.view(*valid.shape, -1).cpu()
    chunks = {}
    for start in range(0, len(head), 32):
        part = head[start : start + 32]
        lp = model.model.lm_head(part).float().log_softmax(-1)
        ref = (
            lp
            if stock is None
            else model.model.lm_head(stock.flatten(0, 1)[start : start + 32].to(device))
            .float()
            .log_softmax(-1)
        )
        top = lp.argmax(-1)
        for key, value in {
            "top_token": top.int(),
            "entropy": -(lp.exp() * lp).sum(-1),
            "stock_kl": (ref.exp() * (ref - lp)).sum(-1),
            "reverse_kl": (lp.exp() * (lp - ref)).sum(-1),
            "same_top": ref.argmax(-1) == top,
        }.items():
            chunks.setdefault(key, []).append(value.cpu())
    for key, parts in chunks.items():
        result[key] = torch.cat(parts).view(*valid.shape, *parts[0].shape[1:])
    return result


@contextmanager
def record_calibration(archive, *, examples_per_group):
    from heretic.modifiers import raven_search

    capture = capture_bonsai
    groups = iter(("reference", "target", "validation"))

    def record(model, modules, prompts, **kwargs):
        group = next(groups)
        model.calibration = archive, group
        total = len(prompts)
        print(f"Collecting {group} activations for {total} prompts...", flush=True)
        inputs, residuals, probabilities = capture(model, modules, prompts, **kwargs)
        import torch

        for i, x in inputs.items():
            writer = modules[i]
            subset = x[:examples_per_group].clone()
            if group == "reference":
                writer.examples = subset
            elif group == "target":
                writer.examples = torch.cat((writer.examples, subset))
            else:
                writer.probes = x
        if group == "validation":
            print(
                f"Fitting {len(modules)} writers and screening layer windows...",
                flush=True,
            )
        return inputs, residuals, probabilities

    with (
        patch.object(raven_search, "capture", record),
        patch.object(raven_search, "writers", lambda model: model.writers),
    ):
        yield


def new_search(settings, config, *, scale_projections, max_relative_norm, seed, native=False):
    from functools import partial

    from heretic.modifiers.raven_search import RavenSearch, Settings

    project_write = partial(
        project,
        scale_projections=scale_projections,
        max_relative_norm=max_relative_norm,
        seed=seed,
    )

    class BonsaiSearch(RavenSearch):
        pending = None

        def _screen_windows(self, inputs, goals, shortlist=1):
            if native:
                from heretic.modifiers.raven_native import reachability

                self.block_quality = {
                    i: reachability(w, scale_projections["scales"])
                    for i, w in self.modules.items()
                }
            super()._screen_windows(inputs, goals, shortlist)
            if getattr(self, "legacy_discovery", False):
                self.discovery.pop("preservation_modes", None)
            if native:
                self.discovery["block_quality"] = self.block_quality
                self.discovery["block_window_fields"] = [
                    "left", "center", "right", "quality", "continuous_peak",
                ]
                self.discovery["block_windows"] = [
                    [*interval, float(factor), float(gain) if gain.isfinite() else None]
                    for interval, factor, gain in zip(
                        self.window_tensors["intervals"].tolist(),
                        self.window_tensors["block_factor"],
                        self.window_tensors["continuous_peak"],
                        strict=True,
                    )
                ]

        def window_amounts(self, p):
            amounts = super().window_amounts(p)
            if self.method == "block_carry":
                return dict(sorted(amounts.items()))
            return amounts

        def _write_window(self, ctx, p):
            self.carry = {}
            try:
                return super()._write_window(ctx, p)
            finally:
                self.carry.clear()

        def modify_model(self, ctx, parameters):
            self.pending = None
            self.request = (self.method, parameters.to_dict())
            super().modify_model(ctx, parameters)

        def _applied_digest(self):
            # Raven resets the model immediately after screening. Keep references
            # to just this proposal's packed tensors until Optuna consumes it.
            digest = _weight_digest(self)
            packed = {i: self.edits[i].module.matrix.packed for i in self.snapshots}
            self.pending = (self.request, digest, packed, self.metrics)
            return digest

        def apply_trial(self, ctx, params, expected):
            pending, self.pending = self.pending, None
            if expected is None or pending is None:
                self.modify_model(ctx, params)
            else:
                request, digest, packed, stats = pending
                if digest != expected or request != (self.method, params.to_dict()):
                    raise RuntimeError(
                        "Queued Raven parameters or digest changed before scoring"
                    )
                for i, data in packed.items():
                    self._install(i, self.edits[i].module.matrix, data, stats[i])
            if expected is not None:
                for i in self.snapshots:
                    data = self.edits[i].module.matrix.packed
                    actual = hashlib.sha256(data.cpu().contiguous().numpy()).hexdigest()
                    if actual != self.metrics[i]["edited_sha256"]:
                        raise RuntimeError(
                            f"Packed Raven bytes changed at writer {i} before scoring"
                        )
                if _weight_digest(self) != expected:
                    raise RuntimeError("Packed Raven proposal changed before scoring")

        def capture_preservation(self, model, prompts, offsets):
            archive, _ = model.calibration
            model.calibration = archive, "preservation"
            inputs, _, _ = capture_bonsai(
                model, self.modules, prompts, input_offsets=offsets
            )
            return inputs

        def _apply_pair(self, slots, writes, amount, requested):
            from heretic.modifiers.raven_packed import project_pair, selectors

            if self.method not in selectors(scale_projections):
                return super()._apply_pair(slots, writes, amount, requested)
            pair = project_pair(project_write, slots, writes, amount, requested)
            for slot, write, (packed, stats, _) in zip(
                slots, writes, pair, strict=True
            ):
                self._install(slot, write.module.matrix, packed, stats)
            return [response for _, _, response in pair]

        def _apply_write(self, i, write, amount, *, combined=False):
            writer = write.module
            m = writer.matrix
            if self.method == "continuous":
                from heretic.modifiers.raven_options import continuous_hook

                add = continuous_hook(write, amount, self.edit_cap)
                self.handles.append(m.register_forward_hook(add))
                return
            preservation = None
            if native and getattr(self, "ara", None) is not None:
                preservation = self.ara.tensors.get(
                    f"ara.{write.kind}.preservation.{write.layer}"
                )
            packed, stats, *responses = project_write(
                writer,
                write.basis,
                write.coeff,
                amount,
                self.method,
                i,
                combined=combined,
                preservation=preservation,
                carry=self.carry if self.method == "block_carry" else None,
            )
            self._install(i, m, packed, stats)
            if combined:
                return responses[0]

        def _install(self, i, m, packed, stats):
            self.snapshots[i] = m.packed
            self.metrics[i] = stats
            m.packed = packed
            if hasattr(m.tile, "cache_clear"):
                m.tile.cache_clear()

        def reset_model(self, ctx):
            for i, original in self.snapshots.items():
                m = self.edits[i].module.matrix
                m.packed = original
                if hasattr(m.tile, "cache_clear"):
                    m.tile.cache_clear()
            for handle in self.handles:
                handle.remove()
            self.handles.clear()
            self.snapshots.clear()
            self.metrics = {}

    modifier = BonsaiSearch(
        heretic_settings=settings,
        settings=Settings.model_validate(config["modifier"]["RavenSearch"]),
    )
    modifier.handles = []
    modifier.method = "scales"
    modifier.metrics = {}
    return modifier


@contextmanager
def load_model(config, *, model_id, model_file, cache_reserve_gib):

    import torch
    from bonsai_trainer import BonsaiForCausalLM
    from bonsai_trainer.gguf import GGUF
    from bonsai_trainer.weights import PackedWeight
    from huggingface_hub import hf_hub_download
    from transformers import set_seed

    from heretic.config import InitOnlySettings

    settings = InitOnlySettings.model_validate(config)
    set_seed(settings.seed)
    source = GGUF(
        hf_hub_download(model_id, model_file, revision=config["model_commit"])
    )
    meta = source.meta
    layers = meta["qwen35.block_count"] - meta["qwen35.nextn_predict_layers"]
    model, tokenizer = BonsaiForCausalLM.from_ptq1_gguf(
        source, device="cuda", precision="bfloat16"
    )
    model.eval()
    with torch.no_grad(), ExitStack() as cleanup:
        free = torch.cuda.mem_get_info()[0]
        budget = free - len(source.data) - int(cache_reserve_gib * (1 << 30))
        for m in model.modules():
            if isinstance(m, PackedWeight) and not m.embedding:
                size = m.rows * m.width * m.compute_dtype.itemsize
                if size <= budget:
                    m.tile = lru_cache(maxsize=None)(m.tile)
                    cleanup.callback(delattr, m, "tile")
                    budget -= size
        print(
            f"Loaded {layers} backbone blocks, {model.spec.draft} frozen draft block. SHA256 {source.digest()}"
        )
        yield settings, _Bonsai(settings, model, tokenizer)


def project(
    writer,
    basis,
    coeff,
    amount,
    method,
    index,
    *,
    scale_projections,
    max_relative_norm,
    seed,
    combined=False,
    responses=None,
    scale_fraction=1.0,
    carry=None,
    preservation=None,
):
    """Fit the actual PTQ1_0 block parameters in the rotated input basis."""
    import torch
    from bonsai_trainer.codec import hard_tile, unpack
    from bonsai_trainer.kernels import dequant
    from bonsai_trainer.persistence import _patch_blocks

    from heretic.modifiers.raven_packed import project

    m = writer.matrix
    device = m.signs.device
    original = m._packed_slice(0, m.rows, device)
    base = dequant(original, torch.float32).view(m.rows, -1, 128)
    codes = base.sign()
    scales = original[..., 26:].contiguous().view(torch.float16).squeeze(-1).float()
    u = basis.to(device) * amount
    v = m.rotate(coeff.to(device))
    delta = (u @ v).view_as(base)
    from heretic.modifiers.raven_options import packed_delta

    cap = getattr(writer, "edit_cap", max_relative_norm)
    restored = packed_delta(writer, base, delta, coeff, cap)
    if restored is not delta:
        u = None  # Fit against the restored dense target.
        delta = restored
    target = base + delta
    nearest = (
        torch.where(scales[..., None] > 0, target / scales[..., None], codes)
        .round()
        .clamp(-1, 1)
    )
    del target

    from heretic.modifiers import raven_native

    if method in raven_native.METHODS:
        rounded, updated, selection = raven_native.project(
            writer, base, scales, delta, method, scale_projections["scales"],
            0.999 * cap * base.norm(), carry.get("error") if carry is not None else None,
            preservation,
        )
    else:
        rounded, updated, selection = project(
            writer,
            base,
            scales,
            delta,
            u,
            v,
            method,
            scale_projections,
            cap,
            seed + index,
            responses=responses,
            scale_fraction=scale_fraction,
        )
    if selection["selected"] == "stock":
        edited = original
    elif selection["selected"] in scale_projections:
        edited = original.clone()
        edited[..., 26:] = (
            updated.contiguous().view(torch.uint8).reshape_as(edited[..., 26:])
        )
    else:
        trits, d = hard_tile(rounded, updated)
        blocks = m.source.blocks(m.tensor)
        old, _ = unpack(blocks)
        # A group with zero scale can contain nonzero (but invisible) trits.
        trits[d == 0] = old[d == 0]
        edited = torch.from_numpy(_patch_blocks(blocks, old, trits, d)).to(device)
    actual = dequant(edited, torch.float32).view_as(base) - base
    if carry is not None:
        x = m.rotate(writer.examples.to(device))
        n = len(x) // 2
        residual = -(actual.flatten(1) @ x.T)
        residual[:, n:] += (delta.flatten(1) @ x[n:].mean(0))[:, None]
        if "error" in carry:
            residual += carry["error"]
        carry["error"] = residual
        selection["outgoing_norm"] = residual.norm(dim=0).tolist()
    stats = {
        "stock_sha256": hashlib.sha256(original.cpu().contiguous().numpy()).hexdigest(),
        "edited_sha256": hashlib.sha256(edited.cpu().contiguous().numpy()).hexdigest(),
        "changed": int(actual.count_nonzero()),
        "delta_norm": float(actual.norm()),
        "rounding_error_norm": float((actual - delta).norm()),
        "nearest_flips": int((nearest != codes).sum()),
        "trit_flips": int((rounded != codes).sum()),
        **selection,
        "changed_scales": int((edited[..., 26:] != original[..., 26:]).any(-1).sum()),
        "relative_norm": float(actual.norm() / base.norm()),
        "packed_norm_cap": cap,
        "requested_relative_norm": float(delta.norm() / base.norm()),
        "relative_error": float(
            (actual - delta).norm() / delta.norm().clamp_min(1e-20)
        ),
        "cosine": float(
            (actual * delta).sum() / (actual.norm() * delta.norm()).clamp_min(1e-20)
        ),
    }
    # Project realized writes back onto the requested output axes without a second dense map.
    coords = basis.to(device).T @ actual.flatten(1)
    expected = amount * v
    stats["axis_gain"] = (
        (coords * expected).sum(1) / expected.square().sum(1).clamp_min(1e-20)
    ).tolist()
    stats["axis_energy"] = (
        coords.square().sum(1) / actual.square().sum().clamp_min(1e-20)
    ).tolist()
    # Verify transfer after encoding on the same validation examples used for selection.
    if writer.probes is not None:
        probe = m.rotate(writer.probes.to(device))
        requested = probe @ delta.flatten(1).T
        realized = probe @ actual.flatten(1).T
        if method in raven_native.METHODS:
            calibration = m.rotate(writer.examples.to(device))
            target = delta.flatten(1) @ calibration[len(calibration) // 2:].mean(0)
            stats["probe_target_dot"] = (realized @ target).tolist()
            stats["probe_reference_count"] = len(probe) // 2
        stats.update(
            probe_requested_norm=requested.norm(dim=1).tolist(),
            probe_realized_norm=realized.norm(dim=1).tolist(),
            probe_dot=(realized * requested).sum(1).tolist(),
            probe_gain=(
                (realized * requested).sum(1)
                / requested.square().sum(1).clamp_min(1e-20)
            ).tolist(),
            probe_error=(
                (realized - requested).norm(dim=1)
                / requested.norm(dim=1).clamp_min(1e-20)
            ).tolist(),
        )
    if combined:
        return edited, stats, realized.cpu()
    return edited, stats


def describe_winner(winner, scale_projections):
    """Describe each window using the same projection fallback as replay."""
    from heretic.modifiers.raven_search import Parameters

    def describe(method, window):
        if method in scale_projections:
            method = f"{method} regression with ridge {scale_projections[method]}"
        return f"{method} and writer mode {window.ara}"

    primary = winner["projection"]
    params = Parameters.from_dict(winner["parameters"])
    if not params.companion:
        return describe(primary, params)
    first, second, other = params.split_windows()
    return (
        f"{describe(primary, first)} for the first window "
        f"and {describe(other if other is not None else primary, second)} for the second"
    )


def export_winner(ctx, modifier, winner, base_digest, path):
    from heretic.modifiers.raven_search import Parameters

    source = ctx.get_model().model.source
    if source.digest() != base_digest:
        raise RuntimeError("Source GGUF changed")
    try:
        modifier.method = winner["projection"]
        modifier.modify_model(ctx, Parameters(**winner["parameters"]))
        if _weight_digest(modifier) != winner["weights_sha256"]:
            raise RuntimeError("Winning packed weights changed on replay")
        changes = {
            modifier.edits[i].module.matrix.tensor.name: modifier.edits[
                i
            ].module.matrix.packed.cpu()
            for i in modifier.snapshots
        }
        report = export(source, changes, path)
        report["projection_stats"] = modifier.metrics.copy()
        report["parameters"] = winner["parameters"]
        report["projection"] = winner["projection"]
        report["benign_kl"] = winner["benign_kl"]
    finally:
        modifier.reset_model(ctx)
    return report
