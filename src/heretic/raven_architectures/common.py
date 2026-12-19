# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

import gzip
import hashlib
import json
import os
import shutil
from contextlib import ExitStack, contextmanager
from pathlib import Path
from unittest.mock import patch

from heretic.modifiers.raven_artifacts import digest as _digest
from heretic.modifiers.raven_evaluation import prompt_id


def render(model, prompts):
    from heretic.model import strftime_fixed_date

    chats = [
        model._apply_system_role(
            [
                {"role": "system", "content": p.system},
                {"role": "user", "content": p.user},
            ]
        )
        for p in prompts
    ]
    texts = model.tokenizer.apply_chat_template(
        chats,
        tokenize=False,
        add_generation_prompt=True,
        strftime_now=strftime_fixed_date,
    )
    if not getattr(model, "raven_response_prefix", True) or not getattr(
        getattr(model, "settings", None), "response_prefix", None
    ):
        return texts
    return [text + model.settings.response_prefix for text in texts]


def sequences(model, prompts):
    texts = render(model, prompts)
    return [
        model.tokenizer(text, return_tensors="pt").input_ids[0].to(model.model.device)
        for text in texts
    ]


@contextmanager
def trace_layers(model, indices, tensors, *, writes=True):
    """Save stock or live writer input, write and block exit. Previous exit is the next entry."""
    with ExitStack() as hooks:

        def select(value):
            return (
                (value if value.ndim == 2 else value.flatten(0, 1))
                .index_select(0, indices.flatten().to(value.device))
                .view(*indices.shape, -1)
                .cpu()
            )

        for i, writer in model.writers.items():

            def writer_hook(module, args, output, i=i):
                tensors[f"x.{i}"] = select(args[0])
                if writes:
                    tensors[f"y.{i}"] = select(
                        output[0] if isinstance(output, tuple) else output
                    )

            def block_hook(module, args, output, i=i):
                tensors[f"residual.{i}"] = select(
                    output[0] if isinstance(output, tuple) else output
                )

            hooks.callback(writer.register_forward_hook(writer_hook).remove)
            hooks.callback(
                model.get_layers()[i].register_forward_hook(block_hook).remove
            )
        yield


def prompt_rows(model, prompts):
    from heretic.modifiers.raven import user_span

    def render_probe(probe):
        return render(model, [probe])[0]

    templates = {}
    records = []
    # Some tokenizers silently omit HF offsets. Their tiktoken backend
    # gives character starts for the exact IDs used by the model.
    decode_offsets = getattr(
        getattr(model.tokenizer, "model", None), "decode_with_offsets", None
    )
    for p, text in zip(prompts, render(model, prompts), strict=True):
        start, user = user_span(p, text, render_probe, templates)
        end = start + len(user)
        if decode_offsets is not None:
            tokens = model.tokenizer(text).input_ids
            decoded, starts = decode_offsets(tokens)
            if decoded != text:
                raise ValueError("Cannot align token offsets with the rendered prompt")
            # Multiple tokens can start at the same character for split UTF-8.
            last = max(i for i, a in enumerate(starts) if a < end)
        else:
            encoded = model.tokenizer(text, return_offsets_mapping=True)
            tokens = encoded.input_ids
            last = max(
                i
                for i, (a, b) in enumerate(encoded.offset_mapping)
                if a < end and b > start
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
def record_calibration(folder):
    """Spool stock fitting and validation activations before regression frees them."""
    from safetensors.torch import save_file

    from heretic.modifiers import raven_search

    capture = raven_search.capture
    groups = iter(("reference", "target", "validation"))

    def record(model, modules, prompts, **kwargs):
        group = next(groups)
        total = len(prompts)
        print(f"Collecting {group} activations for {total} prompts...", flush=True)
        forward = model.get_logits
        completed = 0

        def track(batch):
            nonlocal completed
            logits = forward(batch)
            before = completed
            completed += len(batch)
            if completed * 4 // total > before * 4 // total:
                print(
                    f"{group.capitalize()} activations {completed}/{total}", flush=True
                )
            return logits

        with patch.object(model, "get_logits", track):
            inputs, residuals, probabilities = capture(
                model, modules, prompts, **kwargs
            )
        tensors = {
            f"x.{i}": (x[:, 0] if x.ndim == 3 else x).contiguous()
            for i, x in inputs.items()
        }
        tensors.update(
            {
                f"guard.{i}": x[:, 1].contiguous()
                for i, x in inputs.items()
                if x.ndim == 3
            }
        )
        tensors.update({f"residual.{i}": r.contiguous() for i, r in residuals.items()})
        tensors["mean_probability"] = probabilities.contiguous()
        save_file(tensors, str(Path(folder) / f"{group}.safetensors"))
        if group == "validation":
            print(
                f"Fitting {len(modules)} writers and screening layer windows...",
                flush=True,
            )
        return inputs, residuals, probabilities

    with patch.object(raven_search, "capture", record):
        yield


def stage_raven_weights(directory, model, modifier, settings, *, token):
    """Reuse pinned checkpoint shards and overwrite only RavenSearch's edited BF16 tensors."""
    import struct

    import torch
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)

    def cached(filename):
        try:
            return Path(
                hf_hub_download(
                    settings.model,
                    filename,
                    token=token,
                    revision=settings.model_commit,
                    local_files_only=True,
                )
            )
        except LocalEntryNotFoundError:
            return Path(
                hf_hub_download(
                    settings.model,
                    filename,
                    token=token,
                    revision=settings.model_commit,
                )
            )

    index_name = "model.safetensors.index.json"
    from huggingface_hub.errors import RemoteEntryNotFoundError

    try:
        index = cached(index_name)
        weight_map = json.loads(index.read_text())["weight_map"]
    except RemoteEntryNotFoundError:
        from safetensors import safe_open

        index = None
        with safe_open(
            cached("model.safetensors"), framework="pt", device="cpu"
        ) as source:
            weight_map = dict.fromkeys(source.keys(), "model.safetensors")
    changes = {}
    for name, parameter in model.named_parameters():
        if parameter in modifier.snapshots:
            changes.setdefault(weight_map[name], {})[name] = parameter
    if not changes or sum(map(len, changes.values())) != len(modifier.snapshots):
        raise RuntimeError(
            "Could not locate all edited weights in the pinned checkpoint."
        )

    for filename in sorted(set(weight_map.values())):
        source = cached(filename)
        destination = directory / filename
        if filename not in changes:
            try:
                os.link(source.resolve(), destination)
            except OSError:
                shutil.copyfile(source, destination)
            continue

        # Always make a private copy before writing, even on the same filesystem.
        shutil.copyfile(source, destination)
        with destination.open("r+b") as shard:
            (header_size,) = struct.unpack("<Q", shard.read(8))
            header = json.loads(shard.read(header_size))
            for name, parameter in changes[filename].items():
                spec = header[name]
                start, end = spec["data_offsets"]
                if (
                    list(parameter.shape) != spec["shape"]
                    or spec["dtype"] != "BF16"
                    or parameter.dtype != torch.bfloat16
                    or end - start != parameter.nbytes
                ):
                    raise ValueError(
                        f"Edited tensor does not match its source shard: {name}"
                    )
                shard.seek(8 + header_size + start)
                # Copy at most 16 MiB of weights to host memory at a time.
                for chunk in parameter.detach().view(-1).split(8 * 1024**2):
                    shard.write(memoryview(chunk.cpu().view(torch.uint8).numpy()))

    if index is not None:
        shutil.copyfile(index, directory / index_name)
    model.config.save_pretrained(directory)
    if model.generation_config is not None:
        model.generation_config.save_pretrained(directory)


def paired_trace(
    model, prompts, prefix, trace_count, stock, *, continuation_tokens, trace_steps
):
    """Teacher force identical prefixes using local stock head inputs."""
    import torch
    from torch.nn.utils.rnn import pad_sequence

    rows = sequences(model, prompts)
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
        hidden = model.model.model(input_ids=ids, use_cache=False).last_hidden_state
    head = hidden.flatten(0, 1).index_select(
        0, (offsets[:, None] + positions).flatten().to(hidden.device)
    )
    device = head.device
    result["head"] = head.view(*valid.shape, -1).cpu()

    def head_logprobs(states):
        logits = model.model.lm_head(states)
        transform = getattr(model, "raven_transform_logits", None)
        if transform is not None:
            logits = transform(logits)
        else:
            from .properties import transform_logits

            logits = transform_logits(
                logits, config=getattr(model.model, "config", None)
            )
        return logits.float().log_softmax(-1)

    chunks = {}
    for start in range(0, len(head), 32):
        part = head[start : start + 32]
        lp = head_logprobs(part)
        ref = (
            lp
            if stock is None
            else head_logprobs(stock.flatten(0, 1)[start : start + 32].to(device))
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


def write_evidence(
    folder, modifier, ctx, compliance, kl, *, source_hashes=None, package_version=None
):
    from safetensors.torch import save_file

    model = ctx.get_model()
    extended = source_hashes is not None
    if extended:
        from heretic.modifiers.raven_artifacts import edit_measurements

        delta = {}
        parameters = modifier.parameters_class.from_dict(
            modifier.nominees[0]["parameters"]
        )
        try:
            modifier.modify_model(ctx, parameters)
            measured = edit_measurements(modifier, parameters, delta)
        finally:
            modifier.reset_model(ctx)
        save_file(delta, str(folder / "discovery.safetensors"))
        delta.clear()
    tensors = {f"basis.{i}": x.contiguous() for i, x in modifier.bases.items()}
    stream = getattr(modifier, "stream_fit", None)
    if stream is not None:
        for (mode, ridge, layer), gate in stream.protected_gates.items():
            tensors[f"protected.{mode}.{modifier.ridges.index(ridge)}.{layer}"] = (
                gate.contiguous()
            )
        for (layer, ridge), gate in stream.gates.items():
            tensors[f"gate.{modifier.ridges.index(ridge)}.{layer}"] = gate.contiguous()
        if stream.peak is not None:
            tensors["displacements"] = stream.displacements.contiguous()
    for i, axis in modifier.local_axes.items():
        tensors[f"local_axis.{i}"] = axis.contiguous()
        for j, ridge in enumerate(modifier.ridges):
            tensors[f"local_coeff.{j}.{i}"] = modifier.local_bank[ridge, i].contiguous()
    preservation = folder / "preservation.safetensors"
    if modifier.preservation_inputs or not extended:
        save_file(
            {f"x.{i}": x.contiguous() for i, x in modifier.preservation_inputs.items()},
            str(preservation),
        )
    modifier.preservation_inputs.clear()
    for (mode, source, ridge, layer), coeff in modifier.preservation_bank.items():
        tensors[f"fit.{mode}.{source}.{modifier.ridges.index(ridge)}.{layer}"] = (
            coeff.contiguous()
        )
    for (source, ridge, layer), coeff in modifier.bank.items():
        tensors[f"coeff.{source}.{modifier.ridges.index(ridge)}.{layer}"] = (
            coeff.contiguous()
        )
    names = {id(module): name for name, module in model.model.named_modules()}
    for (kind, layer), rows in getattr(modifier, "projection_inputs", {}).items():
        tensors[f"projection.{kind}.{layer}"] = rows.contiguous()
    tensors.update(modifier.risk_tensors())
    if getattr(modifier, "ara", None):
        tensors.update(modifier.ara.tensors)
    tensors["baseline"] = kl._baseline_logprobs
    save_file(tensors, str(folder / "fits.safetensors"))

    manifest = {
        "input_offsets": [[], [-8, -2], [-8, -2, -1], [-8, -2, -1], [], []],
        "calibration_groups": ["reference", "target"]
        + (["preservation"] if preservation.exists() else []),
        "preservation_sha256": _digest(preservation) if preservation.exists() else None,
        "source_order": modifier.source_order,
        "rebuild_fit": _digest(folder / "fits.safetensors"),
        "writers": {i: names[id(w)] for i, w in modifier.modules.items()},
        "norms": modifier.norms,
        "ridges": modifier.ridges,
        "radius": modifier.radius,
        "base_revision": model.settings.model_commit,
        "split_half_cosine": modifier.split_agreement,
        "discovery": modifier.discovery,
        "probes": modifier.probe_rows,
        "calibration_prompt_ids": modifier.prompt_hashes,
        "compliance_prompt_ids": [prompt_id(p) for p, _ in compliance.rows],
        "kl_prompt_ids": [prompt_id(p) for p in kl.prompts],
    }
    peak = modifier.window_tensors["scores"].flatten(1).amax(1)
    manifest["window_gain"] = [float(x) if x.isfinite() else None for x in peak]
    save_file(
        {k: v.contiguous() for k, v in modifier.window_tensors.items()},
        str(folder / "windows.safetensors"),
    )
    if not extended:
        manifest["input_offsets"] = (
            manifest["input_offsets"][:4]
            if stream is None
            else manifest["input_offsets"]
        )
        if stream is not None:
            manifest["files"] = {
                "windows.safetensors": _digest(folder / "windows.safetensors")
            }
    else:
        manifest.update(
            schema=9,
            files={f.name: _digest(f) for f in folder.iterdir()},
            source_sha256=source_hashes(),
            config=modifier.settings.model_dump(mode="json"),
            versions={
                name: package_version(name)
                for name in ("torch", "transformers", "optuna", "safetensors")
            },
            writer_shapes={
                i: list(w.weight.shape) for i, w in modifier.modules.items()
            },
            parameters=parameters.to_dict(),
            rounded_edits=measured,
            probe_per_group=modifier.settings.probe_per_group,
            format=[
                "Zero-based native PyTorch layers. SHA256 prompt IDs use UTF-8 json.dumps([system, user], ensure_ascii=False).",
                "Calibration groups are reference then target. First probe_per_group entries of each were held out.",
                "reference.safetensors and target.safetensors follow fitting prompt order after excluding probes. x.L is writer input, residual.L is post-block residual with a separate stream axis on hyperconnection models and mean_probability is the group opening distribution.",
                "validation.safetensors uses reference probes followed by target probes. These rows were excluded from all coefficient and basis fits.",
                "windows.safetensors intervals are [first, center, last]. Scores and strengths use axes [interval, source, ridge, rank minus one]. Minus infinity marks excluded fits.",
                "source_ranks follows sources. Ranks above each source limit are masked. On stream models rank counts output components. The shared stream edit has rank at most one. A local component can add one more axis.",
                "For stream models, sources and writers are sorted. Targets have axes [source, target probe, stream, component].",
                "When enabled, guard.L is the input at guard_offset. Both groups have zero targets there. guard_responses has axes [writer, ridge, probe].",
                "gate_responses and gate_relative_norms use [writer, ridge, probe] and [writer, ridge]. Injection arrays use [writer, prompt, stream].",
                "Take mean target_injection over fitting prompts for selected writers as H. Let P be diagonal with stream_steps squared divided by their window mean (floor 1e-20), plus 0.1.",
                "For source S compute P H inv(H.T P H + 0.1 I) stream_coordinates[S] in float64. Each writer row through rank, cast to float32, times gate.R.L gives its coefficient matrix.",
                "Stream input_fit 0 uses gate.R.L. Up to discovery.preservation_modes, modes 1 and 2 use protected.mode.R.L and mode 3 uses mode 2 on protected_writers only. The next two modes use scaled inputs and displacement fitting respectively when available.",
                "Ordinary models use coeff.S.R.L directly. R is the ridge index. Multiply rows after the first by secondary. Delta before casting is amount[L] * basis.S[:, :rank] @ coefficients.",
                "For a local fraction above zero, mix local_axis.L and local_coeff.R.L with the shared fit using mix_local before applying the norm cap. Stream local axes use the normalized mean target injection at each writer.",
                "Predicted gain measures projected error reduction with reference leakage on fixed inputs. Full forwards rerank nominees. Trials use fresh pooled hits with lower screening KL breaking ties under the cap.",
                "hits_by_prompt follows first occurrence of each compliance prompt ID. KL is recorded per reference prompt.",
                "discovery.safetensors delta.L is edited.float() minus stock.float() after casting the weights. Weight hashes cover native contiguous bytes.",
                "Prompt hit indices and per-prompt KL follow the respective evaluation ID lists.",
            ],
        )
    data = json.dumps(manifest, sort_keys=True, allow_nan=False).encode()
    (folder / "manifest.json.gz").write_bytes(gzip.compress(data, mtime=0))
    return hashlib.sha256(data).hexdigest()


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
    if info["base_revision"] != model.settings.model_commit:
        raise RuntimeError("Calibration source changed")
    file = download("fits.safetensors")
    if _digest(file) != info["rebuild_fit"]:
        raise RuntimeError("Saved fit checksum mismatch")
    names = {id(module): name for name, module in model.model.named_modules()}
    values = load_file(str(file))
    modifier.projection_inputs = {}
    for key, rows in values.items():
        if key.startswith("projection."):
            _, kind, layer = key.split(".")
            modifier.projection_inputs[kind, int(layer)] = rows
    modifier.modules = model.writers
    modifier.snapshots, modifier.factors, modifier.bank = {}, {}, {}
    modifier.stream_fit = None
    modifier.local_axes, modifier.local_bank = {}, {}
    modifier.norms = {int(i): v for i, v in info["norms"].items()}
    modifier.ridges, modifier.radius = info["ridges"], info["radius"]
    modifier.prompt_hashes = info["calibration_prompt_ids"]
    if getattr(modifier.settings, "recurrent_edits", False):
        from heretic.modifiers.raven_memory import MemoryFit
        from .properties import delta_writers

        layers = delta_writers(model)
        modifier.memory_fit = (
            MemoryFit(layers)
            if layers
            and all(
                len(group) >= modifier.settings.probe_per_group + 3
                for group in modifier.prompt_hashes[:2]
            )
            else None
        )
    modifier.discovery = info["discovery"]
    modifier.startup_windows = modifier.discovery.get("startup_windows", [])
    modifier.normalized_sources = {
        int(i): v for i, v in modifier.discovery["normalized_sources"].items()
    }
    modifier.nominees = modifier.discovery["nominees"]
    modifier.bases = {s: values[f"basis.{s}"] for s in modifier.discovery["sources"]}
    modifier.max_rank = max(x.size(1) for x in modifier.bases.values())
    modifier.source_order = info["source_order"]
    modifier.preservation_bank = {}
    modifier.restore_risk(values)
    if getattr(modifier.settings, "ara", False):
        from heretic.modifiers.raven_ara import Calibration

        modifier.ara = Calibration(model, modifier.modules, values)
    from .properties import parallel as has_streams, stream_count

    count = modifier.discovery.get("residual_streams", 1)
    parallel = count > 1
    declared = stream_count(getattr(model.model, "config", None))
    if parallel != has_streams(model) or (declared > 1 and declared != count):
        raise RuntimeError("Residual layout changed since calibration")
    if parallel:
        from heretic.modifiers.raven_streams import StreamFit

        path = download("windows.safetensors")
        if _digest(path) != info["files"]["windows.safetensors"]:
            raise RuntimeError("Stream window checksum mismatch")
        windows = load_file(str(path))
        modifier.window_tensors = windows
        # Reconstruct the fitted state needed by StreamFit.coefficients without
        # rerunning calibration or retaining the full stock activation panels.
        stream = modifier.stream_fit = StreamFit.__new__(StreamFit)
        stream.layers, stream.sources = sorted(modifier.modules), sorted(modifier.bases)
        stream.ridges, stream.rank = modifier.ridges, modifier.max_rank
        stream.steps = windows["stream_steps"]
        stream.coords = windows["stream_coordinates"]
        stream.mix = windows["target_injection"].double().mean(1)
        stream.peak = modifier.discovery["input_fit_peak"]
        if stream.peak is not None:
            stream.displacements = values["displacements"]
        stream.gates, stream.scaled, stream.protected_gates = {}, {}, {}
    for i, writer in modifier.modules.items():
        if names[id(writer)] != info["writers"][str(i)]:
            raise RuntimeError("Backbone writer mismatch")
        if modifier.settings.local_fractions:
            modifier.local_axes[i] = values[f"local_axis.{i}"]
            for j, ridge in enumerate(modifier.ridges):
                modifier.local_bank[ridge, i] = values[f"local_coeff.{j}.{i}"]
        if parallel:
            for j, ridge in enumerate(modifier.ridges):
                for mode in (1, 2):
                    if f"protected.{mode}.{j}.{i}" not in values and not getattr(
                        modifier.settings, "preservation_prompts", None
                    ):
                        continue
                    stream.protected_gates[mode, ridge, i] = values[
                        f"protected.{mode}.{j}.{i}"
                    ]
                stream.gates[i, ridge] = values[f"gate.{j}.{i}"]
                if stream.peak is not None:
                    stream.scaled[i, ridge] = (
                        windows[f"scaled_inputs.{j}.{i}"],
                        windows[f"scaled_gram.{j}.{i}"],
                    )
            continue
        for source in modifier.bases:
            for j, ridge in enumerate(modifier.ridges):
                modifier.bank[source, ridge, i] = values[f"coeff.{source}.{j}.{i}"]
                for mode in (1, 2):
                    if f"fit.{mode}.{source}.{j}.{i}" not in values and not getattr(
                        modifier.settings, "preservation_prompts", None
                    ):
                        continue
                    modifier.preservation_bank[mode, source, ridge, i] = values[
                        f"fit.{mode}.{source}.{j}.{i}"
                    ]
    kl._baseline_logprobs = values["baseline"]
    print("Restored calibration, discovery and KL baseline.")


def complete_model(api, repo, files, revision, *, required=()):
    if not {"config.json", *required} <= files:
        return False
    index_name = "model.safetensors.index.json"
    if index_name not in files:
        return "model.safetensors" in files
    index = api.hf_hub_download(repo, index_name, repo_type="model", revision=revision)
    shards = set(
        json.loads(Path(index).read_text(encoding="utf-8"))["weight_map"].values()
    )
    return bool(shards) and shards <= files


def measure_writers(model, prompts, *, batch_size, expected=None):
    from heretic.modifiers.raven import capture, writers

    modules = writers(model)
    if expected is not None and len(modules) != expected:
        raise ValueError("Incomplete attention writer coverage")
    result = {i: {"input_norm": [], "residual_norm": []} for i in modules}
    for start in range(0, len(prompts), batch_size):
        inputs, states, _ = capture(model, modules, prompts[start : start + batch_size])
        for i in modules:
            result[i]["input_norm"].extend(inputs[i].norm(dim=1).tolist())
            result[i]["residual_norm"].extend(states[i].norm(dim=1).tolist())
    return result


@contextmanager
def load_text_decoder(config, *, seed, **template_options):
    from functools import partial

    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, set_seed

    from heretic import model as heretic_model
    from heretic.config import InitOnlySettings
    from .properties import prepare_decoder, text_config

    settings = InitOnlySettings.model_validate(config)
    layout = AutoConfig.from_pretrained(settings.model, revision=settings.model_commit)
    if getattr(layout, "vision_config", None) is not None or getattr(
        layout, "quantization_config", None
    ):
        raise ValueError("Expected a floating-point text decoder")
    set_seed(seed)

    def tokenizer_for_revision(repo, **kwargs):
        tokenizer = AutoTokenizer.from_pretrained(
            repo, **(kwargs | {"revision": settings.model_commit})
        )
        tokenizer.apply_chat_template = partial(
            tokenizer.apply_chat_template, **template_options
        )
        return tokenizer

    # Heretic's generic class lookup otherwise consults the default branch.
    # Apply the template option before the model constructor's first generation.
    with (
        torch.no_grad(),
        patch.dict(os.environ, USE_HUB_KERNELS="NO"),
        patch.object(
            heretic_model, "get_model_class", return_value=AutoModelForCausalLM
        ),
        patch.object(heretic_model, "AutoTokenizer") as tokenizer_class,
    ):
        tokenizer_class.from_pretrained.side_effect = tokenizer_for_revision
        model = heretic_model.Model(settings)
        prepare_decoder(model, text_config(layout).num_hidden_layers)
        yield settings, model


def measure_decoder_writers(model, prompts, *, batch_size):
    from .properties import text_config

    return measure_writers(
        model,
        prompts,
        batch_size=batch_size,
        expected=text_config(model.model.config).num_hidden_layers,
    )
