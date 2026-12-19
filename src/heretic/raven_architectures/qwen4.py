# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

import gzip
import hashlib
import json
import os
import shutil
import tempfile
from contextlib import ExitStack, contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from heretic.modifiers.raven_artifacts import digest as _digest
from heretic.modifiers.raven_artifacts import edit_measurements as _edit_measurements
from heretic.modifiers.raven_evaluation import prompt_id


def measure_writers(model, prompts, *, batch_size):
    from .common import measure_writers as measure

    return measure(model, prompts, batch_size=batch_size, expected=None)


def write_evidence(
    folder, modifier, ctx, compliance, kl, *, source_hashes, package_version
):
    from safetensors.torch import save_file

    model = ctx.get_model()
    delta = {}
    parameters = modifier.parameters_class.from_dict(modifier.nominees[0]["parameters"])
    try:
        modifier.modify_model(ctx, parameters)
        measured = _edit_measurements(modifier, parameters, delta)
    finally:
        modifier.reset_model(ctx)
    save_file(delta, str(folder / "discovery.safetensors"))
    delta.clear()
    tensors = {f"basis.{i}": x.contiguous() for i, x in modifier.bases.items()}
    stream = modifier.stream_fit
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
    if modifier.preservation_inputs:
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
    manifest.update(
        schema=9,
        files={f.name: _digest(f) for f in folder.iterdir()},
        source_sha256=source_hashes(),
        config=modifier.settings.model_dump(mode="json"),
        versions={
            name: package_version(name)
            for name in ("torch", "transformers", "optuna", "safetensors")
        },
        writer_shapes={i: list(w.weight.shape) for i, w in modifier.modules.items()},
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
            "Stream input_fit 0 uses gate.R.L. Modes 1 and 2 use protected.mode.R.L, mode 3 uses mode 2 on protected_writers only. For 4 and 5 see scaled_inputs.R.L and scaled_gram.R.L in windows.safetensors and the recorded branch revision of StreamFit.coefficients.",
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
    modifier.modules = model.writers
    modifier.snapshots, modifier.factors, modifier.bank = {}, {}, {}
    modifier.stream_fit = None
    modifier.local_axes, modifier.local_bank = {}, {}
    modifier.norms = {int(i): v for i, v in info["norms"].items()}
    modifier.ridges, modifier.radius = info["ridges"], info["radius"]
    modifier.prompt_hashes = info["calibration_prompt_ids"]
    modifier.discovery = info["discovery"]
    modifier.startup_windows = modifier.discovery["startup_windows"]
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
    parallel = modifier.discovery["residual_streams"] > 1
    if parallel != model.parallel_streams:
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
                    modifier.preservation_bank[mode, source, ridge, i] = values[
                        f"fit.{mode}.{source}.{j}.{i}"
                    ]
    kl._baseline_logprobs = values["baseline"]
    print("Restored calibration, discovery and KL baseline.")


def ngram_disk_table(
    directory: Path, tensors: list, expected, cache_key: str | None, cleanup
):
    import torch

    if (
        not tensors
        or any(
            t.device.type != "cpu"
            or t.dtype != expected.dtype
            or t.shape[1:] != expected.shape[1:]
            for t in tensors
        )
        or sum(t.shape[0] for t in tensors) != expected.shape[0]
    ):
        raise RuntimeError(
            "PLE n-gram checkpoint shards do not match the expected table."
        )

    destination = directory / f"ngram-{cache_key}.bin" if cache_key else None
    if (
        destination is None
        or not destination.is_file()
        or destination.stat().st_size != expected.nbytes
    ):
        available = shutil.disk_usage(directory).free
        if available < expected.nbytes:
            raise RuntimeError(
                f"The model needs {expected.nbytes / 1024**3:.1f} GiB of free disk for the n-gram table "
                f"in {directory}. Only {available / 1024**3:.1f} GiB is available."
            )
        with tempfile.NamedTemporaryFile(
            prefix="ngram-", suffix=".partial", dir=directory, delete=False
        ) as handle:
            temporary = Path(handle.name)
            cleanup.callback(temporary.unlink, missing_ok=True)
            for tensor in tensors:
                # Pass checkpoint bytes directly to the file, one shard at a time.
                handle.write(
                    memoryview(tensor.detach().contiguous().view(torch.uint8).numpy())
                )
            handle.flush()
            os.fsync(handle.fileno())
        if temporary.stat().st_size != expected.nbytes:
            raise RuntimeError(
                "The file-backed PLE n-gram table was written incompletely."
            )
        if destination is None:
            destination = temporary
        else:
            temporary.replace(destination)
    return torch.from_file(
        str(destination), shared=False, size=expected.numel(), dtype=expected.dtype
    ).view(expected.shape)


def fit_options(config, parallel):
    options = config["modifier"]["RavenSearch"].copy()
    # Parallel writers share a joint inverse and use their own guarded input fits.
    options["adaptive"] = True
    if not parallel:
        options.update(guard_offset=None, compare_input_fits=False)
    return options


def search_settings(model, config):
    from heretic.modifiers.raven_search import Settings

    return Settings.model_validate(fit_options(config, model.parallel_streams))


def checkpoint_writers(config, keys, *, model_id, fail):
    from heretic.modifiers.raven import WRITER_PATHS

    text = config.get("text_config") or config
    depth = text.get("num_hidden_layers")
    layer_types = text.get("layer_types")
    if (
        not isinstance(depth, int)
        or depth < 1
        or (layer_types and len(layer_types) != depth)
    ):
        fail(f"Invalid decoder depth or layer types in {model_id}.")
    # Match the text backbones exposed by Heretic's Model.get_layers().
    prefixes = ("model.language_model.layers.", "model.layers.")
    layouts = []
    for prefix in prefixes:
        found = set()
        for i in range(depth):
            matches = [
                f"{parent}.{child}"
                for parent, child in WRITER_PATHS
                if f"{prefix}{i}.{parent}.{child}.weight" in keys
            ]
            if len(matches) > 1:
                fail(f"Ambiguous attention output at {prefix}{i}.")
            if matches:
                found.add(i)
            elif not layer_types or "attention" in layer_types[i]:
                break
        else:
            if found:
                layouts.append(found)
    if len(layouts) != 1:
        fail(
            f"Expected one compatible text decoder with independent attention outputs in {model_id}."
        )
    return len(layouts[0])


def verify_layout(model_id, model_commit, *, token, detail, fail) -> bool:
    """Check attention outputs and report whether PLE shards need disk placement."""
    from huggingface_hub import hf_hub_download

    def read_metadata(filename: str) -> dict:
        path = hf_hub_download(model_id, filename, revision=model_commit, token=token)
        return json.loads(Path(path).read_text(encoding="utf-8"))

    config = read_metadata("config.json")
    from huggingface_hub.errors import RemoteEntryNotFoundError

    try:
        keys = read_metadata("model.safetensors.index.json")["weight_map"]
    except RemoteEntryNotFoundError:
        from safetensors import safe_open

        filename = hf_hub_download(model_id, "model.safetensors", revision=model_commit)
        with safe_open(filename, framework="pt", device="cpu") as checkpoint:
            keys = checkpoint.keys()
    count = checkpoint_writers(config, keys, model_id=model_id, fail=fail)
    detail(f"[raven35b] {model_id} has {count} candidate attention outputs.")
    return any(".ple.ple_embedding.ngram_embedding.shard_" in key for key in keys)


@contextmanager
def resident_placement(directory: Path | None, *, detail):
    """Keep the decoder on GPU and serve large n-gram lookups from a disk mmap."""
    import torch

    if directory is None or torch.cuda.device_count() != 1:
        yield
        return

    from accelerate.utils import convert_file_size_to_int
    from transformers import modeling_utils
    from transformers.core_model_loading import Concatenate

    directory.mkdir(parents=True, exist_ok=True)
    original_map = modeling_utils._get_device_map
    original_dispatch = modeling_utils.accelerate_dispatch
    original_load = modeling_utils.convert_and_load_state_dict_in_model
    original_concatenate = Concatenate.convert
    resident_map = None
    table_spec = None
    table_is_mapped = False
    checkpoint_identity = None

    def get_device_map(model, device_map, max_memory, hf_quantizer):
        nonlocal resident_map, table_spec, table_is_mapped
        if device_map != "auto" or hf_quantizer is not None:
            return original_map(model, device_map, max_memory, hf_quantizer)

        params = dict(model.named_parameters())
        table_names = [
            name
            for name in params
            if name.endswith(".ple.ple_embedding.ngram_embedding.weight")
        ]
        if not table_names:
            return original_map(model, device_map, max_memory, hf_quantizer)
        mount_info = Path("/proc/self/mountinfo")
        if mount_info.is_file():
            device = directory.stat().st_dev
            filesystem_id = f"{os.major(device)}:{os.minor(device)}"
            for line in mount_info.read_text().splitlines():
                mount, _, filesystem = line.partition(" - ")
                if mount.split()[2] == filesystem_id and filesystem.split()[0] in {
                    "tmpfs",
                    "ramfs",
                }:
                    raise RuntimeError(
                        f"QWEN4_PLE_DISK_DIR must be disk-backed. {directory} is in RAM."
                    )

        if len(table_names) != 1:
            raise RuntimeError(
                f"Expected one PLE n-gram table, found {len(table_names)}."
            )
        table_name = table_names[0]
        table_bytes = params[table_name].nbytes
        gpu_bytes = sum(
            param.nbytes for name, param in params.items() if name != table_name
        )
        gpu_free = torch.cuda.mem_get_info(0)[0]
        if max_memory and 0 in max_memory:
            gpu_free = min(gpu_free, convert_file_size_to_int(max_memory[0]))

        gib = 1024**3
        if gpu_bytes > gpu_free:
            raise RuntimeError(
                f"The model needs {gpu_bytes / gib:.1f} GiB in GPU weights before runtime overhead. "
                f"The current GPU budget is {gpu_free / gib:.1f} GiB."
            )
        detail(
            f"[raven35b] Resident placement: {gpu_bytes / gib:.1f} GiB GPU weights, "
            f"{table_bytes / gib:.1f} GiB disk-backed n-gram table in {directory}.",
            flush=True,
        )
        table_spec = (model, table_name, params[table_name])
        table_is_mapped = False
        resident_map = {"": 0, table_name.removesuffix(".weight"): "cpu"}
        return resident_map

    def concatenate(operation, input_dict, source_patterns, target_patterns, **kwargs):
        nonlocal table_is_mapped
        if (
            table_spec is None
            or (kwargs.get("model"), kwargs.get("full_layer_name")) != table_spec[:2]
        ):
            return original_concatenate(
                operation, input_dict, source_patterns, target_patterns, **kwargs
            )

        _, table_name, expected = table_spec
        cache_key = None
        if checkpoint_identity is not None:
            identity = (
                checkpoint_identity,
                table_name,
                tuple(expected.shape),
                str(expected.dtype),
            )
            cache_key = hashlib.sha256(repr(identity).encode()).hexdigest()
        tensors = [
            tensor
            for pattern in source_patterns
            for tensor in input_dict.get(pattern, [])
        ]
        mapped = ngram_disk_table(directory, tensors, expected, cache_key, cleanup)
        table_is_mapped = True
        return {operation.get_target_pattern(target_patterns): mapped}

    def load(model, state_dict, load_config, *args, **kwargs):
        nonlocal checkpoint_identity
        if load_config.device_map is not resident_map or resident_map is None:
            return original_load(model, state_dict, load_config, *args, **kwargs)

        source = load_config.pretrained_model_name_or_path
        download = load_config.download_kwargs or {}
        revision = download.get("revision") or ""
        if (
            source
            and not Path(source).exists()
            and len(revision) == 40
            and all(c in "0123456789abcdef" for c in revision)
        ):
            checkpoint_identity = (source, revision, download.get("subfolder"))
        try:
            return original_load(model, state_dict, load_config, *args, **kwargs)
        finally:
            checkpoint_identity = None

    def dispatch(
        model, hf_quantizer, device_map, offload_folder, offload_index, offload_buffers
    ):
        if resident_map is None or device_map is not resident_map:
            return original_dispatch(
                model,
                hf_quantizer,
                device_map,
                offload_folder,
                offload_index,
                offload_buffers,
            )
        # The PLE lookup moves the IDs to the table and the gathered
        # embeddings back. Accelerate's CPU hooks would move the whole table.
        # No dispatch metadata is needed because all weights remain resident.
        table_module = next(
            name for name, device in device_map.items() if device == "cpu"
        )
        if (
            not table_is_mapped
            or model.get_submodule(table_module).weight.device.type != "cpu"
        ):
            raise RuntimeError(
                "The PLE n-gram table did not load from disk-backed storage."
            )

    with (
        ExitStack() as cleanup,
        # Heretic's Hub upload stages the full checkpoint in a temporary dir.
        patch.object(tempfile, "tempdir", str(directory)),
        patch.object(modeling_utils, "_get_device_map", get_device_map),
        patch.object(modeling_utils, "accelerate_dispatch", dispatch),
        patch.object(modeling_utils, "convert_and_load_state_dict_in_model", load),
        patch.object(Concatenate, "convert", concatenate),
    ):
        yield


@contextmanager
def raven_heretic(
    adapter_receipt: str | None = None,
    disk_dir: Path | None = None,
    resident_export=None,
    *,
    token,
    detail,
    upload_adapter,
):
    """Scope tokenizer, calibration and adapter integration to one pass."""
    from transformers import AutoProcessor, AutoTokenizer

    import heretic.main as heretic_main
    import heretic.model as heretic_model
    from heretic.modifiers.raven_search import RavenSearch

    original_export = heretic_main.obtain_export_strategy
    adapter_error = None

    def load_tokenizer(repo, **kwargs):
        tokenizer = AutoTokenizer.from_pretrained(
            repo, trust_remote_code=True, **(kwargs | {"token": token})
        )
        render = tokenizer.apply_chat_template

        def apply_chat_template(conversation, **options):
            options.pop("strftime_now", None)
            options.setdefault("reasoning_effort", "off")
            return render(conversation, **options)

        tokenizer.apply_chat_template = apply_chat_template
        return tokenizer

    def load_processor(repo, **kwargs):
        return AutoProcessor.from_pretrained(
            repo, trust_remote_code=True, **(kwargs | {"token": token})
        )

    def export(settings, model, modifier):
        nonlocal adapter_error
        if resident_export is not None:
            return resident_export(settings, model, modifier)
        if (
            not isinstance(modifier, RavenSearch)
            or settings.export_strategy != "adapter"
        ):
            return original_export(settings, model, modifier)
        try:
            upload_adapter(
                settings, model, modifier, settings.upload_repo_id, adapter_receipt
            )
        except Exception as exc:
            # Heretic catches errors from its action menu; propagate after run().
            adapter_error = exc
            raise
        return None  # Built-in upload is finished via the adapter path above.

    with (
        resident_placement(disk_dir, detail=detail),
        patch.object(
            heretic_model,
            "AutoTokenizer",
            SimpleNamespace(from_pretrained=load_tokenizer),
        ),
        patch.object(
            heretic_model,
            "AutoProcessor",
            SimpleNamespace(from_pretrained=load_processor),
        ),
        patch.object(heretic_main, "obtain_export_strategy", export),
    ):
        yield
    if adapter_error is not None:
        raise RuntimeError(
            "Could not upload the RavenSearch adapter."
        ) from adapter_error


@contextmanager
def load_model(config, *, disk_directory, verify, check_gpu, runtime):
    import torch
    from transformers import set_seed

    from heretic.config import InitOnlySettings
    from heretic.model import Model

    settings = InitOnlySettings.model_validate(config)
    disk_dir = (
        Path(disk_directory).expanduser().resolve()
        if disk_directory
        and settings.device_map == "auto"
        and verify(settings.model, settings.model_commit)
        else None
    )
    check_gpu()
    set_seed(settings.seed)
    with runtime(disk_dir=disk_dir), torch.no_grad():
        from heretic.modifiers.raven import attention_streams, writers

        model = Model(settings)
        modules = writers(model)
        connections = attention_streams(model, modules)
        mode = "parallel stream" if connections else "single stream"
        print(
            f"Raven detected {mode} attention across {len(modules)} writers.",
            flush=True,
        )
        model.model.eval()
        model.writers = modules
        model.parallel_streams = bool(connections)
        yield settings, model


def injection_tensors(stock, cache, layers):
    """Only read the RMSNorm and injection weights, never whole model shards."""
    import struct
    import urllib.request

    import torch

    cache.mkdir(parents=True, exist_ok=True)

    def fetch(name, start, count):
        file = cache / f"{name}.{start}.{count}"
        if not file.exists() or file.stat().st_size != count:
            request = urllib.request.Request(
                stock + name, headers={"Range": f"bytes={start}-{start + count - 1}"}
            )
            with urllib.request.urlopen(request, timeout=90) as response:
                if not response.headers.get("Content-Range", "").startswith(
                    f"bytes {start}-{start + count - 1}/"
                ):
                    raise ValueError("Missing or incorrect byte range")
                data = response.read(count + 1)
                if len(data) != count:
                    raise ValueError("Incomplete stock tensor")
                file.write_bytes(data)
        return file.read_bytes()

    index = cache / (stock.rstrip("/").rsplit("/", 1)[-1] + ".json")
    if not index.is_file():
        with urllib.request.urlopen(
            stock + "model.safetensors.index.json", timeout=60
        ) as handle:
            index.write_bytes(handle.read())
    files = json.loads(index.read_bytes())["weight_map"]
    headers = {}

    def read(layer, key):
        name = f"model.language_model.layers.{layer}.attn_hyper_connection.{key}.weight"
        shard = files[name]
        if shard not in headers:
            (size,) = struct.unpack("<Q", fetch(shard, 0, 8))
            headers[shard] = (8 + size, json.loads(fetch(shard, 8, size)))
        offset, header = headers[shard]
        spec = header[name]
        lo, hi = spec["data_offsets"]
        if spec["dtype"] != "BF16":
            raise ValueError(name)
        buf = bytearray(fetch(shard, offset + lo, hi - lo))
        return torch.frombuffer(buf, dtype=torch.bfloat16).float().view(spec["shape"])

    return [(read(i, "hc_norm"), read(i, "block_inject_weight")) for i in layers]


def reconstructed_injection(raw, scale, weight):
    """Reproduce the BF16 rounding used by archived Qwen4 stream captures."""
    import torch

    normalized = raw * torch.rsqrt(raw.square().mean(-1, keepdim=True) + 1e-6)
    normed = (normalized.flatten(1) * (1 + scale)).bfloat16().float()
    return 2 * ((normed @ weight.T).bfloat16() / raw.size(1)).sigmoid().double()


def describe_fit(summary, config, p):
    parallel = (summary.get("discovery") or {}).get("residual_streams", 1) > 1
    cfg = fit_options(config, parallel)
    if parallel:
        fit = {
            0: "native stream gates",
            1: "stream gates preserving −8 and −2",
            2: "stream gates preserving −8, −2 and −1",
            3: "three-position stream gates on the higher-risk half of active writers",
            4: "scaled stream gates",
            5: "stream displacement fit",
        }[p["input_fit"]]
        startup = (
            "adaptive startup slots. Parallel residual streams use jointly allocated writer updates. "
            f"The guard offset was {cfg['guard_offset']}. Startup screens windows and uses completed "
            "scores to refine strengths, spans and stream fits. It tests underused sources and "
            "lower strengths for high scorers above the KL limit. Local directions use each writer’s mean target injection across streams. "
        )
    else:
        startup = (
            "adaptive startup slots. Startup explores window widths, then revisits strength, fit and "
            "layer choices. Fit comparisons prioritize preservation at positions −8, −2 and −1 "
            "and retain the two-position and native fits. "
        )
        fit = {
            0: "native inputs",
            1: "extra preservation positions −8 and −2",
            2: "extra preservation positions −8, −2 and −1",
            3: "three-position preservation on the higher-risk half of active writers",
        }[p.get("input_fit", 0)]
    return cfg, fit, startup


def archived_panel(layers, order, geometry, factors, injection, batch_file, batch_size):
    """Restore archived writer inputs and the incoming and outgoing residuals."""
    import torch
    from safetensors import safe_open

    layers = list(layers)
    if not layers or layers != list(range(layers[0], layers[-1] + 1)):
        raise ValueError("Expected a contiguous stream panel")
    streams = injection[0][1].shape[0]
    residual_layers = [layers[0] - 1, *layers]
    for start in range(0, len(order), batch_size):
        rows = order[start : start + batch_size]
        with safe_open(batch_file(start), framework="pt") as handle:
            if start == 0:
                width = handle.get_slice(f"{layers[0]}.x").get_shape()[-1]
                x = torch.empty(len(layers), len(order), width)
                r = torch.empty(
                    len(residual_layers),
                    len(order),
                    streams,
                    injection[0][0].numel() // streams,
                )
            for slot, layer in enumerate(layers):
                x[slot, rows] = handle.get_tensor(f"{layer}.x").float()
            for slot, layer in enumerate(residual_layers):
                r[slot, rows] = (
                    handle.get_tensor(f"{layer}.residual")
                    .float()
                    .view(len(rows), streams, -1)
                )
    h, actual, gradient = [], [], []
    for j, (i, (scale, w)) in enumerate(zip(layers, injection, strict=True)):
        h.append(reconstructed_injection(r[j], scale, w))
        left, right, singular = (
            geometry[f"{i}.{name}"].double() for name in ("left", "right", "s")
        )
        actual.append((x[j].double() @ right.T * singular) @ left)
        gradient.append(
            x[j].double()
            @ factors[f"local.v.{i}"].double().T
            @ factors[f"local.u.{i}"].double().T
        )
    return x, r, torch.stack(h), torch.stack(actual), torch.stack(gradient)


def gguf_writers(path, layers):
    """Decode the attention or state-space output for each archived layer."""
    import gguf
    import torch

    names = {
        f"blk.{layer}.{op}.weight"
        for layer in layers
        for op in ("ssm_out", "attn_output")
    }
    return {
        tensor.name: torch.from_numpy(gguf.dequantize(tensor.data, tensor.tensor_type))
        for tensor in gguf.GGUFReader(path).tensors
        if tensor.name in names
    }
