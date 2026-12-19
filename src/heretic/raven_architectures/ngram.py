# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from contextlib import ExitStack, contextmanager
from pathlib import Path
from unittest.mock import patch

from .properties import checkpoint_writers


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

        filename = hf_hub_download(
            model_id, "model.safetensors", revision=model_commit, token=token
        )
        with safe_open(filename, framework="pt", device="cpu") as checkpoint:
            keys = checkpoint.keys()
    count = checkpoint_writers(config, keys, model_id=model_id, fail=fail)
    detail(f"[Raven] {model_id} has {count} candidate attention outputs.")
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
                        f"The n-gram table requires disk-backed storage. {directory} is in RAM."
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
            f"[Raven] Resident placement: {gpu_bytes / gib:.1f} GiB GPU weights, "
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
