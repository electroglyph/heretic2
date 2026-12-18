"""Materialize Meta's packed Muse Glimmer checkpoint for dense Raven edits."""

import json
import shutil
from contextlib import ExitStack
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file


def _expand(name, get, keys):
    """Apply packed_quant_config.json in FP32 before the single BF16 cast."""
    prefix = name.removesuffix(".weight")
    scale = get(prefix + ".weight_scale")
    language = prefix + ".weight_offset" in keys
    packed = prefix + ".weight_packed" in keys
    group = 256 if language else 32
    codes = get(prefix + ".weight_packed" if packed else name)
    rows, groups = scale.shape
    width = groups * group
    if codes.shape != (rows, width // 2 if packed else width) or codes.dtype != (
        torch.uint8 if packed else torch.int8
    ):
        raise ValueError(f"Unexpected packed tensor layout for {name}")
    offset = None
    if packed:
        offset = get(prefix + (".weight_offset" if language else ".weight_min"))
        if offset.shape != scale.shape:
            raise ValueError(f"Invalid offset shape for {name}")
    elif language:
        raise ValueError(f"Missing fractional Q4 codes for {name}")

    # In particular, avoid a vocabulary-sized FP32 embedding or head.
    result = torch.empty((rows, width), dtype=torch.bfloat16)
    for start in range(0, rows, 1024):
        part = slice(start, start + 1024)
        q = codes[part]
        if packed:
            q = torch.stack((q & 15, q >> 4), dim=-1)
        values = q.reshape(-1, groups, group).float()
        if language:
            values.add_(offset[part, :, None].float())
        values.mul_(scale[part, :, None].float())
        if packed and not language:
            values.add_(offset[part, :, None].float())
        result[part].copy_(values.flatten(1))
    return result


def expand_checkpoint(source: Path, output: Path):
    """Write a standard multimodal BF16 checkpoint in a fresh directory."""
    config = json.loads((source / "config.json").read_text())
    quant = config.pop("quantization_config", {})
    if (
        config["model_type"] != "muse_glimmer"
        or quant.get("quant_method") != "fractional_q4"
    ):
        raise ValueError("Expected Muse Glimmer fractional Q4")
    if quant.get("group_size") != 256 or quant.get("bits") != 4:
        raise ValueError("Unsupported Glimmer quantization layout")
    index = "model.safetensors.index.json"
    keys = json.loads((source / index).read_text())["weight_map"]
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError("Use an empty directory for Glimmer expansion")
    for filename in (
        "tokenizer.json",
        "tokenizer_config.json",
        "chat_template.jinja",
        "processor_config.json",
        "generation_config.json",
        "LICENSE",
        "USAGE_POLICY.md",
    ):
        if (source / filename).is_file():
            shutil.copyfile(source / filename, output / filename)
    (output / "config.json").write_text(json.dumps(config, indent=2))
    weight_map = {}
    pending = {}
    total = size = 0
    parts = []

    def flush():
        if pending:
            path = output / f"part-{len(parts)}.safetensors"
            save_file(pending, path, metadata={"format": "pt"})
            parts.append(path)
            weight_map.update(dict.fromkeys(pending, path.name))
            pending.clear()

    with ExitStack() as stack:
        files = {}
        for shard in sorted(set(keys.values())):
            if Path(shard).name != shard:
                raise ValueError("Unexpected checkpoint shard path")
            files[shard] = stack.enter_context(
                safe_open(source / shard, framework="pt")
            )

        def get(key):
            return files[keys[key]].get_tensor(key)

        for key in keys:
            if key.endswith((".weight_min", ".weight_offset", ".weight_scale")):
                continue
            name = key.removesuffix("_packed")
            if name in pending or name in weight_map:
                raise ValueError(f"Duplicate tensor {name}")
            if name + "_scale" in keys:
                value = _expand(name, get, keys)
            else:
                value = get(key)
                if value.dtype != torch.bfloat16 or name != key:
                    raise ValueError(f"Unexpected unquantized tensor {key}")
            pending[name] = value
            total += value.nbytes
            size += value.nbytes
            if size >= 2**30:
                flush()
                size = 0
        flush()

    renames = {}
    for i, path in enumerate(parts, 1):
        dest = f"model-{i:05d}-of-{len(parts):05d}.safetensors"
        path.rename(output / dest)
        renames[path.name] = dest
    manifest = {
        "metadata": {"total_size": total},
        "weight_map": {k: renames[v] for k, v in weight_map.items()},
    }
    (output / index).write_text(json.dumps(manifest, indent=2))
