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


def _fit_groups(target, packed, scale, offset):
    """Fit fractional uint4 groups and score the actual BF16 reconstruction."""
    # One candidate is always the original encoding. In particular a zero
    # edit must preserve both codes and fractional metadata exactly.
    x = target.float().reshape(*scale.shape, 256)
    q0 = torch.stack((packed & 15, packed >> 4), -1).reshape_as(x).float()
    s0, o0 = scale.float().unsqueeze(-1), offset.float().unsqueeze(-1)

    def error(q, s, o):
        actual = ((q + o) * s).bfloat16().float()
        return (actual - x).square().sum(-1, keepdim=True)

    best = (error(q0, s0, o0), q0, s0, o0)

    def consider(q, s, o):
        nonlocal best
        err = error(q, s, o)
        use = (err < best[0]) & (s > 0) & torch.isfinite(err)
        best = tuple(
            torch.where(use, new, old)
            for new, old in zip((err, q, s, o), best, strict=True)
        )

    # Try the trained grid first. Also fit small sub-code changes through
    # the group slope and intercept, even when no code crossed a threshold.
    def nearest(s, o):
        return (x / s - o).round().clamp_(0, 15)

    q = nearest(s0, o0)
    consider(q, s0, o0)
    mean = x.mean(-1, keepdim=True)

    def refit(q, fallback):
        center = q.mean(-1, keepdim=True)
        z = q - center
        denom = z.square().sum(-1, keepdim=True)
        slope = (z * (x - mean)).sum(-1, keepdim=True) / denom.clamp_min(1e-12)
        # Round the scale before solving for the fractional offset.
        s = torch.where((denom > 0) & (slope > 0), slope, fallback).half().float()
        o = (mean / s - center).half().float()
        consider(q, s, o)
        return s, o

    refit(q0, s0)
    s, o = refit(q, s0)
    consider(nearest(s, o), s, o)
    low, high = torch.aminmax(x, dim=-1, keepdim=True)
    s = ((high - low) / 15).half().float()
    s = torch.where(s > 0, s, s0)
    o = (low / s).half().float()
    q = nearest(s, o)
    consider(q, s, o)
    refit(q, s)

    _, q, s, o = best
    result = ((q + o) * s).flatten(1).bfloat16()
    codes = q.flatten(1).byte()
    return (
        result,
        codes[:, ::2] | (codes[:, 1::2] << 4),
        s.squeeze(-1).half(),
        o.squeeze(-1).half(),
    )


class PackedGlimmer:
    """Project every Raven write onto the source grid format before scoring."""

    def __init__(self, source, model, stack):
        from functools import partial

        self.source = Path(source)
        self.index = json.loads(
            (self.source / "model.safetensors.index.json").read_text()
        )["weight_map"]
        self.files = {
            name: stack.enter_context(safe_open(self.source / name, framework="pt"))
            for name in set(self.index.values())
        }
        self.record = False
        self.edited = {}
        for name, module in model.named_modules():
            if name + ".weight_offset" in self.index and isinstance(
                module, torch.nn.Linear
            ):
                module.raven_project = partial(self.project, name)

    def project(self, name, target):
        keys = [
            name + suffix
            for suffix in (".weight_packed", ".weight_scale", ".weight_offset")
        ]
        src = [self.files[self.index[k]].get_tensor(k) for k in keys]
        result = torch.empty_like(target, dtype=torch.bfloat16)
        if self.record:
            self.edited.update(
                {k: torch.empty_like(t) for k, t in zip(keys, src, strict=True)}
            )
        # Bound GPU temporaries for the large FFN down projections.
        for start in range(0, len(target), 256):
            part = slice(start, start + 256)
            actual, *values = _fit_groups(
                target[part], *(v[part].to(target.device) for v in src)
            )
            result[part].copy_(actual)
            if self.record:
                for key, value in zip(keys, values, strict=True):
                    self.edited[key][part].copy_(value)
        return result

    def export(self, output, model, snapshots):
        """Keep source headers, tensor offsets, shard boundaries and vision data."""
        import struct

        output = Path(output)
        output.mkdir(exist_ok=True, parents=True)
        changed = {name: w for name, w in model.named_parameters() if w in snapshots}
        needed = {
            name + suffix
            for name in changed
            for suffix in ("_packed", "_scale", "_offset")
        }
        if not changed or len(changed) != len(snapshots) or set(self.edited) != needed:
            raise RuntimeError(
                "Packed replay does not cover exactly the edited Glimmer writers"
            )
        for name in (
            "config.json",
            "generation_config.json",
            "model.safetensors.index.json",
            "packed_quant_config.json",
            "qat_quantization_spec.json",
            "processor_config.json",
            "tokenizer_config.json",
            "tokenizer.json",
            "chat_template.jinja",
            "LICENSE",
            "USAGE_POLICY.md",
        ):
            shutil.copyfile(self.source / name, output / name)
        for shard in self.files:
            dest = output / shard
            # Do not modify the Hub snapshot, even for unchanged shards.
            shutil.copyfile(self.source / shard, dest)
            with dest.open("r+b") as f:
                (size,) = struct.unpack("<Q", f.read(8))
                header = json.loads(f.read(size))
                for key, value in self.edited.items():
                    if self.index[key] != shard:
                        continue
                    spec = header[key]
                    start, end = spec["data_offsets"]
                    if (
                        list(value.shape) != spec["shape"]
                        or end - start != value.nbytes
                        or spec["dtype"]
                        != ("U8" if value.dtype == torch.uint8 else "F16")
                    ):
                        raise ValueError(f"Packed layout mismatch for {key}")
                    f.seek(8 + size + start)
                    f.write(memoryview(value.contiguous().view(torch.uint8).numpy()))

        with ExitStack() as stack:
            staged = {
                shard: stack.enter_context(safe_open(output / shard, framework="pt"))
                for shard in self.files
            }

            def get(key):
                return staged[self.index[key]].get_tensor(key)

            for name, w in changed.items():
                if not torch.equal(_expand(name, get, self.index), w.detach().cpu()):
                    raise RuntimeError(
                        f"Exported INT4 differs from scored weights for {name}"
                    )
