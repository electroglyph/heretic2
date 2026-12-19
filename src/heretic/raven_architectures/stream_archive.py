# SPDX-License-Identifier: AGPL-3.0-or-later
"""Offline reconstruction for archived hyperconnection and GGUF projections."""

import json


def injection_tensors(stock, cache, layers):
    """Only read the RMSNorm and injection weights, never whole model shards."""
    import struct
    import urllib.request
    from hashlib import sha256

    import torch

    # Shard filenames and byte offsets can coincide across different backbones.
    cache = cache / sha256(stock.encode()).hexdigest()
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

    index = cache / "model.safetensors.index.json"
    if not index.is_file():
        with urllib.request.urlopen(
            stock + "model.safetensors.index.json", timeout=60
        ) as handle:
            index.write_bytes(handle.read())
    files = json.loads(index.read_bytes())["weight_map"]
    headers = {}

    layers = tuple(layers)
    if not layers:
        return []

    # Select a complete decoder once. Matching keys independently could pair
    # the normalization from one backbone with the injection from another.
    def suffix(layer, key):
        return f"layers.{layer}.attn_hyper_connection.{key}.weight"

    first = suffix(layers[0], "hc_norm")
    prefixes = [
        name.removesuffix(first)
        for name in files
        if name == first or name.endswith("." + first)
    ]
    complete = [
        prefix
        for prefix in prefixes
        if all(
            prefix + suffix(layer, key) in files
            for layer in layers
            for key in ("hc_norm", "block_inject_weight")
        )
    ]
    if len(complete) != 1:
        raise ValueError("Expected one complete archived hyperconnection decoder")

    def read(layer, key):
        name = complete[0] + suffix(layer, key)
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
    """Reproduce the BF16 rounding used by archived hyperconnection captures."""
    import torch

    normalized = raw * torch.rsqrt(raw.square().mean(-1, keepdim=True) + 1e-6)
    normed = (normalized.flatten(1) * (1 + scale)).bfloat16().float()
    return 2 * ((normed @ weight.T).bfloat16() / raw.size(1)).sigmoid().double()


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
