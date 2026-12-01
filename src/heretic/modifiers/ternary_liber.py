"""LiberARA's additive-writer path for the rotated, dense PTQ1_0 Bonsai backend."""

import hashlib
import shutil
from contextlib import ExitStack, contextmanager
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from bonsai_trainer import BonsaiForCausalLM
from bonsai_trainer.codec import unpack
from bonsai_trainer.gguf import GGUF
from bonsai_trainer.persistence import _atomically_write, _check_immutable, _patch_blocks
from bonsai_trainer.weights import fwht

from .liber_dense import fit_clean_writer
from .liber_targets import format_prefill_texts, refusal_direction
from .ternary import writer_names


def next_token_logits(model, ids):
    """Compute only the answer position of an unpadded, single-prompt forward."""
    from bonsai_trainer.graph import rms

    if ids.ndim != 2 or ids.shape[0] != 1 or not 0 < ids.shape[1] <= model.spec.context:
        raise ValueError("Expected a single nonempty prompt within the model context")
    positions = torch.arange(ids.shape[1], device=ids.device)
    last = model._backbone(ids[0], positions)[-1:]
    return model.lm_head(rms(last, model.final_norm, model.spec.eps))[0]


@contextmanager
def inference_weight_cache(model, reserve_gib):
    """Reuse immutable dequantized projection tiles within one evaluation."""
    from bonsai_trainer.weights import PackedWeight

    device = model.final_norm.device
    free, _ = torch.cuda.mem_get_info(device)
    # Packed buffers may still be materialized lazily. Allow for the complete
    # GGUF plus activations, the temporary dequantization tile and CUDA workspaces.
    budget = max(0, free - len(model.source.data) - int(reserve_gib * (1 << 30)))
    allocated = 0
    with ExitStack() as cleanup:
        for matrix in model.modules():
            if not isinstance(matrix, PackedWeight) or matrix.embedding or matrix.shadows is not None:
                continue
            size = matrix.rows * matrix.width * matrix.compute_dtype.itemsize
            if allocated + size <= budget:
                matrix.tile = lru_cache(maxsize=None)(matrix.tile)
                cleanup.callback(delattr, matrix, "tile")
                allocated += size
        print(f"Inference weight cache: up to {allocated / (1 << 30):.1f} GiB on {device}", flush=True)
        yield


@torch.inference_mode()
def _capture(model, tokenizer, texts, system, layers):
    """Record logical writer inputs/outputs and verify the two residual additions."""
    io, last = {}, {}
    means = torch.zeros(len(layers), model.spec.hidden, dtype=torch.float64)
    with ExitStack() as hooks:
        for li in layers:
            block = model.layers[li]
            names = writer_names(li, model.spec.interval)
            for name in names:
                writer = getattr(block, name.split(".")[2])
                xs = torch.empty(len(texts), writer.width, dtype=torch.bfloat16)
                ys = torch.empty(len(texts), writer.rows, dtype=torch.bfloat16)
                io[name] = (xs, ys)

                def capture_writer(module, args, output, *, xs=xs, ys=ys, name=name):
                    xs[row].copy_(args[0][-1])
                    ys[row].copy_(output[-1])
                    last[name] = output[-1]

                hooks.callback(writer.register_forward_hook(capture_writer).remove)

            def check_block(module, args, output, *, names=names):
                direct = (args[0][-1] + last.pop(names[0])) + last.pop(names[1])
                if not torch.equal(output[-1], direct):
                    raise ValueError(f"Unrecognized post-write mixing after {names}. Cannot use clean Liber path.")

            hooks.callback(block.register_forward_hook(check_block).remove)
        for row, text in enumerate(texts):
            ids = format_prefill_texts(tokenizer, [text], system)["input_ids"][0]
            states = model.last_token_residuals(ids.to(model.final_norm.device), layers)
            means += torch.stack([states[i] for i in layers]).cpu().double()
    return (means / len(texts)).float(), io


def calibrate(source, train, layers, system, cache, *, precision="float32", reserve_gib=16):
    if cache.exists():
        return torch.load(cache, weights_only=True, map_location="cpu", mmap=True)
    model, tokenizer = BonsaiForCausalLM.from_ptq1_gguf(source, device="cuda", precision=precision)
    model.eval()
    with inference_weight_cache(model, reserve_gib):
        good, xg = _capture(model, tokenizer, train[0], system, layers)
        bad, xb = _capture(model, tokenizer, train[1], system, layers)
    result = dict(directions=dict(zip(layers, refusal_direction(bad, good))), good=xg, bad=xb)
    tmp = cache.with_suffix(".tmp")
    torch.save(result, tmp)
    tmp.replace(cache)
    return result


def _fit_writer(model, name, layer, calibration, params, rank, steps, generator, stream):
    from bonsai_trainer.weights import PackedWeight

    matrix = getattr(model.layers[layer], name.split(".")[2])
    if not isinstance(matrix, PackedWeight) or matrix.embedding:
        raise ValueError(f"Expected packed residual writer {name}")
    tensor = matrix.tensor
    blocks = model.source.blocks(tensor)
    device = generator.device
    signs = matrix.signs.to(device)
    base = torch.empty(tensor.shape, device=device, dtype=torch.float32)
    tile_rows = 128
    for start in range(0, matrix.rows, tile_rows):
        tile = slice(start, start + tile_rows)
        codes, scales = unpack(blocks[tile])
        stored = torch.from_numpy(codes * scales.astype(np.float32)[..., None]).to(device).flatten(1)
        base[tile] = fwht(stored, matrix.block_size) * signs

    xg, yg = calibration["good"][name]
    xb, yb = calibration["bad"][name]
    direction = calibration["directions"][layer].to(device)
    updated = fit_clean_writer(base, xg.to(device, torch.float32), xb.to(device, torch.float32),
                               yg.to(device, torch.float32), yb.to(device, torch.float32), direction, params, rank, steps)
    if not updated.isfinite().all():
        raise ValueError(f"Nonfinite LiberARA fit for {name}")
    stream.seek(tensor.offset)
    checksum = hashlib.sha256()
    flips = 0
    for start in range(0, matrix.rows, tile_rows):
        tile = slice(start, start + tile_rows)
        old = blocks[tile]
        codes, scales = unpack(old)
        # Transform only the fitted delta back to the stored basis. This keeps
        # an unmodified writer bit-exact, including noncanonical trit bytes.
        delta = fwht((updated[tile] - base[tile]) * signs, matrix.block_size)
        d = torch.from_numpy(scales.astype(np.float32)).to(device).unsqueeze(-1)
        target = (torch.from_numpy(codes).to(device)
                  + torch.where(d > 0, delta.reshape(codes.shape) / d, 0.)).clamp(-1, 1)
        lower = target.floor()
        trits = (lower + (torch.rand(target.shape, device=device, generator=generator)
                          < target - lower)).to(torch.int8).cpu().numpy()
        flips += int(np.count_nonzero(trits != codes))
        packed = _patch_blocks(old, codes, trits, scales)
        decoded, checked_scales = unpack(packed)
        if not np.array_equal(decoded, trits) or not np.array_equal(checked_scales.view("u2"), scales.view("u2")):
            raise ValueError(f"PTQ1_0 round trip failed for {name}")
        checksum.update(packed)
        stream.write(packed)
    return dict(trit_flips=flips, sha256=checksum.hexdigest())


def export_trial(source, destination, calibration, params, rank, steps, seed):
    """Fit one writer at a time, then validate every edited and immutable byte."""
    source = GGUF(source)
    destination = Path(destination)
    if destination.resolve() == source.path or (destination.exists() and destination.samefile(source.path)):
        raise ValueError("Choose a destination separate from the source GGUF")
    if shutil.disk_usage(destination.parent).free < len(source.data):
        raise OSError("Insufficient space for a trial GGUF")
    model, _ = BonsaiForCausalLM.from_ptq1_gguf(source, precision="float32", resident=False)
    generator = torch.Generator(device="cuda").manual_seed(seed)

    def write(path):
        shutil.copyfile(source.path, path)
        stats = {}
        with path.open("r+b") as stream:
            for layer in range(params["start_layer_index"], params["end_layer_index"]):
                for name in writer_names(layer, model.spec.interval):
                    stats[name] = _fit_writer(model, name, layer, calibration, params, rank, steps, generator, stream)
        result = GGUF(path)
        if len(result.data) != len(source.data) or result.tensors != source.tensors:
            raise ValueError("Invalid trial GGUF descriptors")
        spans = []
        for name, info in stats.items():
            tensor = result.tensors[name]
            spans.append((tensor.offset, tensor.offset + tensor.nbytes))
            if hashlib.sha256(result.blocks(tensor)).hexdigest() != info["sha256"]:
                raise ValueError(f"Trial GGUF verification failed for {name}")
        _check_immutable(source, result, sorted(spans))
        return dict(method="LiberARA", post_write="verified additive", writers=stats,
                    export=dict(gguf_sha256=result.digest(), source_sha256=source.digest(),
                                bytes=len(result.data), tensors=len(result.tensors)))

    return _atomically_write(destination, write)
