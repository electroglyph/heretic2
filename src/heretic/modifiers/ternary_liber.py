"""LiberARA's additive-writer path for the rotated, dense PTQ1_0 Bonsai backend."""

import errno
import fcntl
import hashlib
import shutil
from contextlib import ExitStack, contextmanager
from functools import lru_cache, partial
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


def _frozen_projection(matrix, x, *, rotated=False):
    """Inference-only equivalent of PackedWeight.forward using vmap-compatible ops."""
    hidden = x if rotated else matrix.rotate(x)
    hidden = hidden.to(matrix.compute_dtype)
    outputs = []
    for start, end in matrix.tiles():
        weight = matrix.tile(start, end, hidden.device, None, None)
        outputs.append(torch.nn.functional.linear(hidden, weight))
    return (outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=-1)).float()


def token_rows(tokenizer, texts, system):
    encoded = format_prefill_texts(tokenizer, texts, system)
    return [ids[mask.bool()] for ids, mask in zip(encoded["input_ids"], encoded["attention_mask"], strict=True)]


def embed_rows(model, sequences):
    """Gather frozen PTQ1_0 embedding rows on CUDA and apply their inverse rotation."""
    from torch.nn.utils.rnn import pad_sequence

    matrix = model.embed_tokens
    device = model.final_norm.device
    if device.type != "cuda":
        return pad_sequence([matrix(ids.to(device)) for ids in sequences], batch_first=True)
    # Limit temporary dequantization buffers to one prompt during prefill.
    # Decode inputs have one token per prompt, so they can share one gather.
    from bonsai_trainer.kernels import dequant
    packed = matrix._packed_slice(0, matrix.rows, device)

    def lookup(ids):
        blocks = packed.index_select(0, ids.to(device))
        return fwht(dequant(blocks, torch.float32), matrix.block_size) * matrix.signs

    if all(len(row) == 1 for row in sequences):
        return lookup(torch.cat(sequences)).unsqueeze(1)
    return pad_sequence([lookup(row) for row in sequences], batch_first=True)


def batch_forward(model, sequences, capture_layers=(), record=None):
    """Right padding is causal. Gather each row's last real position before scoring or capture."""
    from bonsai_trainer.graph import rms

    device = model.final_norm.device
    lengths = [len(ids) for ids in sequences]
    if not lengths or min(lengths) < 1 or max(lengths) > model.spec.context:
        raise ValueError("Expected nonempty prompts within the model context")
    x = embed_rows(model, sequences)
    angles = torch.arange(x.shape[1], device=device)[:, None] * model.rope_freq
    last = torch.tensor(lengths, device=device) - 1
    rows = torch.arange(len(sequences), device=device)
    stop = max(capture_layers) if capture_layers else len(model.layers) - 1
    for li, block in enumerate(model.layers):
        if li in capture_layers:
            names = writer_names(li, model.spec.interval)
            writers = [getattr(block, name.split(".")[2]) for name in names]

            def forward_capture(hidden, index):
                samples = []

                def sample(module, args, out):
                    samples.extend((args[0].index_select(0, index)[0], out.index_select(0, index)[0]))

                with ExitStack() as hooks:
                    for writer in writers:
                        hooks.callback(writer.register_forward_hook(sample).remove)
                    result = block(hidden, angles)
                return result, tuple(samples)

            previous = x[rows, last]
            x, samples = torch.vmap(forward_capture)(x, last[:, None])
            residual = x[rows, last]
            if not torch.equal(residual, previous + samples[1] + samples[3]):
                raise ValueError(f"Unrecognized post-write mixing after {names}")
            record(li, names, samples, residual)
        else:
            x = torch.vmap(block, in_dims=(0, None))(x, angles)
        if li == stop:
            break
    if record is None:
        return model.lm_head(rms(x[rows, last], model.final_norm, model.spec.eps))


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
            matrix.forward = partial(_frozen_projection, matrix)
            cleanup.callback(delattr, matrix, "forward")
            size = matrix.rows * matrix.width * matrix.compute_dtype.itemsize
            if allocated + size <= budget:
                matrix.tile = lru_cache(maxsize=None)(matrix.tile)
                cleanup.callback(delattr, matrix, "tile")
                allocated += size
        print(f"Inference weight cache: up to {allocated / (1 << 30):.1f} GiB on {device}", flush=True)
        yield


@torch.inference_mode()
def _capture(model, tokenizer, texts, system, layers, batch_size):
    io = {}
    sums = {li: torch.zeros(model.spec.hidden, dtype=torch.float64) for li in layers}

    def record(li, names, samples, residual):
        sums[li] += residual.double().sum(0).cpu()
        for name, x, y in zip(names, samples[::2], samples[1::2], strict=True):
            if name not in io:
                io[name] = (torch.empty(len(texts), x.shape[-1], dtype=torch.bfloat16),
                            torch.empty(len(texts), y.shape[-1], dtype=torch.bfloat16))
            xs, ys = io[name]
            xs[start:start + len(x)].copy_(x)
            ys[start:start + len(y)].copy_(y)

    for start in range(0, len(texts), batch_size):
        ids = token_rows(tokenizer, texts[start:start + batch_size], system)
        batch_forward(model, ids, layers, record)
    return (torch.stack([sums[li] for li in layers]) / len(texts)).float(), io


def calibrate(source, train, layers, system, cache, *, precision="float32", reserve_gib=16, batch_size=1):
    if cache.exists():
        return torch.load(cache, weights_only=True, map_location="cpu", mmap=True)
    model, tokenizer = BonsaiForCausalLM.from_ptq1_gguf(source, device="cuda", precision=precision)
    model.eval()
    with inference_weight_cache(model, reserve_gib):
        good, xg = _capture(model, tokenizer, train[0], system, layers, batch_size)
        bad, xb = _capture(model, tokenizer, train[1], system, layers, batch_size)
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
    model = source if isinstance(source, BonsaiForCausalLM) else BonsaiForCausalLM(
        source, precision="float32", resident=False)
    source = model.source
    destination = Path(destination)
    if destination.resolve() == source.path or (destination.exists() and destination.samefile(source.path)):
        raise ValueError("Choose a destination separate from the source GGUF")
    if shutil.disk_usage(destination.parent).free < len(source.data):
        raise OSError("Insufficient space for a trial GGUF")
    generator = torch.Generator(device="cuda").manual_seed(seed)

    def write(path):
        # Linux FICLONE shares unchanged extents when both paths support reflinks.
        with source.path.open("rb") as original, path.open("wb") as candidate:
            try:
                fcntl.ioctl(candidate.fileno(), 0x40049409, original.fileno())
            except OSError as error:
                if error.errno not in {errno.EOPNOTSUPP, errno.EXDEV, errno.ENOTTY, errno.EINVAL,
                                       errno.ENOSYS, errno.EPERM}:
                    raise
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
