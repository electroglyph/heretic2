# SPDX-License-Identifier: AGPL-3.0-or-later
"""Load and export consolidated hybrid decoder checkpoints with Tekken tokenization."""

import json
import shutil
from contextlib import ExitStack, contextmanager
from pathlib import Path

import torch
from safetensors import safe_open
from transformers import set_seed

from .hybrid_decoder import Decoder
from .native_generation import RavenModel
from .tekken import Tokenizer

INDEX = "consolidated.safetensors.index.json"


@contextmanager
def load_model(config, *, seed, prefill_closed_thinking=False):
    from huggingface_hub import snapshot_download

    from heretic.config import InitOnlySettings

    settings = InitOnlySettings.model_validate(config)
    set_seed(seed)
    root = Path(
        snapshot_download(
            settings.model,
            revision=settings.model_commit,
            max_workers=1,
            allow_patterns=[
                "consolidated*.safetensors",
                INDEX,
                "params.json",
                "tekken.json",
                "LICENSE*",
            ],
        )
    )
    mapping = json.loads((root / INDEX).read_text())["weight_map"]
    params = json.loads((root / "params.json").read_text())
    tokenizer = Tokenizer(
        root / "tekken.json", prefill_closed_thinking=prefill_closed_thinking
    )
    with torch.no_grad(), ExitStack() as stack:
        shards = {
            file: stack.enter_context(
                safe_open(root / file, framework="pt", backend="pread")
            )
            for file in set(mapping.values())
        }

        def read(key):
            return shards[mapping[key]].get_tensor(key).to("cuda")

        decoder = Decoder(params, read).eval().requires_grad_(False)
    decoder.source = root
    with torch.no_grad():
        yield settings, RavenModel(settings, decoder, tokenizer)


def _scales(weight, width):
    peak = weight.float().reshape(len(weight), -1, width).abs().amax(-1)
    return torch.exp2(torch.ceil(torch.log2(peak.clamp_min(1e-30) / 448)))


def stage_raven_weights(directory, model, modifier, settings, *, token):
    """Patch BF16 masters and their block scales without rewriting packed experts."""
    root, out = model.source, Path(directory)
    mapping = json.loads((root / INDEX).read_text())["weight_map"]
    width = json.loads((root / "params.json").read_text())["quantization"][
        "block_size_in"
    ]
    edits = {}
    for module in model.modules():
        key = getattr(module, "native_key", None)
        if key and module.weight in modifier.snapshots:
            data = module.weight.detach().cpu().contiguous()
            if not torch.isfinite(data).all():
                raise ValueError(f"Nonfinite native writer {key}")
            edits[key] = module.weight.detach()
            scale = key.removesuffix("weight") + "qscale_weight"
            if scale in mapping:
                old = modifier.snapshots[module.weight].cpu()
                changed = (old != data).view(len(old), -1, width).any(-1)
                with safe_open(root / mapping[scale], framework="pt") as src:
                    edits[scale] = torch.where(
                        changed, _scales(data, width), src.get_tensor(scale)
                    )
    if not modifier.snapshots or sum(k.endswith(".weight") for k in edits) != len(
        modifier.snapshots
    ):
        raise ValueError("Could not map all edited projections to consolidated shards")
    for file in (INDEX, "params.json", "tekken.json"):
        shutil.copyfile(root / file, out / file)
    for path in root.glob("LICENSE*"):
        shutil.copyfile(path, out / path.name)
    for file in sorted(set(mapping.values())):
        target = out / file
        shutil.copyfile(root / file, target)
        changed = [k for k in edits if mapping[k] == file]
        if not changed:
            continue
        with (
            target.open("r+b") as stream,
            safe_open(root / file, framework="pt", backend="pread") as src,
        ):
            length = int.from_bytes(stream.read(8), "little")
            header = json.loads(stream.read(length))
            for key in changed:
                tensor = src.get_tensor(key)
                data = edits[key].cpu().contiguous()
                if tensor.shape != data.shape or tensor.dtype != data.dtype:
                    raise ValueError(f"Native layout changed for {key}")
                stream.seek(8 + length + header[key]["data_offsets"][0])
                stream.write(data.view(torch.uint8).numpy())
        with safe_open(target, framework="pt", backend="pread") as result:
            for key in changed:
                if not torch.equal(result.get_tensor(key), edits[key].cpu()):
                    raise RuntimeError(f"Native export mismatch for {key}")


def complete_model(api, repo, files, revision):
    if not {INDEX, "params.json", "tekken.json"} <= set(files):
        return False
    path = api.hf_hub_download(repo, INDEX, revision=revision)
    return set(json.loads(Path(path).read_text())["weight_map"].values()) <= set(files)
