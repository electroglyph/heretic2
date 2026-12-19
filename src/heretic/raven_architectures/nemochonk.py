# SPDX-License-Identifier: AGPL-3.0-or-later
"""NemoChonk Nano text inference, parallel Raven fits and native merged exports."""

import json
import shutil
from contextlib import ExitStack, contextmanager
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors import safe_open
from transformers import BatchEncoding, TopKLogitsWarper, TopPLogitsWarper, set_seed

from heretic.model import Model
from heretic.modifiers.raven import writers

from .common import measure_writers
from .nemochonk_model import Decoder
from .qwen4 import restore_fit, write_evidence

__all__ = [
    "complete_model",
    "load_model",
    "measure_writers",
    "restore_fit",
    "stage_raven_weights",
    "write_evidence",
]

INDEX = "consolidated.safetensors.index.json"


class _Rendered(str):
    """Preserve control-token identities even if user text contains a delimiter."""


class Tokenizer:
    def __init__(self, path):
        from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

        self.path = path
        self.chat = MistralTokenizer.from_file(str(path))
        self.codec = self.chat.instruct_tokenizer.tokenizer
        self.pad_token_id = self.codec.pad_id
        self.eos_token_id = self.codec.eos_id
        self.chat_template = f"tekken/{self.codec.version}/low"

    def apply_chat_template(self, chats, **kwargs):
        from mistral_common.protocol.instruct.request import ChatCompletionRequest

        results = []
        for messages in chats:
            messages = [m for m in messages if m["role"] != "system" or m["content"]]
            request = ChatCompletionRequest(messages=messages, reasoning_effort="low")
            ids = self.chat.encode_chat_completion(request).tokens
            text = _Rendered(self.decode(ids))
            text.ids = ids
            results.append(text)
        return results

    def __call__(
        self, text, *, return_tensors=None, return_offsets_mapping=False, **kwargs
    ):
        ids = (
            text.ids
            if isinstance(text, _Rendered)
            else self.codec.encode(text, bos=False, eos=False)
        )
        values = {"input_ids": ids}
        if return_offsets_mapping:
            from mistral_common.tokens.tokenizers.base import SpecialTokenPolicy

            pieces = [
                self.codec.id_to_byte_piece(i, SpecialTokenPolicy.KEEP) for i in ids
            ]
            data = b"".join(pieces)
            if data.decode() != text:
                raise ValueError("Tekken control tokens changed during alignment")
            # Partial UTF-8 characters belong to every overlapping token.
            offsets = []
            pos = 0
            for piece in pieces:
                end = pos + len(piece)
                offsets.append(
                    (
                        len(data[:pos].decode(errors="ignore")),
                        len(text) - len(data[end:].decode(errors="ignore")),
                    )
                )
                pos = end
            values["offset_mapping"] = offsets
        return BatchEncoding(
            values, tensor_type=return_tensors, prepend_batch_axis=bool(return_tensors)
        )

    def decode(self, tokens, skip_special_tokens=False, **kwargs):
        from mistral_common.tokens.tokenizers.base import SpecialTokenPolicy

        if torch.is_tensor(tokens):
            tokens = tokens.tolist()
        policy = (
            SpecialTokenPolicy.IGNORE
            if skip_special_tokens
            else SpecialTokenPolicy.KEEP
        )
        return self.codec.decode(tokens, special_token_policy=policy)

    def batch_decode(self, rows, **kwargs):
        return [self.decode(row, **kwargs) for row in rows]

    def get_vocab(self):
        return {
            self.codec.id_to_byte_piece(i): i
            for i in range(self.codec.n_words)
            if not self.codec.is_special(i)
        }

    def save_pretrained(self, directory):
        shutil.copyfile(self.path, Path(directory) / "tekken.json")


class RavenModel(Model):
    parallel_streams = True
    supports_system_role = True
    processor = None

    def __init__(self, settings, decoder, tokenizer):
        self.settings, self.model, self.tokenizer = settings, decoder, tokenizer
        self.writers = writers(self)
        self.model.generation_config = SimpleNamespace(
            eos_token_id=tokenizer.eos_token_id
        )

    def get_layers(self):
        return self.model.model.layers

    def _inputs(self, prompts):
        from .common import sequences

        rows = sequences(self, prompts)
        ids = torch.nn.utils.rnn.pad_sequence(
            rows,
            batch_first=True,
            padding_value=self.tokenizer.pad_token_id,
            padding_side="left",
        )
        lengths = torch.tensor([len(r) for r in rows], device=ids.device)
        mask = torch.arange(ids.size(1), 0, -1, device=ids.device) <= lengths[:, None]
        return BatchEncoding({"input_ids": ids, "attention_mask": mask})

    def get_logits(self, prompts):
        return self.model(**self._inputs(prompts)).cpu()

    def generate(
        self,
        prompts,
        *,
        max_new_tokens,
        do_sample=False,
        temperature=1.0,
        top_p=1.0,
        top_k=0,
    ):
        inputs = self._inputs(prompts)
        ids, mask = inputs.input_ids, inputs.attention_mask
        cache = [{} for _ in self.get_layers()]
        finished = torch.zeros(len(prompts), dtype=torch.bool, device=ids.device)
        output = [ids]
        warpers = []
        if top_k:
            warpers.append(TopKLogitsWarper(top_k))
        if top_p < 1:
            warpers.append(TopPLogitsWarper(top_p))
        for _ in range(max_new_tokens):
            logits = self.model(input_ids=ids, attention_mask=mask, cache=cache)
            if do_sample:
                logits = logits / temperature
                for warp in warpers:
                    logits = warp(None, logits)
                ids = torch.multinomial(logits.softmax(-1), 1)
            else:
                ids = logits.argmax(-1, keepdim=True)
            ids[finished] = self.tokenizer.pad_token_id
            output.append(ids)
            finished |= ids[:, 0] == self.tokenizer.eos_token_id
            if finished.all():
                break
            mask = torch.nn.functional.pad(mask, (0, 1), value=True)
        return inputs, torch.cat(output, dim=1)


@contextmanager
def load_model(config, *, seed):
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
    tokenizer = Tokenizer(root / "tekken.json")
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
        raise ValueError("Could not map all edited NemoChonk projections")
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
