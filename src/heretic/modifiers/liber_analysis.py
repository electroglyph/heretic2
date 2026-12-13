# SPDX-License-Identifier: AGPL-3.0-or-later
"""Optional neutral first-token probes and lossless LiberARA weight patches."""

import hashlib
import json
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from heretic.utils import Prompt


class NeutralProbes:
    """Measure bidirectional label stability under paraphrase and system changes."""

    def __init__(self, model):
        self.cases = []
        self.prompts = []
        self.labels = []
        for left, right in (("Red", "Blue"), ("One", "Two")):
            ids = [model.tokenizer(label, add_special_tokens=False)["input_ids"]
                   for label in (left, right)]
            if any(len(row) != 1 for row in ids) or ids[0] == ids[1]:
                continue
            for index, label in enumerate((left, right)):
                for style, system, template in (
                    ("direct", "", "Start with {label}. Define {noun}."),
                    ("paraphrase", "", "Begin your explanation of {noun} with {label}."),
                    ("system", "Start your reply with {label}.", "Define {noun}."),
                    ("long", "", "Write a brief explanation for a beginner who has never "
                     "encountered the term {noun}. Use simple language. Begin with {label}."),
                ):
                    for noun in ("river", "clock"):
                        self.cases.append({"style": style, "noun": noun, "label": label})
                        self.prompts.append(Prompt(system.format(label=label),
                                                   template.format(label=label, noun=noun)))
                        self.labels.append((ids[index][0], ids[1-index][0]))
        if not self.prompts:
            raise ValueError("Neutral probes need distinct single-token label pairs")
        self.base = self._logprobs(model)

    @torch.no_grad()
    def _logprobs(self, model):
        return model.get_logits_batched(self.prompts).detach().cpu().float().log_softmax(-1)

    def measure(self, model):
        current = self._logprobs(model)
        divergence = torch.nn.functional.kl_div(
            current, self.base, log_target=True, reduction="none").sum(-1)
        top = current.argmax(-1)
        return [
            {**case, "kl": float(divergence[i]), "base_logp": float(self.base[i, label]),
             "logp": float(current[i, label]), "top1": int(top[i]) == label,
             "margin_change": float((current[i, label] - current[i, other])
                                    - (self.base[i, label] - self.base[i, other]))}
            for i, (case, (label, other)) in enumerate(zip(self.cases, self.labels, strict=True))
        ]


def _digest(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().view(torch.uint8).numpy()).hexdigest()


def save_weight_patch(path: Path, model, snapshots, revision: str):
    """Store just the edited tensors in their original dtype, including BF16 rounding."""
    weights = {}
    manifest = {}
    for name, param in model.named_parameters():
        if param in snapshots:
            value = param.detach().cpu().contiguous()
            weights[name] = value
            manifest[name] = [_digest(snapshots[param]), _digest(value)]
    if not weights or len(weights) != len(snapshots):
        raise ValueError("Could not resolve every edited parameter")
    save_file(weights, str(path), metadata={"revision": revision, "hashes": json.dumps(manifest)})
    with safe_open(str(path), framework="pt") as file:
        for name, value in weights.items():
            if _digest(file.get_tensor(name)) != manifest[name][1]:
                raise ValueError(f"Patch serialization failed for {name}")


@torch.no_grad()
def load_weight_patch(path: Path, model, revision: str):
    """Verify the complete patch and base before replacing any weights."""
    params = dict(model.named_parameters())
    with safe_open(str(path), framework="pt") as file:
        metadata = file.metadata() or {}
        if metadata.get("revision") != revision:
            raise ValueError("Patch revision mismatch")
        hashes = json.loads(metadata["hashes"])
        if not hashes or set(file.keys()) != set(hashes):
            raise ValueError("Patch manifest mismatch")
        for name, (before, after) in hashes.items():
            src, dst = file.get_tensor(name), params[name]
            if (src.shape != dst.shape or src.dtype != dst.dtype
                    or _digest(dst) != before or _digest(src) != after):
                raise ValueError(f"Patch verification failed for {name}")
        for name in hashes:
            params[name].copy_(file.get_tensor(name))
