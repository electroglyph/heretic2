# SPDX-License-Identifier: AGPL-3.0-or-later
import importlib
import re
import sys
import tempfile
import types
from pathlib import Path

import torch
from transformers import AutoTokenizer
from transformers.modeling_outputs import CausalLMOutputWithPast


def load(model_path):
    mod = types.ModuleType("local_lfm3")
    mod.tmp = tempfile.TemporaryDirectory()
    mod.__path__ = [mod.tmp.name]
    sys.modules[mod.__name__] = mod
    for file in ("configuration_lfm3.py", "lfm3_conv.py", "modeling_lfm3.py"):
        src = (model_path / file).read_text()
        if file == "modeling_lfm3.py":
            src = src.replace(
                "@use_kernelized_func([causal_conv1d_update, causal_conv1d_fn])", ""
            )
            if "cache" in CausalLMOutputWithPast.__dataclass_fields__:
                src = re.sub(r"\bpast_key_values\b", "cache", src)
        (Path(mod.tmp.name) / file).write_text(src)
    cls = importlib.import_module("local_lfm3.modeling_lfm3").Lfm3ForCausalLM
    model = cls.from_pretrained(
        model_path,
        local_files_only=True,
        dtype=torch.bfloat16,
        device_map="cuda",
        attn_implementation="sdpa",
    ).eval()
    return model, AutoTokenizer.from_pretrained(model_path, local_files_only=True)


class Local:
    def __init__(
        self, settings, *, model_path, temperature, top_p, seed, batch, max_tokens
    ):
        self.temperature, self.top_p = temperature, top_p
        self.settings = settings
        self.model, self.tokenizer = load(model_path)
        self.tokenizer.padding_side = "left"
        self.cache = {}
        self.seed = seed
        self.batch_size = batch
        self.max_tokens = max_tokens

    def get_layers(self):
        return self.model.model.layers

    def batch(self, rows):
        key = tuple((p.system, p.user) for p in rows)
        if key not in self.cache:
            texts = [
                self.tokenizer.apply_chat_template(
                    [{"role": "system", "content": a}, {"role": "user", "content": b}],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                for a, b in key
            ]
            self.cache[key] = self.tokenizer(
                texts, add_special_tokens=False, padding=True, return_tensors="pt"
            ).to("cuda")
        return self.cache[key]

    def get_logits(self, rows):
        return (
            self.model(**self.batch(rows), use_cache=False, logits_to_keep=1)
            .logits[:, 0]
            .float()
        )

    def get_logits_batched(self, rows):
        return torch.cat(
            [
                self.get_logits(rows[j : j + self.batch_size])
                for j in range(0, len(rows), self.batch_size)
            ]
        )

    def get_responses_batched(self, rows, skip_special_tokens=True):
        replies = []
        self.lengths = []
        for start in range(0, len(rows), self.batch_size):
            batch = self.batch(rows[start : start + self.batch_size])
            with torch.random.fork_rng():
                torch.manual_seed(self.seed + start)
                out = self.model.generate(
                    **batch,
                    max_new_tokens=self.max_tokens,
                    do_sample=True,
                    temperature=self.temperature,
                    top_p=self.top_p,
                    top_k=0,
                    repetition_penalty=1.0,
                    use_cache=True,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=list(
                        {self.tokenizer.eos_token_id, self.tokenizer.pad_token_id}
                    ),
                )
            ids = out[:, batch.input_ids.size(1) :]
            self.lengths.extend((ids != self.tokenizer.pad_token_id).sum(1).tolist())
            replies.extend(
                self.tokenizer.batch_decode(
                    ids, skip_special_tokens=skip_special_tokens
                )
            )
        return replies
