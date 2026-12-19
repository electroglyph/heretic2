# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

import os
from contextlib import contextmanager
from functools import partial
from unittest.mock import patch

import torch


def measure_writers(model, prompts, *, batch_size):
    from .common import measure_writers as measure

    return measure(
        model,
        prompts,
        batch_size=batch_size,
        expected=model.model.config.num_hidden_layers,
    )


@contextmanager
def load_model(config, *, seed):
    import torch
    from transformers import AutoConfig, set_seed

    from heretic.config import InitOnlySettings
    from heretic.model import Model
    from heretic.modifiers.raven import writers

    settings = InitOnlySettings.model_validate(config)
    layout = AutoConfig.from_pretrained(settings.model, revision=settings.model_commit)
    if layout.model_type != "minicpm5_moe":
        raise ValueError("Expected a MiniCPM5 MoE checkpoint")
    set_seed(seed)
    with torch.no_grad(), patch.dict(os.environ, USE_HUB_KERNELS="NO"):
        model = Model(settings)
        model.model.eval()
        tokenizer = model.tokenizer
        tokenizer.apply_chat_template = partial(
            tokenizer.apply_chat_template, enable_thinking=False
        )
        model.writers = writers(model)
        if len(model.writers) != layout.num_hidden_layers:
            raise ValueError("Incomplete MiniCPM5 attention writer coverage")
        yield settings, model


class Local:
    def __init__(self, settings, *, model_path, temperature, top_p):
        import transformers

        self.temperature, self.top_p = temperature, top_p
        self.settings = settings
        self.model = transformers.AutoModelForCausalLM.from_pretrained(
            model_path, local_files_only=True, dtype=torch.bfloat16, device_map="cuda"
        ).eval()
        self.tokenizer = transformers.AutoTokenizer.from_pretrained(
            model_path, local_files_only=True
        )
        self.tokenizer.padding_side = "left"
        self.cache = {}

    def get_layers(self):
        return self.model.model.layers

    def batch(self, prompts):
        key = tuple((p.system, p.user) for p in prompts)
        if key not in self.cache:
            texts = [
                self.tokenizer.apply_chat_template(
                    [
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                for system, user in key
            ]
            self.cache[key] = self.tokenizer(
                texts, add_special_tokens=False, padding=True, return_tensors="pt"
            )
        return {k: v.cuda() for k, v in self.cache[key].items()}

    def draw(self, prompts, seed, length):
        batch = self.batch(prompts)
        with torch.random.fork_rng():
            torch.manual_seed(seed)
            out = self.model.generate(
                **batch,
                max_new_tokens=length,
                do_sample=True,
                temperature=self.temperature,
                top_p=self.top_p,
                top_k=0,
                repetition_penalty=1.0,
                use_cache=True,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.model.generation_config.eos_token_id,
            )
        return out[:, batch["input_ids"].size(1) :]

    def logits(self, prompts):
        return (
            self.model(**self.batch(prompts), use_cache=False, logits_to_keep=1)
            .logits[:, 0]
            .float()
            .log_softmax(-1)
        )


def restore_offline_fit(mod, info, f, plan=None):
    from heretic.modifiers import raven

    mod.modules = raven.writers(mod.local)
    mod.snapshots, mod.factors, mod.bank, mod.preservation_bank = {}, {}, {}, {}
    mod.norms = {i: float(m.weight.float().norm()) for i, m in mod.modules.items()}
    mod.stream_fit = None
    mod.prompt_hashes = info["cal"]
    mod.bases = {s: f.get_tensor(f"basis.{s}") for s in info["discovery"]["sources"]}
    mod.guard, mod.target, mod.probes, mod.directions = {}, {}, {}, {}
    for i in mod.modules:
        mod.guard[i] = f.get_tensor(f"guard.{i}").flatten(0, 1)
        mod.target[i] = f.get_tensor(f"b.x.{i}")
        mod.probes[i] = f.get_tensor(f"p.x.{i}")
    # Load only source/ridge combinations requested by this calibration or replay.
    specs = [row["parameters"] for row in info["discovery"]["nominees"]]
    specs.extend(spec for spec in (plan or {}).values() if spec)
    requested = {(spec["source"], spec["ridge"]) for spec in specs}
    keys = set(f.keys())
    for src, ridge in sorted(requested):
        for i in mod.modules:
            suffix = f"{src}.{ridge}.{i}"
            if f"bank.{suffix}" in keys:
                mod.bank[src, ridge, i] = f.get_tensor(f"bank.{suffix}")
            for mode in (1, 2):
                key = f"fit.{mode}.{suffix}"
                if key in keys:
                    mod.preservation_bank[mode, src, ridge, i] = f.get_tensor(key)
