# SPDX-License-Identifier: AGPL-3.0-or-later
"""Local text inference and replay of saved Raven calibration panels."""

import torch


def load_text(model_path):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model = AutoModelForCausalLM.from_pretrained(
        model_path, local_files_only=True, dtype=torch.bfloat16, device_map="cuda"
    ).eval()
    return model, AutoTokenizer.from_pretrained(model_path, local_files_only=True)


class Local:
    def __init__(
        self,
        settings,
        *,
        model_path,
        temperature,
        top_p,
        loader=load_text,
        seed=0,
        batch=None,
        max_tokens=None,
        template_options=None,
    ):
        self.temperature, self.top_p = temperature, top_p
        self.settings = settings
        self.model, self.tokenizer = loader(model_path)
        self.template_options = template_options or {}
        self.tokenizer.padding_side = "left"
        self.cache = {}
        self.seed = seed
        self.batch_size = batch or settings.batch_size
        self.max_tokens = max_tokens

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
                    **self.template_options,
                )
                for system, user in key
            ]
            self.cache[key] = self.tokenizer(
                texts, add_special_tokens=False, padding=True, return_tensors="pt"
            )
        return {k: v.to(self.model.device) for k, v in self.cache[key].items()}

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
            ids = self.draw(
                rows[start : start + self.batch_size],
                self.seed + start,
                self.max_tokens,
                eos=list(
                    dict.fromkeys(
                        [self.tokenizer.eos_token_id, self.tokenizer.pad_token_id]
                    )
                ),
            )
            self.lengths.extend((ids != self.tokenizer.pad_token_id).sum(1).tolist())
            replies.extend(
                self.tokenizer.batch_decode(
                    ids, skip_special_tokens=skip_special_tokens
                )
            )
        return replies

    def draw(self, prompts, seed, length, *, eos=None):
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
                eos_token_id=self.model.generation_config.eos_token_id
                if eos is None
                else eos,
            )
        return out[:, batch["input_ids"].size(1) :]

    def logits(self, prompts):
        return self.get_logits(prompts).log_softmax(-1)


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
