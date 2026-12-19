# SPDX-License-Identifier: AGPL-3.0-or-later
"""Batched generation for decoders with per-layer caches and last-token logits."""

from types import SimpleNamespace

import torch
from transformers import BatchEncoding, TopKLogitsWarper, TopPLogitsWarper

from heretic.model import Model


class RavenModel(Model):
    supports_system_role = True
    processor = None

    def __init__(self, settings, decoder, tokenizer):
        self.settings, self.model, self.tokenizer = settings, decoder, tokenizer
        from .properties import prepare_decoder

        prepare_decoder(self)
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

    def batch(self, prompts):
        return self._inputs(prompts)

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
