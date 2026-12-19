# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

import os
from contextlib import contextmanager
from functools import partial
from unittest.mock import patch


def measure_writers(model, prompts, *, batch_size):
    from .common import measure_writers as measure

    return measure(
        model,
        prompts,
        batch_size=batch_size,
        expected=model.model.config.num_hidden_layers,
    )


@contextmanager
def load_model(config, *, seed, reasoning_effort):
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, set_seed

    from heretic import model as heretic_model
    from heretic.config import InitOnlySettings
    from heretic.modifiers.raven import writers

    settings = InitOnlySettings.model_validate(config)
    layout = AutoConfig.from_pretrained(settings.model, revision=settings.model_commit)
    if layout.model_type != "bienenelfe1":
        raise ValueError("Expected a Bienenelfe-Mini MoE checkpoint")
    set_seed(seed)

    def tokenizer_for_revision(repo, **kwargs):
        tokenizer = AutoTokenizer.from_pretrained(
            repo, **(kwargs | {"revision": settings.model_commit})
        )
        tokenizer.apply_chat_template = partial(
            tokenizer.apply_chat_template, reasoning_effort=reasoning_effort
        )
        return tokenizer

    # Heretic's generic class lookup otherwise consults the default branch.
    # Apply the template option before the model constructor's first generation.
    with (
        torch.no_grad(),
        patch.dict(os.environ, USE_HUB_KERNELS="NO"),
        patch.object(
            heretic_model, "get_model_class", return_value=AutoModelForCausalLM
        ),
        patch.object(heretic_model, "AutoTokenizer") as tokenizer_class,
    ):
        tokenizer_class.from_pretrained.side_effect = tokenizer_for_revision
        model = heretic_model.Model(settings)
        model.model.eval()
        model.writers = writers(model)
        if len(model.writers) != layout.num_hidden_layers:
            raise ValueError("Incomplete Bienenelfe-Mini attention writer coverage")
        yield settings, model
