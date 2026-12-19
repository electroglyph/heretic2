# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

import os
from contextlib import ExitStack, contextmanager
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch


def stage_raven_weights(directory, model, modifier, settings):
    """Preserve the original packed layout and verify every edited writer."""
    model.glimmer.export(directory, model.model, modifier.snapshots)


def measure_writers(model, prompts, *, batch_size):
    from .common import measure_writers as measure

    return measure(
        model,
        prompts,
        batch_size=batch_size,
        expected=model.model.config.text_config.num_hidden_layers,
    )


@contextmanager
def load_model(config, *, seed, model_id, ara_experiment, expansion_dir):
    import torch
    from transformers import AutoConfig, set_seed

    from heretic.config import InitOnlySettings
    from heretic.model import Model
    from heretic.modifiers.raven import writers

    settings = InitOnlySettings.model_validate(config)
    from huggingface_hub import snapshot_download

    from heretic.muse_glimmer import PackedGlimmer, expand_checkpoint

    layout = AutoConfig.from_pretrained(settings.model, revision=settings.model_commit)
    if layout.model_type != "muse_glimmer":
        raise ValueError("Expected Muse Glimmer")
    set_seed(seed)
    with (
        ExitStack() as stack,
        torch.no_grad(),
        patch.dict(os.environ, USE_HUB_KERNELS="NO"),
    ):
        source = settings
        packed = None
        if settings.model == model_id and not getattr(
            layout, "quantization_config", None
        ):
            raise ValueError("Expected the packed INT4 Glimmer base")
        if getattr(layout, "quantization_config", None):
            packed = Path(
                snapshot_download(
                    settings.model,
                    revision=settings.model_commit,
                    allow_patterns=[
                        "model*.safetensors",
                        "model.safetensors.index.json",
                        "*.json",
                        "chat_template.jinja",
                        "LICENSE",
                        "USAGE_POLICY.md",
                    ],
                )
            )
            directory = stack.enter_context(
                TemporaryDirectory(dir=expansion_dir, prefix="glimmer-bf16-")
            )
            print(
                "Expanding packed Glimmer language and vision weights to BF16...",
                flush=True,
            )
            expand_checkpoint(packed, Path(directory))
            source = settings.model_copy(
                update={"model": directory, "model_commit": None}
            )
        # The Glimmer template evaluates strftime_now even when current_date
        # is provided. Transformers serializes a supplied callable to text.
        from transformers import PreTrainedTokenizerBase

        from heretic.model import strftime_fixed_date

        render = PreTrainedTokenizerBase.apply_chat_template

        def glimmer_chat(tokenizer, *args, **kwargs):
            kwargs.pop("strftime_now", None)
            kwargs["current_date"] = strftime_fixed_date("%Y-%m-%d")
            return render(tokenizer, *args, **kwargs)

        stack.enter_context(
            patch.object(PreTrainedTokenizerBase, "apply_chat_template", glimmer_chat)
        )
        model = Model(source)
        model.settings = (
            settings  # Keep the original Hub identity in evidence and exports.
        )
        model.model.eval()
        model.raven_response_prefix = True
        model.raven_transform_logits = partial(
            transform_logits, config=model.model.config.text_config
        )
        if packed is not None:
            model.glimmer = PackedGlimmer(packed, model.model, stack)
        model.writers = writers(model)
        if len(model.writers) != layout.text_config.num_hidden_layers:
            raise ValueError("Incomplete Muse Glimmer attention writer coverage")
        if packed is not None:
            for i, layer in enumerate(model.get_layers()):
                targets = [model.writers[i]]
                if ara_experiment:
                    targets.append(layer.mlp.down_proj)
                if any(
                    not callable(getattr(w, "raven_project", None)) for w in targets
                ):
                    raise ValueError(
                        f"Incomplete Glimmer INT4 writer coverage at layer {i}"
                    )
        yield settings, model


def transform_logits(logits, *, config):
    cap = config.final_logit_softcapping
    return ((logits * config.output_multiplier) / cap).tanh() * cap


def replay_export(model, modifier, ctx, parameters):
    model.glimmer.edited.clear()
    with patch.object(model.glimmer, "record", True):
        modifier.modify_model(ctx, parameters)


def clear_export(model):
    model.glimmer.edited.clear()


def complete_model(api, repo, files, revision):
    from .common import complete_model as check

    return check(
        api,
        repo,
        files,
        revision,
        required=(
            "model.safetensors.index.json",
            "packed_quant_config.json",
            "qat_quantization_spec.json",
        ),
    )
