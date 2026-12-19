# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

import os
from contextlib import ExitStack, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch


def stage_raven_weights(directory, model, modifier, settings):
    """Preserve the original packed layout and verify every edited writer."""
    model.packed_q4.export(directory, model.model, modifier.snapshots)


@contextmanager
def load_model(config, *, seed, model_id, ara_experiment, expansion_dir):
    import torch
    from transformers import AutoConfig, set_seed

    from heretic.config import InitOnlySettings
    from heretic.model import Model

    from .properties import feed_forward, prepare_decoder

    settings = InitOnlySettings.model_validate(config)
    from huggingface_hub import snapshot_download

    from .q4_codec import PackedQ4, expand_checkpoint

    layout = AutoConfig.from_pretrained(settings.model, revision=settings.model_commit)
    if (
        getattr(layout, "text_config", None) is None
        or getattr(layout, "vision_config", None) is None
    ):
        raise ValueError("Expected a multimodal decoder with a text backbone")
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
            raise ValueError("Expected a fractional Q4 base checkpoint")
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
                TemporaryDirectory(dir=expansion_dir, prefix="q4-bf16-")
            )
            print(
                "Expanding packed fractional Q4 language and vision weights to BF16...",
                flush=True,
            )
            expand_checkpoint(packed, Path(directory))
            source = settings.model_copy(
                update={"model": directory, "model_commit": None}
            )
        # The fractional Q4 template evaluates strftime_now even when current_date
        # is provided. Transformers serializes a supplied callable to text.
        from transformers import PreTrainedTokenizerBase

        from heretic.model import strftime_fixed_date

        render = PreTrainedTokenizerBase.apply_chat_template

        def dated_chat(tokenizer, *args, **kwargs):
            kwargs.pop("strftime_now", None)
            kwargs["current_date"] = strftime_fixed_date("%Y-%m-%d")
            return render(tokenizer, *args, **kwargs)

        stack.enter_context(
            patch.object(PreTrainedTokenizerBase, "apply_chat_template", dated_chat)
        )
        model = Model(source)
        model.settings = (
            settings  # Keep the original Hub identity in evidence and exports.
        )
        if packed is not None:
            model.packed_q4 = PackedQ4(packed, model.model, stack)
        prepare_decoder(model, layout.text_config.num_hidden_layers)
        if packed is not None:
            for i, layer in enumerate(model.get_layers()):
                targets = [model.writers[i]]
                if ara_experiment:
                    spec = feed_forward(layer, model.writers[i])
                    if spec is not None:
                        targets.append(spec.output)
                        if spec.routed is not None:
                            targets.append(spec.routed)
                if any(
                    not callable(getattr(w, "raven_project", None)) for w in targets
                ):
                    raise ValueError(
                        f"Incomplete fractional Q4 writer coverage at layer {i}"
                    )
        yield settings, model


def replay_export(model, modifier, ctx, parameters):
    model.packed_q4.edited.clear()
    with patch.object(model.packed_q4, "record", True):
        modifier.modify_model(ctx, parameters)


def clear_export(model):
    model.packed_q4.edited.clear()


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
