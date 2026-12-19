# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from .ngram import (
    ngram_disk_table as ngram_disk_table,
    resident_placement,
    verify_layout as verify_layout,
)
from .stream_archive import (
    injection_tensors as injection_tensors,
    reconstructed_injection as reconstructed_injection,
    archived_panel as archived_panel,
    gguf_writers as gguf_writers,
)
from .common import restore_fit as restore_fit, write_evidence as write_evidence
from .properties import (
    checkpoint_writers as checkpoint_writers,
    describe_fit as describe_fit,
    fit_options as fit_options,
    search_settings as search_settings,
)


def measure_writers(model, prompts, *, batch_size):
    from .common import measure_writers as measure

    return measure(model, prompts, batch_size=batch_size, expected=None)


@contextmanager
def raven_heretic(
    adapter_receipt: str | None = None,
    disk_dir: Path | None = None,
    resident_export=None,
    *,
    token,
    detail,
    upload_adapter,
):
    """Scope tokenizer, calibration and adapter integration to one pass."""
    from transformers import AutoProcessor, AutoTokenizer

    import heretic.main as heretic_main
    import heretic.model as heretic_model
    from heretic.modifiers.raven_search import RavenSearch

    original_export = heretic_main.obtain_export_strategy
    adapter_error = None

    def load_tokenizer(repo, **kwargs):
        tokenizer = AutoTokenizer.from_pretrained(
            repo, trust_remote_code=True, **(kwargs | {"token": token})
        )
        render = tokenizer.apply_chat_template

        def apply_chat_template(conversation, **options):
            options.pop("strftime_now", None)
            options.setdefault("reasoning_effort", "off")
            return render(conversation, **options)

        tokenizer.apply_chat_template = apply_chat_template
        return tokenizer

    def load_processor(repo, **kwargs):
        return AutoProcessor.from_pretrained(
            repo, trust_remote_code=True, **(kwargs | {"token": token})
        )

    def export(settings, model, modifier):
        nonlocal adapter_error
        if resident_export is not None:
            return resident_export(settings, model, modifier)
        if (
            not isinstance(modifier, RavenSearch)
            or settings.export_strategy != "adapter"
        ):
            return original_export(settings, model, modifier)
        try:
            upload_adapter(
                settings, model, modifier, settings.upload_repo_id, adapter_receipt
            )
        except Exception as exc:
            # Heretic catches errors from its action menu; propagate after run().
            adapter_error = exc
            raise
        return None  # Built-in upload is finished via the adapter path above.

    with (
        resident_placement(disk_dir, detail=detail),
        patch.object(
            heretic_model,
            "AutoTokenizer",
            SimpleNamespace(from_pretrained=load_tokenizer),
        ),
        patch.object(
            heretic_model,
            "AutoProcessor",
            SimpleNamespace(from_pretrained=load_processor),
        ),
        patch.object(heretic_main, "obtain_export_strategy", export),
    ):
        yield
    if adapter_error is not None:
        raise RuntimeError(
            "Could not upload the RavenSearch adapter."
        ) from adapter_error


@contextmanager
def load_model(config, *, disk_directory, verify, check_gpu, runtime):
    import torch
    from transformers import set_seed

    from heretic.config import InitOnlySettings
    from heretic.model import Model

    settings = InitOnlySettings.model_validate(config)
    disk_dir = (
        Path(disk_directory).expanduser().resolve()
        if disk_directory
        and settings.device_map == "auto"
        and verify(settings.model, settings.model_commit)
        else None
    )
    check_gpu()
    set_seed(settings.seed)
    with runtime(disk_dir=disk_dir), torch.no_grad():
        from .properties import prepare_decoder

        model = Model(settings)
        prepare_decoder(model)
        yield settings, model
