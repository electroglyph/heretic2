# SPDX-License-Identifier: AGPL-3.0-or-later
"""Load a local auto-mapped causal decoder with legacy convolution cache support."""

import importlib
import json
import re
import sys
import tempfile
import types
from pathlib import Path

import torch
from transformers import AutoTokenizer
from transformers.modeling_outputs import CausalLMOutputWithPast


def load(model_path):
    model_path = Path(model_path).resolve()
    config = json.loads((model_path / "config.json").read_text())
    module, name = config["auto_map"]["AutoModelForCausalLM"].rsplit(".", 1)
    if not module.isidentifier() or not name.isidentifier():
        raise ValueError("Expected a local Python module and decoder class")
    filename = module + ".py"
    src = (model_path / filename).read_text()
    # Keep the original sources intact and resolve relative imports from the checkpoint.
    tmp = tempfile.TemporaryDirectory()
    package = types.ModuleType("_raven_" + Path(tmp.name).name)
    package.tmp = tmp
    package.__path__ = [tmp.name, str(model_path)]
    sys.modules[package.__name__] = package
    if "causal_conv1d_update" in src:
        src = src.replace(
            "@use_kernelized_func([causal_conv1d_update, causal_conv1d_fn])", ""
        )
        if "cache" in CausalLMOutputWithPast.__dataclass_fields__:
            src = re.sub(r"\bpast_key_values\b", "cache", src)
    (Path(tmp.name) / filename).write_text(src)
    cls = getattr(importlib.import_module(f"{package.__name__}.{module}"), name)
    model = cls.from_pretrained(
        model_path,
        local_files_only=True,
        dtype=torch.bfloat16,
        device_map="cuda",
        attn_implementation="sdpa",
    ).eval()
    return model, AutoTokenizer.from_pretrained(model_path, local_files_only=True)
