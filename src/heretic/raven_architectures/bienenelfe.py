# SPDX-License-Identifier: AGPL-3.0-or-later
from .common import load_text_decoder, measure_decoder_writers as measure_writers

__all__ = ["load_model", "measure_writers"]


def load_model(config, *, seed, reasoning_effort):
    return load_text_decoder(config, seed=seed, reasoning_effort=reasoning_effort)
