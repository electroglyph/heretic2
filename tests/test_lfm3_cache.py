# SPDX-License-Identifier: AGPL-3.0-or-later
from types import SimpleNamespace

import pytest
from torch import nn

from heretic.model import _adapt_hybrid_cache


class LegacyLfm3(nn.Module):
    config = SimpleNamespace(model_type="renamed", layer_types=["conv", "full_attention"])

    def forward(self, tokens, past_key_values=None, **kwargs):
        history = [] if past_key_values is None else past_key_values
        history.extend(tokens)
        return history


def test_lfm3_keeps_prefill_across_decode_steps():
    model = LegacyLfm3()
    _adapt_hybrid_cache(model)
    cache = model([1, 2], cache=[])
    cache = model([3], cache=cache)
    assert model([4], cache=cache) == [1, 2, 3, 4]
    assert model([5], past_key_values=cache) is cache
    assert model([6], use_cache=False) == [6]
    with pytest.raises(ValueError, match="Conflicting"):
        model([7], cache=cache, past_key_values=[])


def test_native_lfm3_and_other_models_keep_their_cache_api():
    class NativeLfm3(LegacyLfm3):
        def forward(self, tokens, cache=None, **kwargs):
            return cache

    native = NativeLfm3()
    _adapt_hybrid_cache(native)
    cache = [1]
    assert native([2], cache=cache) is cache

    unrelated = LegacyLfm3()
    unrelated.config = SimpleNamespace(model_type="lfm3", layer_types=["full_attention"])
    _adapt_hybrid_cache(unrelated)
    assert unrelated([2], cache=cache) == [2]
