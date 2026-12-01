"""Exercise both LiberARA basis changes independently of the model forward."""

import io
from types import SimpleNamespace

import numpy as np
import pytest
import torch

pytest.importorskip("bonsai_trainer")
from bonsai_trainer.codec import pack, unpack
from bonsai_trainer.weights import PackedWeight
from heretic.modifiers import ternary_liber


def test_logical_atoms_and_stored_trit_update(monkeypatch):
    rng = np.random.default_rng(33)
    codes = rng.integers(-1, 2, (4, 2, 128), dtype=np.int8)
    scales = np.full((4, 2), .25, dtype="<f2")
    scales[0, 0] = 0
    blocks = pack(codes, scales)
    source = SimpleNamespace(blocks=lambda _: blocks)
    tensor = SimpleNamespace(shape=(4, 256), offset=0)
    signs = torch.from_numpy(rng.choice([-1., 1.], size=256).astype("f4"))
    writer = PackedWeight(source, tensor, signs, 4, train_codes=False, train_scales=False,
                          compute_dtype=torch.float32, tile_rows=4, resident=False)
    name = "blk.0.ffn_down.weight"
    model = SimpleNamespace(source=source, layers=[SimpleNamespace(ffn_down=writer)])
    x = torch.randn(3, 256)
    y = writer(x).detach()
    captures = dict(good={name: (x, y)}, bad={name: (x, y)}, directions={0: torch.ones(4)})

    def invert(base, xg, xb, yg, yb, *args):
        torch.testing.assert_close(xg @ base.T, yg)
        return -base

    monkeypatch.setattr(ternary_liber, "fit_clean_writer", invert)
    stream = io.BytesIO()
    stats = ternary_liber._fit_writer(model, name, 0, captures, {}, 2, 1, torch.Generator(), stream)
    trits, deltas = unpack(np.frombuffer(stream.getvalue(), np.uint8).reshape(blocks.shape))
    expected = np.where(scales[..., None] > 0, -codes, codes)
    np.testing.assert_array_equal(trits, expected)
    np.testing.assert_array_equal(deltas, scales)
    assert stats["trit_flips"] == np.count_nonzero(codes != expected)


def test_inference_cache_budget_and_lifetime(monkeypatch):
    blocks = pack(np.ones((4, 1, 128), dtype=np.int8), np.ones((4, 1), dtype="<f2"))
    source = SimpleNamespace(data=b"", blocks=lambda _: blocks)
    writer = PackedWeight(source, SimpleNamespace(shape=(4, 128)), torch.ones(128), 4,
                          train_codes=False, train_scales=False, compute_dtype=torch.bfloat16,
                          tile_rows=4, resident=False)
    model = SimpleNamespace(modules=lambda: [writer], source=source, final_norm=torch.zeros(1))
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (1024, 1024))
    x = torch.randn(3, 128)
    expected = writer(x)
    with ternary_liber.inference_weight_cache(model, 0):
        torch.testing.assert_close(writer(x), expected, rtol=0, atol=0)
        torch.testing.assert_close(writer(x), expected, rtol=0, atol=0)
        assert writer.tile.cache_info().hits == 1
    assert "tile" not in vars(writer)
    with ternary_liber.inference_weight_cache(model, 1):
        assert "tile" not in vars(writer)
