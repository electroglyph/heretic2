# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import unittest

import pytest
import torch
import torch.linalg as LA


def _dense_output(good_input, W_base, bias, A, B, W_row_norms, preserve):
    # Reference: build the dense effective weight, multiply, then add the bias.
    W_eff = W_base + (B @ A)
    if preserve:
        W_eff = torch.nn.functional.normalize(W_eff, p=2, dim=1) * W_row_norms
    out = good_input @ W_eff.T
    return out if bias is None else out + bias


def _lowrank_output(good_input, W_base, bias, A, B, W_row_norms, preserve):
    # The reformulation used by ARA.modify_model: the base product (computed once,
    # independent of the adapter) plus the rank-r update, rescaled per output row,
    # then the bias.
    product = good_input @ W_base.T
    out = product + (good_input @ A.T) @ B.T
    if preserve:
        eff_row_norms = LA.vector_norm(W_base + (B @ A), dim=1)
        out = out * (W_row_norms.squeeze(1) / eff_row_norms)
    return out if bias is None else out + bias


class LowRankEquivalenceTests(unittest.TestCase):
    def _check(self, preserve: bool, with_bias: bool = False) -> None:
        torch.manual_seed(0)
        d_out, d_in, r, n = 128, 320, 8, 40
        W_base = torch.randn(d_out, d_in, dtype=torch.float64)
        A = torch.randn(r, d_in, dtype=torch.float64) * 0.01
        B = torch.randn(d_out, r, dtype=torch.float64) * 0.01
        good_input = torch.randn(n, d_in, dtype=torch.float64)
        bias = torch.randn(d_out, dtype=torch.float64) if with_bias else None
        W_row_norms = LA.vector_norm(W_base, dim=1, keepdim=True)

        dense = _dense_output(good_input, W_base, bias, A, B, W_row_norms, preserve)
        lowrank = _lowrank_output(good_input, W_base, bias, A, B, W_row_norms, preserve)
        self.assertTrue(
            torch.allclose(dense, lowrank, rtol=1e-9, atol=1e-9),
            msg=f"max abs diff = {(dense - lowrank).abs().max().item():.2e}",
        )

    def test_equivalent_without_row_normalization(self) -> None:
        self._check(preserve=False)

    def test_equivalent_with_row_normalization(self) -> None:
        self._check(preserve=True)

    def test_equivalent_with_bias(self) -> None:
        self._check(preserve=False, with_bias=True)

    def test_equivalent_with_bias_and_row_normalization(self) -> None:
        self._check(preserve=True, with_bias=True)


if __name__ == "__main__":
    unittest.main()


@pytest.mark.parametrize("preserve", [True, False])
def test_standalone_installed_objective(monkeypatch, preserve, tmp_path):
    from copy import deepcopy
    from types import SimpleNamespace

    from peft import PeftModel
    from transformers import LlamaConfig, LlamaForCausalLM

    from heretic.model import Model
    from heretic.modifiers import ara

    torch.manual_seed(7)
    model = Model.__new__(Model)
    model.model = LlamaForCausalLM(
        LlamaConfig(
            vocab_size=16,
            hidden_size=8,
            intermediate_size=12,
            num_hidden_layers=1,
            num_attention_heads=2,
            attention_bias=True,
        )
    ).eval()
    stock = deepcopy(model.model)
    ctx = SimpleNamespace(
        get_model=lambda: model, load_prompts=lambda spec: [[1, 2], [3, 4], [5, 6]]
    )
    model.generate = lambda prompts, **kw: model.model(torch.tensor(prompts))
    settings = SimpleNamespace(seed=7, batch_size=3)
    model.settings = settings
    adapter = ara.ARA(
        settings,
        ara.Settings(
            lora_rank=2,
            n_optimization_steps=1,
            max_iter=4,
            preserve_row_magnitudes=preserve,
        ),
    )
    with torch.no_grad():
        adapter.init(ctx)
    layer = model.get_layer_modules(0)["attn.o_proj"][0]
    x = torch.randn(6, 8)
    y = layer(x).detach()
    adapter.good_module_io[0]["attn.o_proj"][0] = (x, y)
    adapter.bad_module_io[0]["attn.o_proj"][0] = (x + 1, layer(x + 1).detach())
    loss, step = ara.ara_loss, ara.LBFGS.step
    predicted = []

    def record(g, b, ng, nb, p):
        if ng.shape == y.shape and torch.equal(g, y):
            predicted.append(ng.detach())
        return loss(g, b, ng, nb, p)

    def finish(opt, closure):
        result = step(opt, closure)
        closure()
        return result

    monkeypatch.setattr(ara, "ara_loss", record)
    monkeypatch.setattr(ara.LBFGS, "step", finish)
    adapter.modify_model(ctx, ara.Parameters(0, 1, 1.0, 1.0, 0.0, 1))
    assert not torch.allclose(layer(x), y)
    torch.testing.assert_close(layer(x), predicted[-1])
    model.model.save_pretrained(tmp_path)
    merged = PeftModel.from_pretrained(stock, tmp_path).merge_and_unload()
    torch.testing.assert_close(
        merged.model.layers[0].self_attn.o_proj(x), predicted[-1]
    )
    from heretic.modifiers import raven_ara

    outputs = raven_ara._outputs(model)
    w = layer.base_layer.weight
    original = w.detach().clone()
    modifier = SimpleNamespace(snapshots={w: original})
    with torch.no_grad():
        native = original * 1.5
        expected = torch.nn.functional.linear(x, native, layer.base_layer.bias)
        for f in (0.25, 0.75, 1.0, 0.0):
            w.copy_(native)
            raven_ara._mix_weights(modifier, model, dict(outputs), f)
            torch.testing.assert_close(layer(x), torch.lerp(expected, predicted[-1], f))
        w.copy_(original)
    model._zero_lora_weights()
    torch.testing.assert_close(layer(x), y)
