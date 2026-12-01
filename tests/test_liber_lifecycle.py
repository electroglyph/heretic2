import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from heretic.config import ExportStrategy, QuantizationMethod
from heretic.main import obtain_export_strategy
from heretic.modifiers.liber import LiberARA, LiberParameters, Settings
from heretic.modifiers.liber_dense import optimize_sliced_matching


def test_biased_writer_preservation():
    torch.manual_seed(3)
    weight = torch.randn(16, 24)
    x = torch.randn(32, 24)
    bias = torch.randn(16)
    target = x @ weight.T + bias
    edited = optimize_sliced_matching(weight, x, x, target, target, torch.arange(8),
                                      1., 0., 0., 1, 4, 2, bias=bias)
    torch.testing.assert_close(edited, weight)


def test_packed_weight_backend_rejected_before_calibration():
    modifier = object.__new__(LiberARA)
    modifier.heretic_settings = SimpleNamespace(quantization=QuantizationMethod.BNB_4BIT)
    with pytest.raises(ValueError, match="unquantized"):
        modifier.init(SimpleNamespace(get_model=lambda: object()))


def test_trial_export_and_benchmark_restore(tmp_path):
    torch.manual_seed(7)
    raw = LlamaForCausalLM(LlamaConfig(
        vocab_size=40, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=2,
    )).eval()
    writer = raw.model.layers[0].mlp.down_proj
    model = SimpleNamespace(model=raw, get_layers=lambda: raw.model.layers,
                            get_layer_modules=lambda layer: {"mlp": [writer]}, tokenizer=None)
    ctx = SimpleNamespace(get_model=lambda: model)
    mod = object.__new__(LiberARA)
    mod.settings = Settings(lora_rank=2, n_optimization_steps=2)
    mod.heretic_settings = SimpleNamespace(quantization=QuantizationMethod.NONE)

    class Tokenizer:
        padding_side = "left"
        pad_token_id = 0
        def apply_chat_template(self, messages, **kwargs):
            return messages[-1]["content"] + "<think>"
        def __call__(self, texts, **kwargs):
            if isinstance(texts, str):
                return {"input_ids": [1]}
            ids = torch.tensor([[1, 3 if "hello" in text else 5, 2] for text in texts])
            from transformers import BatchEncoding
            return BatchEncoding({"input_ids": ids, "attention_mask": torch.ones_like(ids)})

    model.tokenizer = Tokenizer()
    ctx.load_prompts = lambda spec: [SimpleNamespace(
        user="hello" if spec == mod.settings.good_prompts else "world", system="",
    )]
    mod.init(ctx)
    ids = torch.tensor([[1, 2, 3]])
    def logits():
        return raw(ids).logits.detach()
    original = logits()
    mod.modify_model(ctx, LiberParameters(0, 1, 0.5, 1., 0.5, 1.))
    edited = logits()
    assert not torch.allclose(edited, original)
    with pytest.raises(RuntimeError, match="interrupted"):
        with mod.original_weights(ctx):
            torch.testing.assert_close(logits(), original, rtol=0, atol=0)
            raise RuntimeError("interrupted")
    torch.testing.assert_close(logits(), edited, rtol=0, atol=0)
    assert obtain_export_strategy(SimpleNamespace(export_strategy=None), model, mod) == ExportStrategy.MERGE
    with pytest.raises(ValueError, match="base weights"):
        obtain_export_strategy(SimpleNamespace(export_strategy=ExportStrategy.ADAPTER), model, mod)
    mod.full_model_for_export(model).save_pretrained(tmp_path)
    subprocess.run([sys.executable, "-c", """
import sys, torch
from transformers import AutoModelForCausalLM
m = AutoModelForCausalLM.from_pretrained(sys.argv[1]).eval()
torch.save(m(torch.tensor([[1,2,3]])).logits.detach(), sys.argv[2])
""", str(tmp_path), str(tmp_path / "out.pt")], check=True)
    torch.testing.assert_close(torch.load(tmp_path / "out.pt", weights_only=True), edited)
    mod.reset_model(ctx)
    torch.testing.assert_close(logits(), original, rtol=0, atol=0)
