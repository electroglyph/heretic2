import json
from types import SimpleNamespace as NS

import torch
from safetensors.torch import load_file, save_file

from heretic.modifiers import raven, raven_ara
from heretic.raven_architectures import nemochonk as backend


def tiny():
    rng = torch.Generator().manual_seed(25)
    config = {
        "hybrid_layer_pattern": "M-*EM",
        "n_layers": 5,
        "n_kv_heads": 1,
        "converted": {"PackMxfp4RoutedExperts": True},
        "norm_eps": 1e-5,
        "head_dim": 4,
        "dsa": {"topk": 3, "n_heads": 2, "norm_eps": 1e-5},
        "gdp": {
            "n_v_heads": 2,
            "num_householder": 3,
            "qk_head_dim": 4,
            "v_head_dim": 4,
        },
        "moe": {"num_experts": 3, "num_experts_per_tok": 2, "routed_scale": 1.0},
        "residual": {"wide_residual": {"retention": {"max_forget": 0.1}}},
        "squared_relu_tanh_clamp_scale": 5.0,
    }

    def read(key):
        if key.startswith(("output.", "tok_embeddings.")):
            shape = (64, 32)
        elif key.endswith("logit"):
            shape = (3,)
        elif ".experts." in key:
            if key.endswith("_scale"):
                return torch.full((32, 1), 119, dtype=torch.uint8)
            return torch.randint(256, (32, 16), generator=rng, dtype=torch.uint8)
        elif "indexer." in key:
            name = key.split(".")[-2]
            shape = {
                "wk": (4, 32),
                "wq_b": (8, 32),
                "weights_proj": (2, 32),
                "q_input_norm": (32,),
                "k_norm": (4,),
            }[name]
        elif ".attention." in key:
            sparse = key.startswith("layers.2.")
            shape = {
                "wq": (8, 32),
                "wk": (4 if sparse else 24, 32),
                "wv": (4 if sparse else 24, 32),
                "wo": (32, 8),
                "wo_gate": (8, 32),
                "w_beta": (6, 32),
                "w_decay": (2, 32),
                "o_norm": (8,),
                "q_conv1d": (8, 4),
                "k_conv1d": (24, 4),
                "v_conv1d": (24, 4),
                "decay": (2,),
            }[key.split(".")[-2]]
        elif "norm" in key:
            shape = (32,)
        elif key.endswith("gate.weight"):
            shape = (3, 32)
        elif key.endswith("router_biases"):
            shape = (3,)
        else:
            shape = (32, 32)
        return (
            torch.ones(shape)
            if "norm" in key
            else torch.randn(shape, generator=rng) * 0.15
        )

    return backend.Decoder(config, read).requires_grad_(False)


def test_cache_and_streams():
    net = tiny()
    ids = torch.arange(16).view(2, 8)
    mask = ids >= 2
    cache = [{} for _ in net.model.layers]
    for i in range(4, 9):
        out = net(ids[:, :i] if i == 4 else ids[:, i - 1 : i], mask[:, :i], cache)
        torch.testing.assert_close(out, net(ids[:, :i], mask[:, :i]))
    torch.testing.assert_close(out[:1], net(ids[:1, 2:], mask[:1, 2:]))
    model = backend.RavenModel(NS(batch_size=2), net, NS(eos_token_id=1))
    model._inputs = lambda prompts: {"input_ids": ids, "attention_mask": mask}
    ara = raven_ara.Calibration(model, model.writers)
    assert set(ara.ffn) == {0, 1}
    with ara.collect(model, [1, 2], "bad", 2):
        x, r, _ = raven.capture(model, model.writers, [1, 2], streams=True)
    ara.attention("bad", x, 2, r)
    assert r[2].shape == (2, 3, 32)


def test_native_export(tmp_path):
    net = tiny()
    net.source = tmp_path
    writer = net.model.layers[1].attention.wo
    key = writer.native_key
    scale = key.replace(".weight", ".qscale_weight")
    original = writer.weight.clone()
    data = {
        key: original,
        scale: torch.ones(32, 2),
        "packed": torch.arange(12, dtype=torch.uint8),
    }
    save_file(data, tmp_path / "test.safetensors")
    (tmp_path / backend.INDEX).write_text(
        json.dumps({"weight_map": dict.fromkeys(data, "test.safetensors")})
    )
    (tmp_path / "params.json").write_text(
        json.dumps({"quantization": {"block_size_in": 4}})
    )
    (tmp_path / "tekken.json").touch()
    out = tmp_path / "export"
    out.mkdir()
    writer.weight[0, 0] = 512
    backend.stage_raven_weights(
        out, net, NS(snapshots={writer.weight: original}), None, token=None
    )
    saved = load_file(out / "test.safetensors")
    assert torch.equal(saved["packed"], data["packed"])
    assert torch.equal(saved[key], writer.weight)
    assert saved[scale][0].tolist() == [2.0, 1.0]


def test_packed_gpu_and_delta_state():
    import pytest

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        pytest.skip("requires BF16 CUDA")
    pytest.importorskip("triton")
    from heretic.raven_architectures.nemochonk_model import unpack
    from heretic.raven_architectures.nemochonk_moe import project, recurrent, routing

    rng = torch.Generator(device="cuda").manual_seed(9)

    def rand(*shape):
        return torch.randn(shape, device="cuda", generator=rng)

    ids = torch.tensor([[0, 2], [2, 3], [3, 0]], device="cuda")
    x = rand(3, 64).bfloat16()
    w = torch.randint(256, (4, 64, 32), generator=rng, device="cuda", dtype=torch.uint8)
    s = torch.full((4, 64, 2), 123, device="cuda", dtype=torch.uint8)
    lut = tiny().model.layers[1].mlp.lut.cuda()
    y = project(x, w, s, routing(ids, 4), lut, 2)
    ref = torch.stack(
        [
            unpack(w[e], s[e], lut) @ x[i // 2].float()
            for i, e in enumerate(ids.flatten())
        ]
    )
    torch.testing.assert_close(y, ref.bfloat16(), atol=0.01, rtol=0.01)
    q = rand(2, 7, 2, 128)
    k = torch.nn.functional.normalize(rand(2, 7, 2, 3, 128), dim=-1)
    v = rand(2, 7, 2, 3, 64)
    beta = rand(2, 7, 2, 3).sigmoid()
    decay = rand(2, 7, 2).sigmoid()
    state = rand(2, 2, 64, 128)
    expected = state.clone()
    result = recurrent(q, k, v, beta, decay, state)
    for i in range(q.size(1)):
        expected *= decay[:, i, :, None, None]
        for j in range(k.size(3)):
            key = k[:, i, :, j, :, None]
            error = v[:, i, :, j] - (expected @ key).squeeze(-1)
            expected += (error * beta[:, i, :, j, None]).unsqueeze(-1) * key.transpose(
                -2, -1
            )
        torch.testing.assert_close(
            result[:, i],
            (expected @ q[:, i, :, :, None]).squeeze(-1),
            atol=2e-5,
            rtol=2e-5,
        )
    torch.testing.assert_close(state, expected)


def test_prefill_tiles_preserve_hooks_and_cache(monkeypatch):
    from heretic.raven_architectures import nemochonk_model

    net = tiny()
    ids = torch.arange(22).view(2, 11)
    mask = ids >= 3

    def run():
        cache = [{} for _ in net.model.layers]
        prefill = net(ids[:, :-1], mask[:, :-1], cache)
        return prefill, net(ids[:, -1:], mask, cache)

    expected = run()
    monkeypatch.setattr(nemochonk_model, "PREFILL_TOKENS", 6)
    seen = []

    def hook(module, inputs, output):
        seen.append(inputs[0].shape[:2])

    layer = net.model.layers[1]
    with (
        layer.attention.wo.register_forward_hook(hook),
        layer.mlp.down_proj.register_forward_hook(hook),
    ):
        torch.testing.assert_close(run(), expected)
    assert seen == [(2, 10)] * 2 + [(2, 1)] * 2


def test_unembedding_keeps_fp32_logits():
    from heretic.raven_architectures.nemochonk_model import OutputProjection

    for device in (
        ["cpu", "cuda"]
        if torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        else ["cpu"]
    ):
        w = torch.ones(16, 32, device=device, dtype=torch.bfloat16)
        x = torch.ones(2, 3, 32, device=device, dtype=torch.bfloat16)
        x[..., 0] = 0.015625
        expected = torch.nn.functional.linear(x.float(), w.float())
        assert not torch.equal(expected, expected.bfloat16().float())
        torch.testing.assert_close(
            OutputProjection(w, True)(x), expected, rtol=0, atol=0
        )
        assert OutputProjection(w, False)(x).dtype == torch.bfloat16


def test_ffn_only_proposal_records_a_real_writer():
    from optuna.trial import FixedTrial

    from heretic.modifiers.raven_search import Parameters, RavenSearch, Settings

    net = tiny()
    model = backend.RavenModel(NS(batch_size=2), net, NS(eos_token_id=1))
    mod = RavenSearch(NS(), Settings(ara=True, screen_windows=True))
    mod.modules = model.writers
    mod.ara = raven_ara.Calibration(model, mod.modules)
    mod.bases = {0: torch.ones(32, 1)}
    mod.ridges = [1.0]
    mod.radius = 2
    mod.max_rank = 1
    trial = FixedTrial(
        {
            "source": 0,
            "center": 2,
            "rank": 1,
            "ridge": 1.0,
            "left": 0,
            "right": 0,
            "strength": 0.5,
            "decay": 1.0,
            "edge": 1.0,
            "secondary": 1.0,
            "ara": "ffn",
            "local_fraction": 0.0,
        }
    )
    p = mod.suggest_parameters(None, trial)
    assert p.center == 1
    assert set(mod.window_amounts(Parameters.from_dict(p.to_dict()))) == {1}
    p.right = 1
    assert set(mod.window_amounts(p)) == {1}
    p.ara = "combined"
    assert set(mod.window_amounts(p)) == {1, 2}


def test_native_peft_round_trip(tmp_path):
    from peft import PeftModel

    from heretic.modifiers.raven_artifacts import save_adapter

    net = tiny()
    layer = net.model.layers[1]
    edits = {}
    snapshots = {}
    rng = torch.Generator().manual_seed(123)
    for rank, module in enumerate((layer.attention.wo, layer.mlp.down_proj), 1):
        snapshots[module.weight] = module.weight.clone()
        edits[rank] = NS(
            module=module,
            layer=1,
            coeff=torch.randn(rank, module.in_features, generator=rng) * 0.1,
            basis=torch.randn(module.out_features, rank, generator=rng) * 0.1,
        )
    mod = NS(edits=edits, snapshots=snapshots, amounts={1: 0.5})
    save_adapter(net, mod, tmp_path, "local", None)
    ids = torch.arange(12).view(2, 6)
    mask = torch.ones_like(ids, dtype=torch.bool)
    stock = net(ids, mask)
    for edit in edits.values():
        edit.module.weight.addmm_(edit.basis, edit.coeff, alpha=0.5)
    expected = net(ids, mask)
    assert not torch.allclose(expected, stock)
    for w, orig in snapshots.items():
        w.copy_(orig)
    loaded = PeftModel.from_pretrained(net, str(tmp_path))
    torch.testing.assert_close(loaded(input_ids=ids, attention_mask=mask), expected)
