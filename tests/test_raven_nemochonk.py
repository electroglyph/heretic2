import json
from types import SimpleNamespace as NS

import pytest
import torch
from safetensors.torch import load_file, save_file

from heretic.modifiers import raven, raven_ara
from heretic.raven_architectures import consolidated as backend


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
            rows, cols = (32, 64) if ".w1." in key else (64, 32)
            if key.endswith("_scale"):
                return torch.full((rows, cols // 32), 119, dtype=torch.uint8)
            return torch.randint(256, (rows, cols // 2), generator=rng, dtype=torch.uint8)
        elif "routed_expert_down_proj" in key:
            shape = (64, 32)
        elif "routed_expert_up_proj" in key:
            shape = (32, 64)
        elif "routed_expert_norm" in key:
            shape = (64,)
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


@pytest.mark.parametrize("projection", ["routed", "wo", "wv"])
def test_native_export(tmp_path, projection):
    net = tiny()
    net.source = tmp_path
    layer = net.model.layers[1]
    writer = {
        "routed": layer.mlp.routed_output,
        "wv": net.model.layers[0].attention.wv,
        "wo": layer.attention.wo,
    }[projection]
    key = writer.native_key
    scale = key.replace(".weight", ".qscale_weight")
    original = writer.weight.clone()
    data = {
        key: original,
        scale: torch.ones(writer.out_features, writer.in_features // 4),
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
    assert saved[scale][0].tolist() == [2.0] + [1.0] * (writer.in_features // 4 - 1)


def test_packed_gpu_and_delta_state():
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        pytest.skip("requires BF16 CUDA")
    pytest.importorskip("triton")
    from heretic.raven_architectures.hybrid_decoder import unpack
    from heretic.raven_architectures.mxfp4 import project, routing
    from heretic.raven_architectures.recurrent import recurrent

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
    from heretic.modifiers.raven_memory import multi_write_keys

    zero = torch.zeros_like(state)
    recurrent(q, k, v, beta, decay, zero)
    transport = multi_write_keys(k, beta, decay)
    values = v.transpose(1, 2).flatten(2, 3)
    torch.testing.assert_close(values.mT @ transport, zero, atol=2e-5, rtol=2e-5)


def test_prefill_tiles_preserve_hooks_and_cache(monkeypatch):
    from heretic.raven_architectures import hybrid_decoder

    net = tiny()
    ids = torch.arange(22).view(2, 11)
    mask = ids >= 3

    def run():
        cache = [{} for _ in net.model.layers]
        prefill = net(ids[:, :-1], mask[:, :-1], cache)
        return prefill, net(ids[:, -1:], mask, cache)

    expected = run()
    monkeypatch.setattr(hybrid_decoder, "PREFILL_TOKENS", 6)
    seen = []

    def hook(module, inputs, output):
        seen.append(inputs[0].shape[:2])

    layer = net.model.layers[1]
    with (
        layer.attention.wo.register_forward_hook(hook),
        layer.mlp.down_proj.register_forward_hook(hook),
        layer.mlp.routed_output.register_forward_hook(hook),
    ):
        torch.testing.assert_close(run(), expected)
    assert seen == [(2, 10)] * 3 + [(2, 1)] * 3


def test_unembedding_keeps_fp32_logits():
    from heretic.raven_architectures.hybrid_decoder import OutputProjection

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
    assert raven_ara.arms_for(mod, dict(center=2, left=0, right=0)) == ("raven", "attention")
    assert raven_ara.arms_for(mod, dict(center=0, left=0, right=0)) == raven_ara.ARMS
    assert "joint_combined" in raven_ara.arms_for(mod, p.to_dict())
    p.ara = "routed"
    p.left = 1
    assert set(mod.window_amounts(p)) == {1}
    p.left = 0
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
    for rank, module in enumerate((layer.attention.wo, layer.mlp.down_proj, layer.mlp.routed_output), 1):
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


def test_routed_calibration_and_joint_fit(monkeypatch):
    from heretic.raven_architectures import hybrid_decoder
    from heretic.modifiers.raven_search import Settings

    net = tiny()
    ids = torch.arange(24).view(4, 6)
    mask = torch.ones_like(ids, dtype=torch.bool)
    expected = net(ids, mask)
    monkeypatch.setattr(hybrid_decoder, "PREFILL_TOKENS", 5)
    torch.testing.assert_close(net(ids, mask), expected)
    model = backend.RavenModel(NS(batch_size=4), net, NS(eos_token_id=1))
    model._inputs = lambda prompts: {"input_ids": ids, "attention_mask": mask}
    cal = raven_ara.Calibration(model, model.writers)
    assert set(cal.routed) == {1}
    assert cal.routed[1].native_key == "layers.2.routed_expert_up_proj.weight"
    prompts = list(range(4))
    for group in ("good", "bad", "validation", "preservation"):
        sites = [-2, -1] if group == "preservation" else None
        with cal.collect(model, prompts, group, 4, offsets=sites):
            x, r, _ = raven.capture(model, model.writers, prompts, streams=sites is None, input_offsets=sites)
        cal.attention(group, x, 4, r)
    cal = raven_ara.Calibration(model, model.writers, cal.tensors)
    assert cal.inputs("routed", "preservation", 1).shape == (4, 2, 64)
    basis = torch.eye(32)[:, :2]
    native = torch.eye(8)[:2]
    for arm, kinds in (
        ("routed", ["routed"]),
        ("joint_ffn", ["ffn", "routed"]),
        ("joint_combined", ["attention", "ffn", "routed"]),
        ("combined", ["attention", "ffn"]),
    ):
        params = NS(ara=arm, ridge=0.1, local_fraction=0.0)
        writes = list(cal.refine(1, model.writers[1], basis, native, params,
                                 Settings(ara=True, ara_column_fraction=1.0), sites=1))
        assert [w.kind for w in writes] == kinds
        assert all(w.coeff.norm() > 0 for w in writes)
        responses = [cal.measure(w, native, 1., w.module.weight + basis @ w.coeff, True)
                     for w in writes]
        if len(writes) > 1:
            cal.measure_joint(writes, responses, cal.requested(writes[0], native, 1.))
            assert len(writes[0].diagnostics["joint_gain"]) == len(prompts)


@torch.no_grad()
def test_native_memory_fit_and_tiled_capture(monkeypatch, tmp_path):
    from contextlib import nullcontext
    from transformers import BatchEncoding
    from heretic.modifiers import raven_memory as rm
    from heretic.modifiers.raven_search import Parameters, RavenSearch
    from heretic.raven_architectures import hybrid_decoder
    from heretic.raven_architectures.properties import delta_writers

    net = tiny()
    model = backend.RavenModel(
        NS(batch_size=2), net, NS(eos_token_id=1, pad_token_id=0)
    )
    layers = delta_writers(model)
    assert set(layers) == {0, 2}

    def inputs(prompts):
        ids = torch.stack(prompts)
        return BatchEncoding({"input_ids": ids, "attention_mask": ids.ne(0)})

    model._inputs = inputs
    rng = torch.Generator().manual_seed(5)
    good = list(torch.randint(2, 64, (7, 7), generator=rng))
    bad = list(torch.randint(2, 64, (7, 9), generator=rng))
    good[0][:2] = 0
    expected = rm._forward(net.model, inputs(good[:2]))
    monkeypatch.setattr(hybrid_decoder, "PREFILL_TOKENS", 6)
    data = rm._capture(model, layers, good[:2], torch.stack(bad[:2]), {})
    for i, m in layers.items():
        assert not hasattr(m, "capture_writes")
        keys = rm.multi_write_keys(data[i, "keys"], data[i, "beta"], data[i, "decay"])
        raw = data[i, "raw"]
        assert not raw[0, :2].count_nonzero()
        conv = m.convolution[-raw.size(-1) :]
        values = torch.nn.functional.silu(
            torch.nn.functional.conv1d(
                torch.nn.functional.pad(raw.transpose(1, 2), (conv.size(1) - 1, 0)),
                conv[:, None],
                groups=len(conv),
            )
        ).transpose(1, 2)
        values = values.reshape(2, 7, 2, 3, 4).transpose(1, 2).flatten(2, 3)
        torch.testing.assert_close(
            values.mT @ keys, rm._state(expected, i), atol=1e-6, rtol=1e-5
        )
    fit = rm.MemoryFit(layers)
    fit.panels = [good, bad]
    mod = NS(
        settings=NS(calibration_batch_size=2),
        heretic_settings=NS(seed=2),
        original_weights=lambda ctx: nullcontext(),
        snapshots={},
        memory_weights={},
    )
    stock = net(**inputs(bad[:2]))
    p = Parameters(
        1,
        1.0,
        1,
        1,
        0,
        0,
        1.0,
        1.0,
        1.0,
        1.0,
        memory_write=0.5,
        memory_read=0.5,
        memory_balance=0.5,
    )
    ctx = NS(get_model=lambda: model)
    fit.apply(mod, ctx, p)
    assert set(mod.snapshots) == {
        w for m in layers.values() for w in (m.wo.weight, m.wv.weight)
    }
    assert all(not torch.equal(w, old) for w, old in mod.snapshots.items())
    edited = net(**inputs(bad[:2]))
    assert not torch.equal(stock, edited)
    RavenSearch.reset_model(mod, ctx)
    assert torch.equal(stock, net(**inputs(bad[:2])))
    fit.apply(mod, ctx, p)
    assert torch.equal(edited, net(**inputs(bad[:2])))
    from heretic.modifiers.raven_artifacts import save_adapter
    from peft import PeftModel

    mod.edits = {}
    save_adapter(net, mod, tmp_path, "local", None)
    RavenSearch.reset_model(mod, ctx)
    loaded = PeftModel.from_pretrained(net, str(tmp_path))
    torch.testing.assert_close(loaded(**inputs(bad[:2])), edited)
