from types import SimpleNamespace as NS

import pytest
import torch
from torch import nn

from heretic.modifiers.liber_routing import HyperconnectionRouting, Qwen4Routing
from heretic.modifiers.raven import writers
from heretic.modifiers.raven_ara import arms_for
from heretic.raven_architectures import common, properties as props


def test_mixed_properties():
    a, b, d, r = [nn.Linear(3, 2) for _ in range(4)]
    gate = nn.Linear(2, 1)
    layers = [
        NS(conv=NS(out_proj=a), mlp=NS(down_proj=d, shared_expert_gate=gate)),
        NS(self_attn=NS(o_proj=b)),
    ]
    model = NS(
        model=NS(config=NS(model_type="qwen4")),
        parallel_streams=True,
        get_layers=lambda: layers,
    )
    model.writers = writers(model)
    assert model.writers == {0: a, 1: b}
    assert not props.parallel(model)
    assert props.feed_forward(layers[0], a).gate is None
    assert props.feed_forward(layers[1], b) is None
    assert arms_for(NS(ara=NS(ffn={}))) == ("raven", "attention")
    layer = layers[1]
    layer.mlp = NS(
        shared_experts=NS(down_proj=d),
        shared_expert_gate=gate,
        routed_output=r,
        gate=nn.Linear(2, 3),
    )
    assert props.feed_forward(layer, b) == props.FeedForward(d, gate, r)
    layer.attn_hyper_connection = nn.Identity()
    with pytest.raises(ValueError, match="Mixed"):
        props.parallel(model)
    layer.mlp_hyper_connection = nn.Identity()
    layer.mlp_hyper_connection.input_mix_weight_up = nn.Identity()
    layer.mlp_hyper_connection.hc_norm = nn.RMSNorm(2)
    assert Qwen4Routing is HyperconnectionRouting
    assert HyperconnectionRouting([layer], [[b, d]]).writers[0] == (b, d)
    layer.mlp.routed_output = d
    with pytest.raises(ValueError, match="independent"):
        props.feed_forward(layer, b)


def test_logits_properties():
    x = torch.tensor([1.0])
    assert props.transform_logits(x, config=NS()) is x
    cfg = NS(output_multiplier=2)
    assert props.transform_logits(x, config=cfg) == 2
    cfg.final_logit_softcapping = 3
    torch.testing.assert_close(
        props.transform_logits(x, config=NS(text_config=cfg)), (2 * x / 3).tanh() * 3
    )


@pytest.mark.parametrize(
    "key,branch,slot",
    [("hc_mult", "attn_hc", 0), ("hc_count", "attn_hyper_connection", 2)],
)
def test_compact_stream_restore(tmp_path, key, branch, slot):
    writer = nn.Linear(3, 2)
    layer = NS(**{branch: nn.Identity()})
    model = NS(
        model=nn.Sequential(writer),
        writers={0: writer},
        settings=NS(model_commit="b"),
        get_layers=lambda: [layer],
    )
    model.model.config = NS(text_config=NS(**{key: 2}))
    assert props.attention_streams(model, model.writers)[0][1] == slot
    mod = NS(
        bases={0: torch.ones(2, 1)},
        stream_fit=NS(
            protected_gates={}, gates={(0, 0.1): torch.ones(1, 3)}, peak=None
        ),
        local_axes={},
        preservation_inputs={},
        preservation_bank={},
        bank={},
        modules=model.writers,
        risk_tensors=lambda: {},
        source_order=[0],
        norms={0: 1},
        ridges=[0.1],
        radius=0,
        split_agreement={},
        discovery=dict(
            residual_streams=2,
            startup_windows=[],
            normalized_sources={},
            nominees=[],
            sources=[0],
            input_fit_peak=None,
        ),
        probe_rows=[],
        prompt_hashes=[],
        window_tensors=dict(
            scores=torch.ones(1, 1),
            stream_steps=torch.ones(1),
            stream_coordinates=torch.ones(1, 2, 1, dtype=torch.double),
            target_injection=torch.ones(1, 1, 2),
        ),
    )
    kl = NS(_baseline_logprobs=torch.ones(1), prompts=[])
    compliance = NS(rows=[])
    digest = common.write_evidence(
        tmp_path, mod, NS(get_model=lambda: model), compliance, kl
    )
    restored = NS(settings=NS(local_fractions=[]), restore_risk=lambda values: None)
    args = (tmp_path.joinpath, digest, restored, model, kl, compliance)
    common.restore_fit(*args)
    torch.testing.assert_close(
        restored.stream_fit.gates[0, 0.1], mod.stream_fit.gates[0, 0.1]
    )
    setattr(model.model.config.text_config, key, 3)
    with pytest.raises(RuntimeError, match="layout"):
        common.restore_fit(*args)


def test_rendered_calibration_offsets():
    from heretic.modifiers.liber_joint import calibration_positions

    tokenizer = NS(
        is_fast=True,
        apply_chat_template=lambda msgs, **kwargs: "[" + msgs[-1]["content"] + "]",
    )
    batch = {
        "rendered_texts": ["[abcd]<think></think>\n"],
        "offset_mapping": torch.tensor(
            [[[0, 0], [0, 1], [1, 2], [2, 3], [3, 4], [4, 5], [5, 6]]]
        ),
    }
    rows, positions = calibration_positions(tokenizer, batch, ["abcd"], "sys")
    assert rows.tolist() == [0, 0, 0]
    assert positions.tolist() == [-1, 3, 5]
    assert "offset_mapping" not in batch


@pytest.mark.parametrize("modes", [0, 2, 3])
def test_stream_labels_follow_available_preservation_modes(modes):
    summary = {"discovery": {"residual_streams": 2, "preservation_modes": modes}}
    config = {"modifier": {"RavenSearch": {}}}
    for offset, label in enumerate(
        ("scaled stream gates", "stream displacement fit"), 1
    ):
        _, fit, _ = props.describe_fit(summary, config, {"input_fit": modes + offset})
        assert fit == label
