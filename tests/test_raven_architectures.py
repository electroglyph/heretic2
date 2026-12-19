import gzip
import hashlib
import json
from contextlib import ExitStack
from types import SimpleNamespace as NS

import pytest
import torch
from safetensors.torch import save_file

from heretic.modifiers.raven_artifacts import digest
from heretic.modifiers.raven_streams import allocation
from heretic.raven_architectures import common, glimmer, qwen4


def test_parallel_resume_recovers_stream_gates_and_rejects_layout_change(tmp_path):
    writer = torch.nn.Linear(3, 2)
    model = NS(
        model=torch.nn.Sequential(writer),
        writers={0: writer},
        parallel_streams=True,
        settings=NS(model_commit="base"),
    )
    modifier = NS(settings=NS(local_fractions=[]), restore_risk=lambda tensors: None)
    coords = torch.tensor([[[1.0], [2.0]]], dtype=torch.float64)
    mix = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]])
    steps = torch.ones(1)
    gate = torch.tensor([[1.0, 2.0, 3.0]])
    save_file(
        {"stream_steps": steps, "stream_coordinates": coords, "target_injection": mix},
        tmp_path / "windows.safetensors",
    )
    save_file(
        {
            "basis.0": torch.ones(2, 1),
            "baseline": torch.ones(1),
            "gate.0.0": gate,
            "protected.1.0.0": gate * 2,
            "protected.2.0.0": gate * 3,
        },
        tmp_path / "fits.safetensors",
    )
    info = dict(
        kl_prompt_ids=[],
        compliance_prompt_ids=[],
        base_revision="base",
        rebuild_fit=digest(tmp_path / "fits.safetensors"),
        writers={0: "0"},
        norms={0: 1},
        ridges=[1.0],
        radius=0,
        calibration_prompt_ids=[],
        source_order=[0],
        files={"windows.safetensors": digest(tmp_path / "windows.safetensors")},
        discovery=dict(
            residual_streams=2,
            startup_windows=[],
            normalized_sources={},
            nominees=[],
            sources=[0],
            input_fit_peak=None,
        ),
    )
    data = json.dumps(info).encode()
    (tmp_path / "manifest.json.gz").write_bytes(gzip.compress(data))

    def restore():
        qwen4.restore_fit(
            tmp_path.joinpath,
            hashlib.sha256(data).hexdigest(),
            modifier,
            model,
            NS(prompts=[]),
            NS(rows=[]),
        )

    restore()
    params = NS(source=0, rank=1, ridge=1.0)
    expected = (allocation(mix.double().mean(1), steps) @ coords[0]).float() * gate
    torch.testing.assert_close(
        modifier.stream_fit.coefficients([0], params)[0], expected
    )
    torch.testing.assert_close(
        modifier.stream_fit.coefficients([0], params, {0: 2})[0], 3 * expected
    )
    model.parallel_streams = False
    with pytest.raises(RuntimeError, match="Residual layout"):
        restore()


def test_ple_table_round_trip(tmp_path):
    x = torch.arange(15).view(5, 3).bfloat16()
    with ExitStack() as stack:
        table = qwen4.ngram_disk_table(tmp_path, [x[:2], x[2:]], x, "test", stack)
        torch.testing.assert_close(table, x)


@pytest.mark.parametrize("backend", [False, True])
def test_prompt_offsets(monkeypatch, backend):
    class Tokenizer:
        def __call__(self, text, **kwargs):
            return NS(
                input_ids=list(text),
                offset_mapping=[(i, i + 1) for i in range(len(text))],
            )

    tokenizer = Tokenizer()
    if backend:
        tokenizer.model = NS(
            decode_with_offsets=lambda ids: ("".join(ids), list(range(len(ids))))
        )
    monkeypatch.setattr(
        common, "render", lambda model, prompts: ["[" + p.user + "]" for p in prompts]
    )
    (row,) = common.prompt_rows(
        NS(tokenizer=tokenizer), [NS(system="test", user="abc")]
    )
    assert row["user_end"] == 3


def test_glimmer_head_scaling():
    x = torch.tensor([1.0, 2.0])
    result = glimmer.transform_logits(
        x, config=NS(output_multiplier=4.0, final_logit_softcapping=2.0)
    )
    torch.testing.assert_close(result, (2 * x).tanh() * 2)


def test_bonsai_scoped_calibration_and_baseline():
    from unittest.mock import Mock

    from heretic.modifiers import raven_search
    from heretic.raven_architectures import bonsai

    before = raven_search.capture, raven_search.writers
    with bonsai.record_calibration(None, examples_per_group=1):
        assert raven_search.writers(NS(writers={4: "packed"})) == {4: "packed"}
    assert before == (raven_search.capture, raven_search.writers)
    model = NS(
        writers={0: None, 1: None},
        get_logits_batched=Mock(return_value=torch.tensor([[0.0, 0.0]])),
    )
    baseline = bonsai._Bonsai.baseline_logprobs(model, ["a"])
    model.get_logits_batched.assert_called_once_with(["a"], 2)
    torch.testing.assert_close(baseline.exp(), torch.tensor([[0.5, 0.5]]))


def test_bonsai_both_projectors_receive_run_settings(monkeypatch):
    from unittest.mock import Mock

    from heretic.modifiers import raven_packed
    from heretic.raven_architectures import bonsai

    project = Mock(return_value=(b"edit", {}, None))
    monkeypatch.setattr(bonsai, "project", project)
    search = bonsai.new_search(
        NS(),
        {"modifier": {"RavenSearch": {}}},
        scale_projections={"scales": 0.3},
        max_relative_norm=0.2,
        seed=7,
    )
    search.snapshots = {}
    writes = [
        NS(module=NS(matrix=NS(packed=b"stock", tile=None)), basis=None, coeff=None)
        for _ in range(2)
    ]
    search.edits = dict(enumerate(writes))
    search._apply_write(0, writes[0], 1.0)
    search.reset_model(None)
    search.method = next(iter(raven_packed.selectors({"scales": 0.3})))

    def pair(encode, slots, writes, amount, requested):
        return [
            encode(w.module, w.basis, w.coeff, amount, "probe_fit", i, combined=True)
            for i, w in enumerate(writes)
        ]

    monkeypatch.setattr(raven_packed, "project_pair", pair)
    search._apply_pair([0, 1], writes, 1.0, None)
    search.reset_model(None)
    assert project.call_count == 3
    for call in project.call_args_list:
        assert call.kwargs["seed"] == 7
        assert call.kwargs["max_relative_norm"] == 0.2
        assert call.kwargs["scale_projections"] == {"scales": 0.3}
    assert all(w.module.matrix.packed == b"stock" for w in writes)


def test_bonsai_card_follows_mixed_window_replay():
    import json
    from heretic.modifiers.raven_search import Parameters
    from heretic.raven_architectures.bonsai import describe_winner

    params = Parameters(1, 1.0, 2, 1, 0, 0, 0.4, 1.0, 1.0, 1.0).to_dict()
    winner = dict(projection="probe_fit", parameters=params)
    ridges = {"scales": 0.1}
    assert describe_winner(winner, ridges) == "probe_fit and writer mode raven"
    second = dict(params, center=4, ara="ffn")
    params["companion"] = json.dumps(dict(parameters=second, projection="scales"))
    assert describe_winner(winner, ridges) == (
        "probe_fit and writer mode raven for the first window "
        "and scales regression with ridge 0.1 and writer mode ffn for the second"
    )
