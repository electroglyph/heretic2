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
from heretic.raven_architectures import common, ngram, properties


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
        common.restore_fit(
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
        table = ngram.ngram_disk_table(tmp_path, [x[:2], x[2:]], x, "test", stack)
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
    result = properties.transform_logits(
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


def test_local_decoder_from_checkpoint_metadata(tmp_path, monkeypatch):
    from heretic.raven_architectures import custom_code

    (tmp_path / "config.json").write_text(
        json.dumps({"auto_map": {"AutoModelForCausalLM": "example.CustomDecoder"}})
    )
    (tmp_path / "helper.py").write_text("VALUE = 19")
    (tmp_path / "example.py").write_text(
        "from .helper import VALUE\n"
        "class CustomDecoder:\n"
        "    @classmethod\n"
        "    def from_pretrained(cls, path, **options):\n"
        "        assert options['local_files_only']\n"
        "        return cls()\n"
        "    def eval(self): return VALUE\n"
    )
    monkeypatch.setattr(
        custom_code.AutoTokenizer, "from_pretrained", lambda path, **kw: path
    )
    assert custom_code.load(tmp_path) == (19, tmp_path)


def test_local_decoder_shared_batch_and_generation():
    from heretic.raven_architectures.offline import Local

    class Tokenizer:
        eos_token_id = 3
        pad_token_id = 0
        calls = 0

        def apply_chat_template(self, messages, **kw):
            assert not kw["enable_thinking"]
            return messages[-1]["content"]

        def __call__(self, texts, **kw):
            self.calls += 1
            return {"input_ids": torch.ones(len(texts), 2, dtype=torch.long)}

        def batch_decode(self, ids, **kw):
            return ["done"] * len(ids)

    class Decoder:
        device = "cpu"
        generation_config = NS(eos_token_id=3)

        def __call__(self, input_ids, **kw):
            return NS(logits=torch.ones(len(input_ids), 1, 4))

        def generate(self, input_ids, **kw):
            assert kw["eos_token_id"] in (3, [3, 0])
            return torch.nn.functional.pad(input_ids, (0, 1), value=3)

    local = Local(
        NS(batch_size=1),
        model_path="local",
        temperature=1,
        top_p=1,
        loader=lambda path: (Decoder(), Tokenizer()),
        max_tokens=1,
        template_options={"enable_thinking": False},
    )
    prompts = [NS(system="", user="a"), NS(system="", user="b")]
    assert local.get_logits_batched(prompts).shape == (2, 4)
    assert local.get_responses_batched(prompts) == ["done", "done"]
    assert local.lengths == [1, 1]
    assert local.draw(prompts[:1], 0, 1).tolist() == [[3]]
    assert local.tokenizer.calls == 2


def test_pointwise_norm_requires_token_local_shape():
    from heretic.modifiers.liber_conv import pointwise_norm

    class CustomRMSNorm(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(4))
            self.variance_epsilon = 1e-6

        def forward(self, value):
            return value

    class GatedRMSNorm(CustomRMSNorm):
        def forward(self, value, gate):
            return value * gate

    class ResidualNorm(torch.nn.RMSNorm):
        def forward(self, value, residual=None):
            return super().forward(value)

    class VariadicRMSNorm(CustomRMSNorm):
        def forward(self, *inputs):
            return inputs[0] * inputs[1]

    assert not pointwise_norm(VariadicRMSNorm(), 4)
    assert not pointwise_norm(GatedRMSNorm(), 4)
    assert not pointwise_norm(ResidualNorm(4), 4)
    assert pointwise_norm(CustomRMSNorm(), 4)
    assert pointwise_norm(torch.nn.LayerNorm(4), 4)
    assert not pointwise_norm(torch.nn.LayerNorm([2, 4]), 4)
    assert not pointwise_norm(torch.nn.BatchNorm1d(4), 4)


def test_archived_injection_cache_is_scoped_to_checkpoint(tmp_path, monkeypatch):
    import io
    import urllib.request

    from safetensors.torch import save

    from heretic.raven_architectures.stream_archive import injection_tensors

    data = {}
    for value, prefix in enumerate(("model", "other"), 1):
        url = f"https://example.invalid/{value}/"
        tensors = {
            f"{prefix}.layers.0.attn_hyper_connection.{key}.weight": torch.tensor(
                [value], dtype=torch.bfloat16
            )
            for key in ("hc_norm", "block_inject_weight")
        }
        tensors["aux.layers.0.attn_hyper_connection.hc_norm.weight"] = torch.zeros(1)
        data[url + "model.safetensors.index.json"] = json.dumps(
            {"weight_map": dict.fromkeys(tensors, "shard")}
        ).encode()
        data[url + "shard"] = save(tensors)

    def fetch(req, timeout):
        if isinstance(req, str):
            return io.BytesIO(data[req])
        raw = data[req.full_url]
        lo, hi = map(int, req.get_header("Range").removeprefix("bytes=").split("-"))
        reply = io.BytesIO(raw[lo : hi + 1])
        reply.headers = {"Content-Range": f"bytes {lo}-{hi}/{len(raw)}"}
        return reply

    monkeypatch.setattr(urllib.request, "urlopen", fetch)
    for value in (1, 2, 1):
        result = injection_tensors(f"https://example.invalid/{value}/", tmp_path, [0])
        assert [v.item() for v in result[0]] == [value, value]


def test_archive_rejects_mixed_decoder_prefixes_before_shard_access(
    tmp_path, monkeypatch
):
    from hashlib import sha256
    from heretic.raven_architectures.stream_archive import injection_tensors

    stock = "https://example.invalid/mixed/"
    cache = tmp_path / sha256(stock.encode()).hexdigest()
    cache.mkdir()
    keys = {
        "first.layers.0.attn_hyper_connection.hc_norm.weight": "shard",
        "second.layers.0.attn_hyper_connection.block_inject_weight.weight": "shard",
    }
    (cache / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": keys})
    )
    monkeypatch.setattr(
        "urllib.request.urlopen",
        lambda *args, **kwargs: pytest.fail("unexpected shard access"),
    )
    with pytest.raises(ValueError, match="one complete"):
        injection_tensors(stock, tmp_path, [0])


def test_legacy_decoder_keeps_generation_cache(monkeypatch):
    from heretic.raven_architectures import custom_code

    class Legacy(torch.nn.Module):
        def forward(self, past_key_values=None, **kwargs):
            return (past_key_values or ()) + (1,)

    class Native(torch.nn.Module):
        def forward(self, cache=None, **kwargs):
            return cache

    monkeypatch.setattr(
        custom_code, "CausalLMOutputWithPast", NS(__dataclass_fields__={"cache": None})
    )
    model = Legacy()
    custom_code._adapt_generation_cache(model)
    cache = model()
    assert model(cache=cache) == (1, 1)
    assert model(past_key_values=cache) == (1, 1)
    with pytest.raises(ValueError, match="both"):
        model(cache=cache, past_key_values=cache)
    native = Native()
    custom_code._adapt_generation_cache(native)
    assert native(cache=cache) is cache
