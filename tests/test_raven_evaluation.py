from types import SimpleNamespace as NS
from unittest.mock import Mock

import optuna
import pytest
import torch

from heretic.modifiers.raven_artifacts import Archive
from heretic.modifiers.raven_diagnostics import research
from heretic.modifiers.raven_evaluation import optimize_trials
from heretic.modifiers.raven_search import Parameters


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("pending", [False, True])
def test_trial_history_and_digest_on_resume(packed, pending):
    study = optuna.create_study(direction="maximize")
    params = Parameters(0, 1.0, 1, 0, 0, 0, 0.5, 1.0, 1.0, 1.0)
    modifier = Mock(amounts={0: 0.5}, factors={0: (None, 0.1)}, metrics={})
    modifier.settings.ara_ranking = ""
    modifier.suggest_parameters.return_value = params
    modifier.window_amounts.return_value = {0: 0.5}
    modifier.ara_metrics.return_value = {}
    modifier.protected_writers.return_value = []
    lengths = []
    checkpoint = Mock()
    divergence = Mock(return_value=0.04)
    for iteration in range(2):
        if pending and iteration:
            study.enqueue_trial({}, user_attrs={"origin": "pending"})
        optimize_trials(
            study,
            1,
            checkpoint,
            None,
            None,
            None,
            modifier,
            None,
            None,
            "evidence",
            schedule=lambda study, modifier, rows, *args: lengths.append(len(rows)),
            score=lambda *_: ({"compliance_rate": 0.5, "responses": ["abc"], "response_lengths": [1]}, 3),
            divergence_fn=divergence,
            shortlist=lambda rows: rows[-1:],
            digest=lambda _: "digest",
            objective_fn=lambda row: row["compliance_rate"],
            projections=("nearest",) if packed else (),
            scale_ridges={},
        )
    assert lengths == ([0] if pending else [0, 1])
    if pending:
        assert study.trials[-1].user_attrs["result"]["origin"] == "pending"
    assert modifier.reset_model.call_count == checkpoint.call_count == 2
    result = study.trials[-1].user_attrs["result"]
    assert result["trial"] == 2 and result["weights_sha256"] == "digest"
    assert result["response_lengths"] == [1]
    assert study.user_attrs["furthest_match_token"] == 3
    assert len(divergence.call_args.args) == (4 if packed else 3)
    assert ("adaptive_digest" in result) == packed
    assert modifier.apply_trial.call_count == (2 if packed else 0)


@pytest.mark.parametrize("packed", [False, True])
def test_paired_diagnostics_cold_resume(tmp_path, packed):
    model = Mock(
        settings=NS(batch_size=2),
        tokenizer=NS(eos_token_id=0, pad_token_id=0, decode=lambda *a, **kw: "text"),
    )
    model.model.generation_config.eos_token_id = 0
    model.generate.return_value = (
        {"input_ids": torch.ones(2, 1)},
        torch.tensor([[1, 2, 0], [1, 2, 0]]),
    )
    modifier = Mock()
    modifier.metrics = {"0": {"selected": "block_guard"}}
    modifier.amounts = {0: 0.5}
    modifier.input_fit_limit.return_value = 0
    modifier.input_fit_order.return_value = [0]
    ctx = Mock()
    ctx.get_model.return_value = model
    params = Parameters(0, 1.0, 1, 0, 0, 0, 0.5, 1.0, 1.0, 1.0).to_dict()
    row = {
        "trial": 1,
        "parameters": params,
        "weights_sha256": "digest",
        "projection": "nearest",
    }

    def flush():
        if archive.pending:
            index, bundle, path = archive.bundle()
            archive.bundles[bundle] = path
            archive.confirmed(index)

    archive = Archive(tmp_path, {}, None, flush, 10)

    def trace(*args):
        return {
            name: torch.ones(2, 2)
            for name in (
                "head",
                "positions",
                "entropy",
                "valid",
                "stock_kl",
                "reverse_kl",
                "same_top",
                "top_token",
            )
        }

    def run():
        research(
            ctx,
            modifier,
            [1, 2],
            archive,
            [row],
            [row],
            "test",
            projections=("nearest", "block_contrast") if packed else (),
            ara=False,
            fractions=[],
            objective=lambda _: 1,
            digest=lambda _: "digest",
            paired_trace=trace,
            trace_per_group=1,
            steps=1,
            seed_base=0,
            max_tokens=2,
            temperature=0.5,
            top_p=0.9,
            batch_size=2,
            max_kld=0.1,
        )

    run()
    if packed:
        assert "test/geometry/block_contrast.json.gz" in archive.index
    assert row["benign_kl"]["n"] == 1
    model.generate.reset_mock()
    for name in ("test/complete.json.gz", "test/anchor/stock-0000.safetensors"):
        del archive.index[name]
    for path in (tmp_path / "local").iterdir():
        path.unlink()
    run()
    model.generate.assert_not_called()
    assert "test/complete.json.gz" in archive.index


@pytest.mark.parametrize("packed", [False, True])
def test_finalist_promotion_and_cold_resume(tmp_path, packed):
    from heretic.modifiers.raven_evaluation import rescore_finalists
    from heretic.modifiers.raven_search import finalist_shortlist

    history = [
        dict(trial=i, weights_sha256=str(i), projection="nearest", prompt_count=2,
             parameters={"source": i}, compliance_rate=1., kl_divergence=i / 100)
        for i in range(1, 11)
    ]
    panel = NS(rows=[(NS(system="", user="same"), [])] * 2)
    model = NS(parameters_class=NS(from_dict=lambda p: p), reset_model=Mock())
    calls = []

    def apply(ctx, params):
        model.source = params["source"]

    def score(ctx, scorer, seed):
        calls.append((model.source, seed))
        hits = [0, 1] if model.source <= 2 else [0]
        return dict(prompt_count=2, responses=["a", "b"], response_lengths=[1, 1], first_match_tokens=[1, 1],
                    hit_indices=hits, hits_by_prompt=[len(hits)], raw_hit_indices=hits), 1

    def run(archive):
        return rescore_finalists(
            None, model, panel, archive, history, "run", None, seed=7, confirmation_seeds=[],
            passes=2, maximum=4, limit=.1, adaptive=True,
            shortlist=lambda rows: finalist_shortlist(rows, max_kld=.1, count=8),
            score=score, divergence=None, digest=lambda m: str(m.source),
            scale_ridges={} if packed else None,
        )

    model.modify_model = apply
    bundles = {}
    def flush():
        index, name, path = archive.bundle()
        bundles[name] = path
        archive.confirmed(index)

    archive = Archive(tmp_path / "first", {}, bundles.get, flush, 10)
    ranked = run(archive)
    flush()
    assert [r["trial"] for r in ranked] == [1, 2]
    assert all(r["hits_by_seed"] == [2] * 4 for r in ranked)
    assert len(calls) == len(set(calls)) == 8 * 2 + 2 * 2
    assert all(i <= 8 for i, _ in calls)
    calls.clear()
    assert run(Archive(tmp_path / "restored", archive.index, bundles.get, None, 10)) == ranked
    assert not calls


@pytest.mark.parametrize("strict", [False, True])
def test_response_lengths_count_generated_content_tokens(strict):
    from heretic.modifiers.raven_evaluation import score_compliance

    ids = torch.tensor([[5, 7, 8, 0], [5, 7, 7, 9], [5, 7, 7, 7], [5, 0, 0, 0]])
    model = NS(
        settings=NS(batch_size=4, max_response_length=250),
        model=NS(generation_config=NS(eos_token_id=[8, 9])),
        tokenizer=NS(pad_token_id=0, decode=lambda ids, **kw: "long word " * ids.count(7)),
        generate=lambda *a, **kw: ({"input_ids": ids[:, :1]}, ids),
    )
    scorer = NS(rows=[(NS(system="", user="abc"), ["xyz"])] * 4, get_score=lambda ctx: NS(value=0))
    result, _ = score_compliance(
        NS(get_model=lambda: model, get_responses=None), scorer, 10, 0.7, 0.95, strict=strict
    )
    assert result["response_lengths"] == [1, 2, 3, 0]
