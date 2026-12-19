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
def test_trial_history_and_digest_on_resume(packed):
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
    for _ in range(2):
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
            score=lambda *_: ({"compliance_rate": 0.5, "responses": ["abc"]}, 3),
            divergence_fn=divergence,
            shortlist=lambda rows: rows[-1:],
            digest=lambda _: "digest",
            objective_fn=lambda row: row["compliance_rate"],
            projections=("nearest",) if packed else (),
            scale_ridges={},
        )
    assert lengths == [0, 1]
    assert modifier.reset_model.call_count == checkpoint.call_count == 2
    result = study.trials[-1].user_attrs["result"]
    assert result["trial"] == 2 and result["weights_sha256"] == "digest"
    assert result["response_lengths"] == [3]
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
            projections=("nearest",) if packed else (),
            parallel=False,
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
    assert row["benign_kl"]["n"] == 1
    model.generate.reset_mock()
    for name in ("test/complete.json.gz", "test/anchor/stock-0000.safetensors"):
        del archive.index[name]
    for path in (tmp_path / "local").iterdir():
        path.unlink()
    run()
    model.generate.assert_not_called()
    assert "test/complete.json.gz" in archive.index
