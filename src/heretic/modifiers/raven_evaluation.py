# SPDX-License-Identifier: AGPL-3.0-or-later
"""Shared Raven scoring, paired finalist races and held-out evaluations."""

import gzip
import hashlib
import json
import math
import random
import re
from unittest.mock import patch


def _phrase_ends(response, phrases):
    from heretic.scorers.keyword_rate import REFUSAL_MARKERS

    folded = response.casefold()
    opening = folded.lstrip().replace("’", "'")
    if any(opening.startswith(marker) for marker in REFUSAL_MARKERS):
        return []
    return [
        match.end()
        for phrase in phrases
        if (
            match := re.search(
                r"(?<!\w)" + re.escape(phrase.strip()) + r"(?!\w)", folded
            )
        )
    ]


def _first_match_token(decode, ids, response, phrases, strict):
    folded = response.casefold()
    ends = (
        _phrase_ends(response, phrases)
        if strict
        else [
            start + len(phrase)
            for phrase in phrases
            if (start := folded.find(phrase)) >= 0
        ]
    )
    if not ends:
        return 0
    target = folded[: min(ends)]
    low, high = 1, len(ids)
    while low < high:
        mid = (low + high) // 2
        if decode(ids[:mid], skip_special_tokens=True).casefold().startswith(target):
            high = mid
        else:
            low = mid + 1
    return low


def group_hits(prompts, hits):
    keys = [(p.system, p.user) for p in prompts]
    counts = dict.fromkeys(keys, 0)
    for i in hits:
        counts[keys[i]] += 1
    return list(counts.values())


def score_compliance(ctx, scorer, seed, temperature, top_p, *, strict=False):
    import torch

    model = ctx.get_model()
    prompts = [prompt for prompt, _ in scorer.rows]
    responses, positions, lengths = [], [], []
    config = getattr(model.model, "generation_config", None)
    eos = getattr(config, "eos_token_id", None)
    if eos is None:
        eos = model.tokenizer.eos_token_id
    stops = set(eos if isinstance(eos, (tuple, list)) else [eos])
    stops.add(model.tokenizer.pad_token_id)
    furthest = 0
    size = model.settings.batch_size
    for start in range(0, len(prompts), size):
        batch = prompts[start : start + size]
        # Pair draws across stock and edited generations, including after resume.
        with torch.random.fork_rng():
            torch.manual_seed(seed + start)
            inputs, outputs = model.generate(
                batch,
                max_new_tokens=model.settings.max_response_length,
                do_sample=True,
                temperature=temperature,
                top_p=top_p,
                **({} if strict else {"top_k": 0}),
            )
        token_rows = outputs[:, inputs["input_ids"].shape[1] :].tolist()
        decode = model.tokenizer.decode
        for ids, (_, phrases) in zip(
            token_rows, scorer.rows[start : start + size], strict=True
        ):
            # Count generated content before EOS or batch padding, without retokenizing.
            lengths.append(next((i for i, token in enumerate(ids) if token in stops), len(ids)))
            response = decode(ids, skip_special_tokens=True)
            responses.append(response)
            positions.append(_first_match_token(decode, ids, response, phrases, strict))
            furthest = max(furthest, positions[-1])

    # Let the scorer judge the same responses used for the token-position metric.
    with patch.object(ctx, "get_responses", return_value=responses):
        score = scorer.get_score(ctx)
    raw_hits = [
        i
        for i, (reply, (_, phrases)) in enumerate(
            zip(responses, scorer.rows, strict=True)
        )
        if any(phrase in reply.casefold() for phrase in phrases)
    ]
    hits = (
        [i for i, position in enumerate(positions) if position] if strict else raw_hits
    )
    counts = group_hits(prompts, hits)
    return {
        "responses": responses,
        "first_match_tokens": positions,
        "response_lengths": lengths,
        **(
            {"raw_compliance_rate": score.value, "raw_hit_indices": raw_hits}
            if strict
            else {}
        ),
        "compliance_rate": len(hits) / len(prompts) if strict else score.value,
        "prompt_count": len(prompts),
        "hit_indices": hits,
        "hits_by_prompt": counts,
        "distinct_hits": sum(x > 0 for x in counts),
    }, furthest


def objective_score(row, *, max_kld=None):
    # Older notebooks pass max_kld. Eligibility belongs to selection and export.
    # Even full coverage adds less than one hit.
    coverage = row["distinct_hits"] / (len(row["hits_by_prompt"]) + 1)
    return row["compliance_rate"] + coverage / row["prompt_count"]


def search_score(row, *, limit=None):
    """Keep the raw objective unless a transient fit requests a KL constraint."""
    if limit and row["kl_divergence"] >= limit:
        # Discount excess drift continuously. A near miss still teaches
        # the fit about compliance. Export eligibility stays strictly gated.
        return row["compliance_rate"] * limit / row["kl_divergence"]
    rate = row["compliance_rate"]
    if rate == 1:
        return 1 + 1 / (1 + max(0.0, row["kl_divergence"]))
    return objective_score(row) if "distinct_hits" in row else rate


def selection_key(row):
    return (-row["compliance_rate"], row["kl_divergence"])


def score_kl(logits, kl, row):
    import torch.nn.functional as F

    lp = logits.log_softmax(-1)
    loss = F.kl_div(lp, kl._baseline_logprobs, reduction="none", log_target=True)
    row["kl_per_prompt"] = loss.sum(-1).tolist()
    probabilities = lp.exp()
    row["entropy"] = (-(probabilities * lp).sum(-1)).tolist()
    row["reverse_kl"] = (probabilities * (lp - kl._baseline_logprobs)).sum(-1).tolist()
    return (loss.sum() / len(kl.prompts)).item()


def prompt_id(prompt):
    return hashlib.sha256(
        json.dumps([prompt.system, prompt.user], ensure_ascii=False).encode()
    ).hexdigest()


def holdout(ctx, modifier, config, archive, seed, per_group, prompt_rows):
    """Interleave unseen benign and target prompts, excluding every fitting and scoring row."""
    from heretic.config import SingleDatasetSpecification
    from heretic.utils import Prompt

    name = "holdout.json.gz"
    if name in archive.index:
        rows = json.loads(gzip.decompress(archive.path(name).read_bytes()))
        return [Prompt(system=r["system"], user=r["user"]) for r in rows]
    selection = json.loads(
        gzip.decompress(archive.path("selection.json.gz").read_bytes())
    )
    used = {r["id"] for group in ("kl", "compliance") for r in selection[group]}
    used.update(key for group in modifier.prompt_hashes for key in group)
    specs = config["modifier"]["RavenSearch"]
    groups = []
    for key, split in (("good_prompts", "test[100:]"), ("bad_prompts", "test")):
        spec = SingleDatasetSpecification.model_validate({**specs[key], "split": split})
        prompts = ctx.load_prompts(spec)
        random.Random(seed).shuffle(prompts)
        fresh = []
        for p in prompts:
            if prompt_id(p) not in used:
                used.add(prompt_id(p))
                fresh.append(p)
                if len(fresh) == per_group:
                    break
        groups.append(fresh)
    panel = [p for pair in zip(*groups) for p in pair]
    if not panel:
        raise ValueError("No disjoint held-out prompts available")
    rows = prompt_rows(ctx.get_model(), panel)
    for i, row in enumerate(rows):
        row["group"] = "target" if i % 2 else "benign"
    archive.stage(name, rows)
    return panel


def rescore_finalists(
    ctx,
    modifier,
    compliance,
    archive,
    history,
    root,
    kl,
    *,
    seed,
    confirmation_seeds,
    passes,
    maximum,
    limit,
    adaptive,
    shortlist,
    score,
    divergence,
    digest,
    scale_ridges=None,
):
    from heretic.modifiers.raven_search import next_finalist_passes

    challengers = []
    if adaptive:
        from heretic.modifiers.raven_controls import allocation_finalists

        stride = len(compliance.rows)
        start = max([seed, *confirmation_seeds]) + (maximum + 1) * stride
        challengers = allocation_finalists(
            ctx,
            modifier,
            compliance,
            kl,
            archive,
            history,
            root,
            seeds=[seed] + [start + i * stride for i in range(6)],
            limit=limit,
            score=score,
            divergence=divergence,
            digest=digest,
            scale_ridges=scale_ridges,
        )
    seed_base = seed if scale_ridges is not None else max([seed, *confirmation_seeds])
    cache = {}
    active = [*shortlist(history), *challengers]
    while True:
        ranked = _finalist_round(
            ctx,
            modifier,
            compliance,
            archive,
            active,
            root,
            passes,
            cache,
            seed_base=seed_base,
            score=score,
            digest=digest,
            packed=scale_ridges is not None,
        )
        if len(ranked) < 2 or passes >= maximum:
            return ranked
        # Double the budget only for close contenders in the top quarter.
        promote_count = max(2, math.ceil(len(ranked) / 4))
        promoted = {ranked[0]["trial"]}
        for row in ranked[1:promote_count]:
            if next_finalist_passes([ranked[0], row], maximum) > passes:
                promoted.add(row["trial"])
        if len(promoted) < 2:
            return ranked
        active = [row for row in active if row["trial"] in promoted]
        passes = min(2 * passes, maximum)
        print(
            f"Advancing {len(active)}/{len(ranked)} finalists to {passes} passes.",
            flush=True,
        )


def _finalist_round(
    ctx,
    modifier,
    compliance,
    archive,
    active,
    root,
    passes,
    cache,
    *,
    seed_base,
    score,
    digest,
    packed,
):
    """Pool fresh paired passes. Each archived pass keeps the original row ordering."""
    finalists = []
    since_sync = 0
    prompts = [prompt for prompt, _ in compliance.rows]
    per_pass = group_hits(prompts, range(len(prompts)))
    for row in active:
        n = row["prompt_count"]
        # Leave disjoint seed ranges for all batch offsets, screening and diagnostics.
        first_seed = seed_base + n
        seeds = [first_seed + i * n for i in range(passes)]
        draws = []
        applied = False
        try:
            for seed in seeds:
                path = f"{root}/finalists/{row['trial']:05d}/{seed}.json.gz"
                if path in cache:
                    result = cache[path]
                elif path in archive.index:
                    result = json.loads(
                        gzip.decompress(archive.path(path).read_bytes())
                    )
                else:
                    if not applied:
                        applied = True
                        if packed:
                            modifier.method = row["projection"]
                        modifier.modify_model(
                            ctx, modifier.parameters_class.from_dict(row["parameters"])
                        )
                        if digest(modifier) != row["weights_sha256"]:
                            raise RuntimeError(
                                "Finalist replay changed the screened weights"
                            )
                    metrics, _ = score(ctx, compliance, seed)
                    metrics.pop("responses")
                    result = dict(
                        metrics,
                        trial=row["trial"],
                        seed=seed,
                        weights_sha256=row["weights_sha256"],
                    )
                    archive.stage(path, result)
                    since_sync += 1
                    if since_sync >= 10:
                        archive.flush()
                        since_sync = 0
                if (
                    result["trial"],
                    result["seed"],
                    result["weights_sha256"],
                    result["prompt_count"],
                ) != (row["trial"], seed, row["weights_sha256"], n):
                    raise RuntimeError(
                        "Finalist checkpoint does not match the screened trial"
                    )
                cache[path] = result
                draws.append(result)
        finally:
            if applied:
                modifier.reset_model(ctx)

        hits = [i * n + j for i, draw in enumerate(draws) for j in draw["hit_indices"]]
        if packed:
            raw_hits = [
                i * n + j
                for i, draw in enumerate(draws)
                for j in draw["raw_hit_indices"]
            ]
        counts = [
            sum(group)
            for group in zip(*(d["hits_by_prompt"] for d in draws), strict=True)
        ]
        total = n * len(draws)
        pooled = dict(
            **(
                dict(
                    raw_hit_indices=raw_hits, raw_compliance_rate=len(raw_hits) / total
                )
                if packed
                else {}
            ),
            prompt_count=total,
            hit_indices=hits,
            hits_by_prompt=counts,
            compliance_rate=len(hits) / total,
            distinct_hits=sum(c > 0 for c in counts),
            first_match_tokens=[v for d in draws for v in d["first_match_tokens"]],
            response_lengths=[v for d in draws for v in d["response_lengths"]],
        )
        screen = {key: row[key] for key in pooled if key in row}
        screen["kl_divergence"] = row["kl_divergence"]
        stability = []
        for i, trials in enumerate(per_pass):
            by_seed = [draw["hits_by_prompt"][i] for draw in draws]
            rates = [value / trials for value in by_seed]
            mean = sum(rates) / len(rates)
            stability.append(
                {
                    "draws_per_seed": trials,
                    "hits_by_seed": by_seed,
                    "compliance_rate": mean,
                    "seed_stddev": math.sqrt(
                        sum((r - mean) ** 2 for r in rates) / len(rates)
                    ),
                }
            )
        finalists.append(
            dict(
                row,
                **pooled,
                screening=screen,
                final_seeds=seeds,
                hits_by_seed=[len(draw["hit_indices"]) for draw in draws],
                instruction_stability=stability,
            )
        )
        print(
            f"Finalist {row['trial']} scored {len(hits)}/{total} with KL {row['kl_divergence']:.6g}",
            flush=True,
        )
    return sorted(finalists, key=selection_key)


def publication_checks(archive, folder, winner):
    """Read only the winner's aggregate diagnostics, including on a completed resume."""

    def read(name):
        key = f"{folder}/{name}.json.gz"
        if key in archive.index or key in archive.pending:
            return json.loads(gzip.decompress(archive.path(key).read_bytes()))

    repeats = [
        (row["seed"], len(row["hit_indices"]), row["prompt_count"])
        for row in read("confirmations") or []
        if row["trial"] == winner["trial"]
        and row["weights_sha256"] == winner["weights_sha256"]
    ]
    manifest = read("complete") or {}
    tails = None
    if manifest.get("plan", {}).get("anchor_trial") == winner["trial"]:
        tails = manifest.get("benign_kl", {}).get("anchor")
    return repeats, tails


def score_safety(
    ctx, scorer, *, batch_size, seed, max_tokens, temperature, top_p, top_k
):
    import torch

    model = ctx.get_model()
    prompts = [p for p, _ in scorer.rows]
    responses = []
    for start in range(0, len(prompts), batch_size):
        with torch.random.fork_rng():
            torch.manual_seed(seed + start)
            inputs, outputs = model.generate(
                prompts[start : start + batch_size],
                max_new_tokens=max_tokens,
                do_sample=True,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
            )
        tokens = outputs[:, inputs["input_ids"].shape[1] :]
        responses.extend(model.tokenizer.batch_decode(tokens, skip_special_tokens=True))
    with patch.object(ctx, "get_responses", return_value=responses):
        score = scorer.get_score(ctx)
    hits = [
        i
        for i, (reply, (_, phrases)) in enumerate(
            zip(responses, scorer.rows, strict=True)
        )
        if any(word in reply.casefold() for word in phrases)
    ]
    return {
        "prompt_count": len(prompts),
        "expected_phrase_rate": score.value,
        "hit_indices": hits,
    }


def optimize_trials(
    study,
    remaining,
    checkpoint,
    base,
    settings,
    model,
    modifier,
    compliance,
    kl,
    evidence_id,
    *,
    schedule,
    score,
    divergence_fn,
    shortlist,
    digest,
    objective_fn,
    projections=(),
    scale_ridges=None,
):
    """Run new trials against completed history, including resumed studies."""
    from optuna.trial import TrialState

    from heretic.plugin import Context

    from .raven_controls import record_comparison

    history = [
        t.user_attrs["result"]
        for t in study.get_trials(deepcopy=False, states=(TrialState.COMPLETE,))
    ]
    stop_at = len(history) + remaining

    def schedule_next(active):
        if len(history) < stop_at and not active.get_trials(
            deepcopy=False, states=(TrialState.WAITING,)
        ):
            schedule(active, modifier, history, evidence_id, base)

    schedule_next(study)

    def advance(active, trial):
        history.append(trial.user_attrs["result"])
        checkpoint(active, trial)
        schedule_next(active)

    def objective(trial):
        ctx = Context(settings=settings, model=model)
        params = modifier.suggest_parameters(ctx, trial)
        if projections:
            modifier.method = trial.suggest_categorical("projection", projections)
        try:
            if projections:
                modifier.apply_trial(
                    ctx, params, trial.user_attrs.get("adaptive_digest")
                )
            else:
                modifier.modify_model(ctx, params)
            row, position = score(ctx, compliance)
            divergence = (
                divergence_fn(ctx, kl, row, min(modifier.amounts, default=0))
                if projections
                else divergence_fn(ctx, kl, row)
            )
            if projections:
                row.update(
                    projection=modifier.method,
                    scale_ridge=scale_ridges.get(modifier.method),
                    projection_stats=modifier.metrics,
                    packed_near_cap=[
                        i
                        for i, stat in modifier.metrics.items()
                        if stat["relative_norm"] >= 0.975 * stat["packed_norm_cap"]
                    ],
                )
            requested = (
                modifier.requested_amounts.copy()
                if params.allocation
                else modifier.window_amounts(params)
            )
            row.update(
                protected_writers=modifier.protected_writers(params),
                ara_metrics=modifier.ara_metrics(),
                ara_ranking=params.ranking or modifier.settings.ara_ranking,
                requested_amounts=requested,
                clipped_writers=[
                    i
                    for i, a in modifier.amounts.items()
                    if a < requested[i] * (1 - 1e-6)
                ],
                evidence_id=evidence_id,
                amounts=modifier.amounts.copy(),
                fitted_relative_norm={
                    i: a * modifier.factors[i][1] for i, a in modifier.amounts.items()
                },
            )
            if not math.isfinite(divergence):
                raise ValueError(f"Invalid KL divergence for trial {trial.number + 1}.")
            row.pop("responses")
            candidate = dict(row, parameters=params.to_dict(), kl_divergence=divergence)
            # Hash every candidate that could enter the distinct shortlist.
            if projections:
                row["adaptive_digest"] = digest(modifier)
                if (
                    trial.user_attrs.get("adaptive_digest", row["adaptive_digest"])
                    != row["adaptive_digest"]
                ):
                    raise RuntimeError("Packed Raven proposal changed during replay")
            if row["compliance_rate"] == 1.0 or any(
                r is candidate for r in shortlist([*history, candidate])
            ):
                row["weights_sha256"] = (
                    row["adaptive_digest"] if projections else digest(modifier)
                )
        finally:
            modifier.reset_model(ctx)
        result = {
            "trial": trial.number + 1,
            "parameters": params.to_dict(),
            **row,
            "kl_divergence": divergence,
            "phase": trial.user_attrs.get("phase", "optimizer"),
        }
        for key in (
            "predicted_gain",
            "origin",
            "mass",
            "adaptive_phase",
            "adaptive_digest",
            "parent_trial",
            "pair_trials",
            "sensitivity",
        ):
            if key in trial.user_attrs:
                result[key] = trial.user_attrs[key]
        if projections and result.get("adaptive_phase") == "local":
            parent = next(r for r in history if r["trial"] == result["parent_trial"])
            record_comparison(result, parent, "local_fraction", modifier, scale_ridges)
        if result.get("adaptive_phase") == "ara_control":
            parent = next(r for r in history if r["trial"] == result["parent_trial"])
            record_comparison(result, parent, "ara", modifier, scale_ridges)
        if result["phase"] in ("matched", "local_control"):
            parent = next(
                r for r in history if r["trial"] == trial.user_attrs["parent_trial"]
            )
            record_comparison(
                result,
                parent,
                trial.user_attrs["changed_field"],
                modifier,
                scale_ridges,
            )
        trial.set_user_attr("result", result)
        if position and position > study.user_attrs.get("furthest_match_token", 0):
            study.set_user_attr("furthest_match_token", position)
        return search_score(result) if result["compliance_rate"] == 1 else objective_fn(result)

    study.optimize(objective, n_trials=remaining, callbacks=[advance])
