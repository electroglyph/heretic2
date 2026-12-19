"""Post-selection Raven diagnostics. Never feed these observations into search."""

import gzip
import json
from contextlib import contextmanager

from safetensors import safe_open


def confirm_finalists(
    ctx, modifier, compliance, archive, ranked, root, seeds, score, weight_digest
):
    """Verify the two pooled leaders on fresh paired draws without reranking."""
    path = root + "/confirmations.json.gz"
    if not seeds or path in archive.index or path in archive.pending:
        return
    results = []
    for row in ranked[:2]:
        try:
            if "projection" in row:
                modifier.method = row["projection"]
            modifier.modify_model(
                ctx, modifier.parameters_class.from_dict(row["parameters"])
            )
            digest = weight_digest(modifier)
            if row["weights_sha256"] != digest:
                raise RuntimeError("Confirmation changed the selected weights")
            for seed in seeds:
                metrics, _ = score(ctx, compliance, seed)
                metrics["response_lengths"] = [len(r) for r in metrics.pop("responses")]
                results.append(
                    {
                        "trial": row["trial"],
                        "seed": seed,
                        "weights_sha256": digest,
                        **metrics,
                    }
                )
        finally:
            modifier.reset_model(ctx)
    if results:
        archive.stage(path, results)


def finalist_arms(arms, finalists):
    """Reuse identical full controls and only trace benign rows for new finalists."""
    labels, digests = {}, {}
    for row in finalists:
        spec = (row["projection"], row["parameters"])
        trial = row["trial"]
        label = next(
            (name for name, arm in arms.items() if arm == spec), f"finalist_{trial}"
        )
        arms[label] = spec
        labels[str(trial)] = label
        digests[label] = row["weights_sha256"]
    return labels, digests


def _benign_drift(chunks, *, benign_only, max_kld):
    """Summarize opening KL and per-prompt mean KL over valid stock continuation steps."""
    import torch

    stride = 1 if benign_only else 2
    kl = torch.cat([chunk["stock_kl"] for chunk in chunks])[::stride].double()
    valid = torch.cat([chunk["valid"] for chunk in chunks])[::stride, 1:].bool()
    steps = valid.sum(1)
    tail = kl[:, 1:].masked_fill(~valid, 0).sum(1) / steps.clamp_min(1)

    def stats(values, rows):
        if not len(values):
            return None
        if not torch.isfinite(values).all():
            raise ValueError("Nonfinite held-out KL")
        return {
            "n": len(values),
            "mean": values.mean().item(),
            "median": values.quantile(0.5).item(),
            "p95": values.quantile(0.95).item(),
            "maximum": values.max().item(),
            "worst_row": rows[values.argmax()].item(),
            "above_max_kld": int((values > max_kld).sum()),
        }

    rows = torch.arange(len(kl)) * 2
    opening = stats(kl[:, 0], rows)
    opening["continuation"] = stats(tail[steps > 0], rows[steps > 0])
    return opening


def summarize_drift(archive, root, plan, finalists, batch_size, max_kld):
    """Read only the KL and validity columns, even for large activation archives."""
    tails = {}
    for arm in plan["arms"]:
        benign_only = arm not in plan["full_arms"]
        chunks = []
        for start in range(0, plan["n"], batch_size):
            if benign_only and start % 2 and batch_size == 1:
                continue
            with safe_open(
                str(archive.path(f"{root}/{arm}/stock-{start:04d}.safetensors")),
                framework="pt",
            ) as f:
                chunks.append({k: f.get_tensor(k) for k in ("stock_kl", "valid")})
        tails[arm] = _benign_drift(chunks, benign_only=benign_only, max_kld=max_kld)
        if tails[arm]["n"] != plan["n"] // 2:
            raise RuntimeError(f"Incomplete benign diagnostics for {arm}")
    for row in finalists:
        row["benign_kl"] = tails[plan["finalist_arms"][str(row["trial"])]]
    return tails


def behavioral_discovery(rows, stock, winner, best_trial, max_kld):
    """Compare the initial prediction with the final selection."""
    control = next((r for r in rows if r.get("phase") == "window_seed"), None)
    report = {
        "control_trial": control["trial"] if control else None,
        "adaptive_completed": sum("adaptive_phase" in r for r in rows),
        "clipping_controls": sum(r.get("origin") == "clipping_control" for r in rows),
        "trials_with_clipping": sum(bool(r.get("clipped_writers")) for r in rows),
        "matched_trials": sum(r["phase"] == "matched" for r in rows),
        "local_controls": [
            {
                "trial": r["trial"],
                "parent": r["parent_trial"],
                **({"projection": r["projection"]} if "projection" in r else {}),
                "fraction": r["parameters"]["local_fraction"],
                "delta_kl": r["delta_kl"],
                "added": len(r["added_hits"]),
                "lost": len(r["lost_hits"]),
            }
            for r in rows
            if r["phase"] == "local_control"
            or r.get("changed_field") == "local_fraction"
        ],
        "selected": None,
    }
    leader = None
    report["eligible_progress"] = []
    for row in rows:
        if best_trial([leader, row] if leader else [row]) is row:
            leader = row
            report["eligible_progress"].append(
                [row["trial"], row["compliance_rate"], row["kl_divergence"]]
            )
    paired = next((r for r in rows if r["phase"] == "projection_control"), None)
    paired_parent = control
    if not paired:
        paired = next((r for r in rows if r.get("changed_field") == "projection"), None)
        if paired:
            paired_parent = next(
                r for r in rows if r["trial"] == paired["parent_trial"]
            )
    if paired and paired_parent:
        report["projection_control"] = {
            "parent_trial": paired_parent["trial"],
            "same_parameters": paired["parameters"] == paired_parent["parameters"],
            "delta_hits": len(paired["hit_indices"])
            - len(paired_parent["hit_indices"]),
            "delta_kl": paired["kl_divergence"] - paired_parent["kl_divergence"],
        }
    if winner:
        if "kl_per_prompt" in winner:
            values = winner["kl_per_prompt"]
            report["winner_kl_max"] = max(values)
            report["winner_kl_above_mean_limit"] = sum(v > max_kld for v in values)
        p = winner["parameters"]
        report["selected"] = {
            "trial": winner["trial"],
            "source": p["source"],
            "center": p["center"],
            "first": p["center"] - p["left"],
            "last": p["center"] + p["right"],
            "compliance": winner["compliance_rate"],
            "kl": winner["kl_divergence"],
        }
        for name, baseline in (("stock", stock), ("control", control)):
            if baseline is not None:
                report[f"gain_vs_{name}"] = (
                    winner.get("screening", winner)["compliance_rate"]
                    - baseline["compliance_rate"]
                )
    return report


def trace_metrics(live, stock):
    """Reduce dense activations before upload. Keep prompt, step and layer axes."""
    import torch
    import torch.nn.functional as F

    result = {
        key: live[key]
        for key in ("valid", "entropy", "stock_kl", "reverse_kl", "same_top")
    }
    result["top_token"] = live["top_token"]
    if "trace_positions" in live:
        result["trace_positions"] = live["trace_positions"]
        for field in ("x", "y", "residual"):
            layers = []
            keys = (k for k in live if k.startswith(field + "."))
            for key in sorted(keys, key=lambda k: int(k.split(".")[1])):
                a, b = live[key].float(), stock[key].float()
                layers.append(
                    torch.stack(
                        (
                            b.norm(dim=-1),
                            a.norm(dim=-1),
                            (a - b).norm(dim=-1),
                            F.cosine_similarity(a, b, dim=-1),
                        ),
                        dim=-1,
                    )
                )
            result[field] = torch.stack(layers, dim=2)
    return result


def research(
    ctx,
    modifier,
    panel,
    archive,
    history,
    finalists,
    root,
    *,
    projections,
    parallel=None,
    ara,
    fractions,
    objective,
    digest,
    paired_trace,
    trace_per_group,
    steps,
    seed_base,
    max_tokens,
    temperature,
    top_p,
    batch_size,
    max_kld,
):
    """Run diagnostics after selection. Holdout measurements never enter the optimizer."""
    import torch
    from safetensors.torch import load_file, save_file

    from heretic.modifiers.raven_search import Parameters

    model = ctx.get_model()
    if parallel is None:
        parallel = getattr(modifier, "stream_fit", None) is not None

    winner = finalists[0] if finalists else None
    anchor = winner or max(history, key=objective)
    params = anchor["parameters"]
    if projections:
        method = anchor["projection"]
        arms = {"stock": None, "anchor": (method, params)}
        if ara:
            from heretic.modifiers.raven_ara import arms_for, holdout_controls

            arms.update(holdout_controls(params, method, arms=arms_for(modifier, params)))
        for mode in modifier.input_fit_order(params["source"]):
            if mode != params["input_fit"]:
                arms[f"input_fit_{mode}"] = (method, dict(params, input_fit=mode))
        for projection in (*projections, "continuous", "nearest"):
            if projection != method:
                arms[projection] = (projection, params)
        for fraction in [0.0, *fractions]:
            if fraction != params["local_fraction"]:
                arms[f"local_{fraction:g}"] = (
                    method,
                    dict(params, local_fraction=fraction),
                )
        if params["rank"] > 1:
            arms["rank_one"] = (method, dict(params, rank=1))
        arms["half_strength"] = (method, dict(params, strength=params["strength"] / 2))
        if params["left"] + params["right"]:
            arms["endpoint_only"] = (method, params, "only")
            arms["omit_endpoint"] = (method, params, "omit")
        for label, candidates in (
            ("seed", history[:1]),
            (
                "other_best",
                [r for r in history if r["projection"] != method],
            ),
            ("search_leader", history),
        ):
            if candidates:
                row = max(candidates, key=objective)
                spec = (row["projection"], row["parameters"])
                if spec not in arms.values():
                    arms[label] = spec
        full_arms = tuple(arms)
        labels, digests = finalist_arms(arms, finalists)
    else:
        arms = {"stock": None, "anchor": params}
        if ara:
            from heretic.modifiers.raven_ara import arms_for, holdout_controls

            arms.update(holdout_controls(params, arms=arms_for(modifier, params)))
        for fraction in [0.0, *fractions]:
            if fraction != params["local_fraction"]:
                arms[f"local_{fraction:g}"] = dict(params, local_fraction=fraction)
        for mode in range(modifier.input_fit_limit(params["source"]) + 1):
            if mode != params["input_fit"]:
                arms[f"input_fit_{mode}"] = dict(params, input_fit=mode)
        if params["rank"] > 1:
            arms["rank_one"] = dict(params, rank=1)
        arms["half_strength"] = dict(params, strength=params["strength"] / 2)
        if (params["left"] + params["right"]) and (
            not parallel or len(anchor["amounts"]) > 1
        ):
            arms["endpoint_only"] = arms["omit_endpoint"] = params
        for label, candidate in (
            ("seed", history[0]),
            ("search_leader", max(history, key=objective)),
        ):
            if candidate["parameters"] not in arms.values():
                arms[label] = candidate["parameters"]
        # Existing controls already have paired traces. Extra finalists only need
        # the benign half of the stock prefixes, without additional generation.
        full_arms = tuple(arms)
        labels = {}
        digests = {}
        for candidate in finalists:
            trial = candidate["trial"]
            spec = candidate["parameters"]
            label = next(
                (
                    key
                    for key in full_arms
                    if key not in ("endpoint_only", "omit_endpoint")
                    and arms[key] == spec
                ),
                f"finalist_{trial}",
            )
            arms[label] = spec
            labels[str(trial)] = label
            digests[label] = candidate["weights_sha256"]
    plan = {
        "full_arms": list(full_arms),
        "finalist_arms": labels,
        "anchor_trial": anchor["trial"],
        "eligible": winner is not None,
        "arms": arms,
        "n": len(panel),
        "trace_rows": min(len(panel), 2 * trace_per_group),
        "steps": steps,
    }
    plan_path = root + "/plan.json.gz"
    if plan_path not in archive.index:
        archive.stage(plan_path, plan)
    elif json.loads(
        gzip.decompress(archive.path(plan_path).read_bytes())
    ) != json.loads(json.dumps(plan)):
        raise RuntimeError("Research panel or controls changed")
    size = model.settings.batch_size
    stops = {model.tokenizer.eos_token_id, model.tokenizer.pad_token_id}
    if not projections:
        eos = model.model.generation_config.eos_token_id
        stops.update(eos if isinstance(eos, list) else [eos])
    batches = list(range(0, len(panel), size))
    expected = set()

    @contextmanager
    def apply(arm):
        spec = arms[arm]
        try:
            if spec:
                if projections:
                    modifier.method = spec[0]
                    modifier.modify_model(ctx, Parameters(**spec[1]))
                    if arm in digests and digest(modifier) != digests[arm]:
                        raise RuntimeError(
                            "Research replay changed the selected packed weights"
                        )
                    if len(spec) == 3:
                        end = params["center"] + params["right"]
                        for i, original in modifier.snapshots.items():
                            if (modifier.edits[i].layer == end) == (spec[2] == "omit"):
                                matrix = modifier.edits[i].module.matrix
                                matrix.packed = original
                                if hasattr(matrix.tile, "cache_clear"):
                                    matrix.tile.cache_clear()
                else:
                    modifier.modify_model(ctx, Parameters(**spec))
                    if arm in digests and digest(modifier) != digests[arm]:
                        raise RuntimeError(
                            f"Research replay changed the weights for {arm}"
                        )
                    if arm in ("endpoint_only", "omit_endpoint"):
                        end = (
                            max(modifier.amounts)
                            if parallel
                            else params["center"] + params["right"]
                        )
                        for write in modifier.edits.values():
                            i, weight = write.layer, write.module.weight
                            if weight in modifier.snapshots and (i == end) == (
                                arm == "omit_endpoint"
                            ):
                                weight.copy_(modifier.snapshots[weight])
            yield
        finally:
            modifier.reset_model(ctx)

    def replies(arm, start):
        return f"{root}/{arm}/draws-{start:04d}.json.gz"

    # Generate both reference prefixes first. Use the same seed for each paired batch.
    for arm in full_arms:
        names = {start: replies(arm, start) for start in batches}
        expected.update(names.values())
        missing = [i for i, path in names.items() if path not in archive.index]
        if not missing:
            continue
        print(f"Sampling {arm} on {len(panel)} held-out prompts", flush=True)
        with apply(arm):
            if projections and "block_contrast" in projections and arm != "stock":
                path = f"{root}/geometry/{arm}.json.gz"
                if path not in archive.index and path not in archive.pending:
                    archive.stage(path, {"projection_stats": modifier.metrics,
                                         "amounts": modifier.amounts})
            for start in missing:
                batch = panel[start : start + size]
                seed = seed_base + 100000 + start
                with torch.random.fork_rng():
                    torch.manual_seed(seed)
                    inputs, outputs = model.generate(
                        batch,
                        max_new_tokens=max_tokens,
                        do_sample=True,
                        temperature=temperature,
                        top_p=top_p,
                        **({} if projections else {"top_k": 0}),
                    )
                draws = []
                for j, ids in enumerate(
                    outputs[:, inputs["input_ids"].shape[1] :].tolist()
                ):
                    stop = next((n for n, t in enumerate(ids) if t in stops), len(ids))
                    draws.append(
                        {
                            "row": start + j,
                            "seed": seed,
                            **(
                                {"tokens": ids[:stop]}
                                if arm in ("stock", "anchor")
                                else {}
                            ),
                            "stop": ids[stop : stop + 1],
                            "text": model.tokenizer.decode(
                                ids[:stop], skip_special_tokens=True
                            ),
                        }
                    )
                archive.stage(names[start], draws)
                archive.batch()
    archive.flush()

    # Smaller batches bound memory for teacher-forced traces. Match by row across batch sizes.
    prefixes = {
        source: [
            r["tokens"]
            for start in batches
            for r in json.loads(
                gzip.decompress(archive.path(replies(source, start)).read_bytes())
            )
        ]
        for source in ("stock", "anchor")
    }
    size = batch_size
    batches = range(0, len(panel), size)

    def cache_stock(path, tensors):
        path.parent.mkdir(exist_ok=True, parents=True)
        save_file(
            {
                k: v.contiguous()
                for k, v in tensors.items()
                if k == "head" or k.startswith(("x.", "y.", "residual."))
            },
            str(path),
        )

    benign_batches = [
        start for start in batches if start + start % 2 < min(start + size, len(panel))
    ]
    for arm in [*arms, "stock_repeat"]:
        tasks = []
        benign_only = arm in arms and arm not in full_arms
        for source in ("stock",) if benign_only else ("stock", "anchor"):
            for start in benign_batches if benign_only else batches:
                if arm == "stock_repeat" and start >= 2 * trace_per_group:
                    continue
                suffix = f"{source}-{start:04d}.safetensors"
                name = f"{root}/{arm}/{suffix}"
                expected.add(name)
                if name not in archive.index:
                    tasks.append((source, start, suffix, name))
        if not tasks:
            continue
        print(f"Measuring {arm} on paired continuations", flush=True)
        # Rebuild missing stock traces on cold resume before applying any edit.
        if arm != "stock":
            for source, start, suffix, _ in tasks:
                cache = archive.folder / "local" / suffix
                if not cache.exists():
                    batch = panel[start : start + size]
                    prefix = prefixes[source][start : start + size]
                    trace_count = min(len(batch), max(0, 2 * trace_per_group - start))
                    cache_stock(
                        cache, paired_trace(model, batch, prefix, trace_count, None)
                    )
        with apply("stock" if arm == "stock_repeat" else arm):
            for source, start, suffix, name in tasks:
                batch = panel[start : start + size]
                prefix = prefixes[source][start : start + size]
                stock = None
                cache = archive.folder / "local" / suffix
                if arm != "stock":
                    reference = load_file(str(cache))
                    stock = reference["head"]
                if benign_only:
                    selection = slice(start % 2, None, 2)
                    batch, prefix, stock = (
                        batch[selection],
                        prefix[selection],
                        stock[selection],
                    )
                tensors = paired_trace(
                    model,
                    batch,
                    prefix,
                    0
                    if benign_only
                    else min(len(batch), max(0, 2 * trace_per_group - start)),
                    stock,
                )
                if arm == "stock":
                    cache_stock(cache, tensors)
                    reference = tensors
                metrics = trace_metrics(tensors, reference)
                if projections:
                    metrics["positions"] = tensors["positions"]
                del reference
                archive.stage(name, metrics)
                if arm != "stock_repeat" or name != tasks[-1][-1]:
                    archive.batch()
    if projections and "block_contrast" in projections:
        expected.update(f"{root}/geometry/{arm}.json.gz" for arm in full_arms if arm != "stock")
    if expected - archive.index.keys() - archive.pending.keys():
        raise RuntimeError("Incomplete holdout archive")
    tails = summarize_drift(archive, root, plan, finalists, size, max_kld)
    archive.stage(
        root + "/complete.json.gz",
        {"plan": plan, "files": sorted(expected), "benign_kl": tails},
    )
    archive.flush()
