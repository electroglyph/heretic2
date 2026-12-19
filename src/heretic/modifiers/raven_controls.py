"""Paired Raven experiments derived from completed measurements."""

import math
import random
from collections import Counter

from .raven_evaluation import selection_key


def _omit_last(p, rank):
    # Assumes the model has one writer per layer. Only flat windows preserve retained
    # requests exactly under this change in the normalization denominator.
    width = 1 + p["left"] + p["right"]
    if width < 2 or p["decay"] != 1 or p["edge"] != 1 or p["profile_mix"]:
        return None
    strength = p["strength"] * math.sqrt((width - 1) / width)
    if strength < 0.0625:
        return None
    if p["right"]:
        return dict(p, right=p["right"] - 1, strength=strength, rank=rank)
    return dict(
        p, center=p["center"] - 1, left=p["left"] - 1, strength=strength, rank=rank
    )


def matched_candidates(modifier, parent, seed):
    """Test endpoint removal at fixed requests, then independent parameter changes."""
    p = parent["parameters"]
    for rank in dict.fromkeys([p["rank"], 1]):
        shorter = None if getattr(modifier, "stream_fit", None) is not None else _omit_last(p, rank)
        if shorter:
            yield "omit_last" if rank == p["rank"] else "omit_last_rank_one", shorter
    if p["rank"] > 1:
        yield "rank", dict(p, rank=1)
    for mode in modifier.input_fit_order(p["source"]):
        if mode != p["input_fit"]:
            yield "input_fit", dict(p, input_fit=mode)
    for field, candidate in modifier.refinement_probes(
        modifier.parameters_class.from_dict(p)
    ):
        yield field, candidate.to_dict()
    center = p["center"]
    sources = sorted(modifier.bases)
    centers = sorted(modifier.modules)
    low, high = centers[0], centers[-1]
    rng = random.Random(f"{seed}:matched:{parent['trial']}")
    rng.shuffle(sources)
    moves = [i for i in centers if i - p["left"] >= low and i + p["right"] <= high]
    moves.sort(key=lambda i: abs(i - center))

    def extents(side, room):
        old = p[side]
        limit = min(room, modifier.radius)
        # Test adjacent boundaries first.
        options = [old + 1, old - 1, 0, 2 * old + 1, limit]
        options.extend(range(limit + 1))
        return list(dict.fromkeys(x for x in options if 0 <= x <= limit))

    axes = {
        "strength": [max(0.0625, p["strength"] / 2), min(8.0, 2 * p["strength"])],
        "left": extents("left", center - low),
        "right": extents("right", high - center),
        "source": [
            i
            for i in [modifier.source_order[0], *sources]
            if modifier.rank_limit(i) >= p["rank"]
        ],
        "center": moves,
        "ridge": modifier.ridges,
        "rank": list(range(modifier.rank_limit(p["source"]), 0, -1)),
    }
    options = {k: [x for x in dict.fromkeys(v) if x != p[k]] for k, v in axes.items()}
    for j in range(max(map(len, options.values()))):
        for field, values in options.items():
            if j < len(values):
                yield field, {**p, field: values[j]}


def paired_followup(
    modifier, rows, *, max_kld, interval, clipped_fraction, seed, score, optimizer=True
):
    """Recover clipped GP requests, then compare finalists at fixed projection."""

    def key(method, params):
        return method, tuple(sorted(params.items()))

    seen = {key(r.get("projection"), r["parameters"]) for r in rows}

    def proposal(parent, field, params, origin):
        method = parent.get("projection")
        if key(method, params) not in seen and params[
            "input_fit"
        ] <= modifier.input_fit_limit(params["source"]):
            return (
                dict(params, projection=method) if method is not None else params
            ), {
                "phase": "matched",
                "parent_trial": parent["trial"],
                "changed_field": field,
                "origin": origin,
            }

    recent = (
        [r for r in rows[-interval:] if r["phase"] == "optimizer" and r["amounts"]]
        if optimizer
        else []
    )
    for row in sorted(recent, key=score, reverse=True):
        clipped = row["clipped_writers"]
        if not clipped or len(clipped) < clipped_fraction * len(row["amounts"]):
            continue
        applied = {int(k): v for k, v in row["amounts"].items()}
        requested = {int(k): v for k, v in row["requested_amounts"].items()}
        ratios = sorted(applied[i] / requested[i] for i in clipped)
        p = row["parameters"]
        ratio = ratios[len(ratios) // 2]
        # Preserve the floating-point order used by each journal on resume.
        strength = max(
            0.0625,
            p["strength"] * 0.9 * ratio
            if "projection" in row
            else p["strength"] * (0.9 * ratio),
        )
        candidate = proposal(
            row, "strength", dict(p, strength=strength), "clipping_control"
        )
        if candidate:
            return candidate

    leader = min(rows, key=selection_key, default=None)
    if (
        leader
        and leader.get(
            "changed_field",
            leader.get("adaptive_phase") if "projection" in leader else None,
        )
        in ("joint", "fixed_span", "writer_span", "source")
    ):
        for field, q in modifier.strength_probes(
            modifier.parameters_class.from_dict(leader["parameters"])
        ):
            candidate = proposal(leader, field, q.to_dict(), "span_strength")
            if candidate:
                return candidate

    counts = Counter(r["parent_trial"] for r in rows if r["phase"] == "matched")
    pool = sorted(
        (r for r in rows if r["phase"] not in ("matched", "local_control")),
        key=selection_key,
    )
    pool[:2] = sorted(
        pool[:2], key=lambda r: (-r["compliance_rate"], counts[r["trial"]])
    )
    for parent in pool:
        for field, params in matched_candidates(modifier, parent, seed):
            candidate = proposal(parent, field, params, "leader_control")
            if candidate:
                return candidate


def record_comparison(row, parent, field, modifier, scale_projections=None):
    changed = [k for k, v in row["parameters"].items() if parent["parameters"][k] != v]
    if scale_projections is not None and (
        "projection" not in row or "projection" not in parent
    ):
        raise ValueError("Missing projection in packed Raven comparison")
    same_projection = row.get("projection") == parent.get("projection")
    valid = changed == [field]
    if field in ("scale_ridge", "projection"):
        from heretic.modifiers.raven_packed import methods

        valid = (
            scale_projections is not None
            and not changed
            and not same_projection
            and row["projection"] in methods(scale_projections, row_hybrid=True, native=True)
            and parent["projection"] in methods(scale_projections, row_hybrid=True, native=True)
        )
    if field in ("joint", "fixed_span", "writer_span", "ridge_rank"):
        matched = modifier.refinement_probes(
            modifier.parameters_class.from_dict(parent["parameters"])
        )
        valid = any(
            label == field and q.to_dict() == row["parameters"] for label, q in matched
        )
    if field in ("omit_last", "omit_last_rank_one"):
        p = parent["parameters"]
        rank = p["rank"] if field == "omit_last" else 1
        valid = row["parameters"] == _omit_last(p, rank)
    if (
        not valid
        or row["evidence_id"] != parent["evidence_id"]
        or (field not in ("scale_ridge", "projection") and not same_projection)
    ):
        raise ValueError("Matched Raven trial changed more than its intended setting")
    before, after = set(parent["hit_indices"]), set(row["hit_indices"])
    row.update(
        parent_trial=parent["trial"],
        changed_field=field,
        added_hits=sorted(after - before),
        lost_hits=sorted(before - after),
        delta_kl=row["kl_divergence"] - parent["kl_divergence"],
    )


def complementary(rows, limit):
    """Pair disjoint windows when each contributes hits the other lacks."""
    import json
    from itertools import combinations

    def identity(r):
        return r.get("adaptive_digest") or r.get("weights_sha256") or r["trial"]

    by_trial = {r["trial"]: r for r in rows}
    seen = set()
    candidates = {}
    for r in rows:
        if r["parameters"].get("allocation"):
            continue
        if r["parameters"].get("companion"):
            ids = r.get("pair_trials", ())
            if len(ids) == 2 and all(i in by_trial for i in ids):
                seen.add(frozenset(identity(by_trial[i]) for i in ids))
        elif r.get("hits_by_prompt") and 0 < r["compliance_rate"] < 1:
            candidates.setdefault(identity(r), r)
    best = None
    for a, b in combinations(candidates.values(), 2):
        if frozenset((identity(a), identity(b))) in seen:
            continue
        p, q = a["parameters"], b["parameters"]
        if not (
            p["center"] + p["right"] < q["center"] - q["left"]
            or q["center"] + q["right"] < p["center"] - p["left"]
        ):
            continue
        x, y = a["hits_by_prompt"], b["hits_by_prompt"]
        if len(x) != len(y) or a.get("prompt_count") != b.get("prompt_count"):
            continue
        union = [max(i, j) for i, j in zip(x, y, strict=True)]
        extra = sum(union) - max(sum(x), sum(y))
        if extra <= 0:
            continue
        # A ranking heuristic only. The combined edit gets a fresh full screen.
        cost = a["kl_divergence"] + b["kl_divergence"]
        # KL is not additive. Use estimated cost only to break coverage ties.
        within = max(a["kl_divergence"], b["kl_divergence"]) < limit
        key = (min(union), sum(union), extra, within, cost < limit, -cost)
        if best is None or key > best[0]:
            best = key, a, b
    if best:
        _, a, b = best
        spec = json.dumps(
            dict(parameters=b["parameters"], projection=b.get("projection")),
            sort_keys=True,
        )
        params = dict(a["parameters"])
        if "projection" in a:
            params["projection"] = a["projection"]
        return params, dict(
            phase="complementary", companion=spec, pair_trials=[a["trial"], b["trial"]]
        )


def pair_refinements(rows, limit):
    """Refine promising disjoint pairs without losing either writer's projection."""
    import json
    from .raven_options import refinement_factors

    def key(p, projection):
        return projection, tuple(sorted(p.items()))

    seen = {key(r["parameters"], r.get("projection")) for r in rows}
    families = {}
    for row in rows:
        if row["parameters"].get("companion") and row["compliance_rate"]:
            families.setdefault(tuple(row.get("pair_trials", ())), []).append(row)

    # Give new pairs a turn before repeatedly refining the same winning pair.
    leaders = [(len(f), min(f, key=selection_key)) for f in families.values()]
    for _, row in sorted(leaders, key=lambda item: (item[0], selection_key(item[1]))):
        rate, kl = row["compliance_rate"], row["kl_divergence"]
        p = row["parameters"]
        companion = json.loads(p["companion"])
        q = companion["parameters"]
        changes = []
        if rate == 1 and kl >= limit and limit > 0:
            scale = math.sqrt(limit / kl)
            changes.append((scale, scale))
        for factor in refinement_factors(rate, rows):
            changes.extend(((factor, 1), (1, factor), (factor, factor)))
        for left, right in changes:
            a, b = p["strength"] * left, q["strength"] * right
            if not (0.0625 <= a <= 8 and 0.0625 <= b <= 8):
                continue
            spec = dict(companion, parameters=dict(q, strength=b))
            params = dict(p, strength=a, companion=json.dumps(spec, sort_keys=True))
            identity = key(params, row.get("projection"))
            if identity not in seen:
                seen.add(identity)
                yield row, params


def discovery(modifier, rows, seed, projections=()):
    """Reserve same-run discovery independently of the comparison queue."""
    rng = random.Random(f"{seed}:independent:{len(rows)}")

    def pick(field, choices):
        values = sorted(choices)
        counts = Counter(r["parameters"][field] for r in rows)
        least = min(counts[v] for v in values)
        return rng.choice([v for v in values if counts[v] == least])

    center = pick("center", modifier.modules)
    source = pick("source", modifier.bases)

    def extent(room):
        return int(2 ** rng.uniform(0, math.log2(min(room, modifier.radius) + 2))) - 1

    params = dict(
        center=center,
        source=source,
        ridge=pick("ridge", modifier.ridges),
        rank=pick("rank", range(1, modifier.rank_limit(source) + 1)),
        left=extent(center - min(modifier.modules)),
        right=extent(max(modifier.modules) - center),
        strength=2 ** rng.uniform(-4, 2),
        decay=rng.uniform(0.25, 1),
        edge=2 ** rng.uniform(-3, 3),
        secondary=2 ** rng.uniform(-3, 2),
        input_fit=rng.randint(0, modifier.input_fit_limit(source)),
    )
    if modifier.settings.ara:
        from .raven_ara import arms_for

        # Follow-ups must not crowd an arm out of independent discovery.
        coverage = Counter(
            r["parameters"].get("ara", "raven") for r in rows
            if r.get("adaptive_phase") == "independent_coverage"
            or r.get("phase") in ("coverage", "independent_coverage")
        )
        arms = arms_for(modifier, params)
        least = min(coverage[a] for a in arms)
        params["ara"] = rng.choice([a for a in arms if coverage[a] == least])
    if modifier.settings.local_fractions:
        params["local_fraction"] = rng.choice([0.0, *modifier.settings.local_fractions])
    if modifier.settings.norm_profile:
        params["profile_mix"] = rng.random()
    if projections:
        from .raven_packed import silent_projections

        misses = silent_projections(rows)
        # Every projection stays reachable. Reduce the share spent on methods
        # that have failed to transfer across distinct windows in this run.
        if misses:
            params["projection"] = rng.choices(
                projections, weights=[1 / (1 + misses.get(m, 0)) for m in projections]
            )[0]
        else:
            params["projection"] = rng.choice(tuple(projections))
    return params, dict(phase="coverage", adaptive_phase="independent_coverage")


def _defer_matched(rows, params, attrs, interval):
    """Back off repeated Pareto losses, using only this evidence history."""
    if attrs.get("phase") != "matched":
        return False
    parents = {r["trial"]: r for r in rows}
    parent = parents.get(attrs.get("parent_trial"))
    field = attrs.get("changed_field")
    if not parent or field not in parent["parameters"] or field not in params:
        return False
    before, after = parent["parameters"][field], params[field]
    projection = parent.get("projection")
    arm = parent["parameters"].get("ara", "raven")
    if before == after or params.get("projection", projection) != projection:
        return False

    # One vote per distinct parent. A retry that buys either metric restores
    # normal priority immediately, even when the other metric gets worse.
    losses = []
    seen = set()
    for age, row in enumerate(reversed(rows)):
        if row.get("phase") != "matched" or row.get("projection") != projection:
            continue
        p = parents.get(row.get("parent_trial"))
        if not p or p["trial"] in seen or p.get("projection") != projection:
            continue
        original = p["parameters"]
        if original.get("ara", "raven") != arm or original.get(field) != before:
            continue
        if row["parameters"] != dict(original, **{field: after}):
            continue
        if row.get("scale_ridge") != p.get("scale_ridge"):
            continue
        if row.get("weights_sha256") and row["weights_sha256"] == p.get("weights_sha256"):
            continue
        hits = row["compliance_rate"] - p["compliance_rate"]
        kl = row["kl_divergence"] - p["kl_divergence"]
        lost = hits <= 0 and kl >= 0 and (hits < 0 or kl > 0)
        if not losses and (not lost or age + 1 >= 6 * interval):
            return False
        seen.add(p["trial"])
        losses.append(lost)
        if len(losses) == 5:
            return sum(losses) >= 4
    return False


def schedule(
    study,
    modifier,
    rows,
    evidence_id,
    ctx,
    ordinary,
    *,
    budget,
    interval,
    seed,
    limit,
    projections=(),
):
    """Keep paired trials out of single-window optimizer histories."""
    from .raven_sampler import RavenSampler

    if isinstance(getattr(study, "sampler", None), RavenSampler):
        study.sampler.kl_limit = limit
    same = [r for r in rows if r["evidence_id"] == evidence_id]
    n = len(same)
    startup = n < budget
    # Derived trials consume startup budget even though they are excluded
    # from the GP fit. Reserve a free draw if controls took every other slot.
    period = max(4, interval)
    if (
        n >= budget and (n + 1) % period == 0
        and not any(r.get("phase") == "optimizer" for r in same[-(period - 1):])
    ):
        return
    # Keep a fixed boundary in the filtered history. Otherwise every
    # derived edit extends startup by another trial on a cold resume.
    def single(row):
        params = row["parameters"]
        return not any(params.get(k) for k in (
            "companion", "allocation", "memory_read", "memory_write"
        ))

    single_budget = budget if startup else sum(single(r) for r in same[:budget])
    if getattr(modifier, "memory_fit", None):
        # Preserve optimizer slots and the ordinary follow-up schedule.
        slot = n % 2 == 0 if n < budget else n % 4 == 1
        if slot and modifier.settings.adaptive and modifier.enqueue_memory(
            study, ctx, same, limit, startup=n < budget
        ):
            return
        # A global recurrence update cannot be split into independent windows.
        same = [
            r for r in same
            if not r["parameters"].get("memory_read")
            and not r["parameters"].get("memory_write")
        ]
    singles = [r for r in same if single(r)]

    def explore():
        params, attrs = discovery(modifier, singles, seed, projections)
        study.enqueue_trial(params, user_attrs=attrs)

    if (
        n < budget
        and n
        and sum(r["phase"] == "coverage" for r in same) < (n + 1) // max(4, interval)
    ):
        return explore()

    from .raven_packed import projection_control, window_control
    from .raven_native import METHODS

    ridges = {
        m: None
        for m in projections
        if m not in ("probe_fit", "probe_reconstruct", "stochastic", "hybrid", "response_hybrid", "row_hybrid", *METHODS)
    }

    def submit(params, user_attrs):
        # The gain scheduler already accounts for past misses per edit.
        origin = user_attrs.get("origin")
        retryable = origin in ("strength_control", "adaptive_preservation", "geometry", "preservation")
        if origin != "strength_control" and _defer_matched(same, params, user_attrs, interval):
            if retryable:
                return False
            # Reuse the startup slot for discovery. After startup an empty
            # queue lets the optimizer propose the next trial normally.
            return explore() if startup else None
        # Matched controls bypass the normal adaptive packed digest check.
        if (
            projections
            and "projection" in params
            and "adaptive_digest" not in user_attrs
            and user_attrs["phase"] != "compliance"
        ):
            if retryable:
                key = (evidence_id, tuple(sorted(params.items())))
                duplicates = vars(modifier).setdefault("_duplicate_windows", set())
                if key in duplicates:
                    return False
            values = params.copy()
            method = values.pop("projection")
            if "companion" in user_attrs:
                values["companion"] = user_attrs["companion"]
            if "allocation" in user_attrs:
                values["allocation"] = user_attrs["allocation"]
            p = modifier.parameters_class.from_dict(values)
            # Adaptive probes inherit the parent's packing method. An explicit
            # projection comparison keeps its parent only for reporting.
            parent = user_attrs.get("parent_trial")
            if user_attrs.get("changed_field") in ("projection", "scale_ridge"):
                parent = None
            skipped = set()
            while True:
                proposal = modifier._unique_probe(
                    ctx, same, [(user_attrs["phase"], parent, p)], projection=method
                )
                if proposal is not None or user_attrs.get("origin") != "packing_control":
                    break
                # Different methods can produce identical bytes on this parent.
                # Try the remaining unmeasured methods before giving up the slot.
                skipped.add(method)
                control = projection_control(singles, ridges, limit, skipped=skipped, projections=projections)
                if not control:
                    break
                params, user_attrs = control
                method = params["projection"]
            if proposal is None:
                modifier.pending = None
                if retryable:
                    duplicates.add(key)
                    return False
                if user_attrs.get("origin") in ("pair_refinement", "window_projection"):
                    return False
                return explore() if startup else None
            user_attrs = dict(
                user_attrs, adaptive_digest=proposal[1]["adaptive_digest"]
            )
        study.enqueue_trial(params, user_attrs=user_attrs)
        return True

    # Count non-recurrent work for comparison slots. Otherwise the even
    # startup turns for allocation and complementary spans always go to memory.
    n = len(same)
    # At interval two the usual offset coincides with pair refinement.
    allocation_slot = interval + 2 if interval > 2 else interval
    if n and n % (4 * interval) == allocation_slot:
        plan = next(allocation_probes(modifier, ctx, same, limit), None)
        if plan:
            return submit(*plan)
    if projections and n and n % (4 * interval) in (1, 3 * interval + 1):
        if startup:
            control = projection_control(singles, ridges, limit, projections=projections)
            if control:
                return submit(*control)
        for params, attrs in window_control(singles, projections, limit):
            # The same packed bytes stay duplicates as this run grows.
            key = (evidence_id, tuple(sorted(params.items())))
            duplicates = vars(modifier).setdefault("_duplicate_windows", set())
            if key in duplicates:
                continue
            if submit(params, attrs):
                return
            duplicates.add(key)
    if n and n % (4 * interval) == 2 * interval:
        for parent, params in pair_refinements(same, limit):
            attrs = dict(
                phase="complementary",
                origin="pair_refinement",
                parent_trial=parent["trial"],
                pair_trials=parent.get("pair_trials", []),
                companion=params.pop("companion"),
            )
            if projections:
                params["projection"] = parent["projection"]
                if not submit(params, attrs):
                    continue
            else:
                submit(params, attrs)
            return
    if n and n % (4 * interval) == 0:
        pair = complementary(same, limit)
        if pair:
            return submit(*pair)

    class Queue:
        startup_budget = single_budget

        def get_trials(self, *args, **kwargs):
            return study.get_trials(*args, **kwargs)

        enqueue_trial = staticmethod(submit)

    return ordinary(Queue(), modifier, singles, evidence_id, ctx)


def offline_pair(rows, limit):
    pair = complementary(rows, limit)
    if pair:
        params, attrs = pair
        return dict(params, companion=attrs["companion"])


def offline_group_pair(rows, book, seeds, groups, limit):
    """Build group counts from completed offline draws, excluding legacy controls."""
    observed = []
    for row in rows:
        params = row["parameters"].copy()
        if params.pop("recipe", None) != "base":
            continue
        counts = dict.fromkeys(groups, 0)
        for seed in seeds:
            hits = book[row["name"]]["draws"][str(seed)]["hit"]
            for group, hit in zip(groups, hits, strict=True):
                counts[group] += hit
        observed.append(
            dict(row, parameters=params, hits_by_prompt=list(counts.values()))
        )
    return offline_pair(observed, limit)


def sparse_weights(costs, norms, cap, *, maximum=None):
    """Concentrate relative movement on writers with low KL per squared unit.

    The effective number of inverse-cost weights sets the support. Keep
    ties together. Redistribute overflow without crossing the writer cap.
    """
    if (
        not math.isfinite(cap)
        or cap <= 0
        or set(costs) != set(norms)
        or any(
            not math.isfinite(x) or x < 0 for x in (*costs.values(), *norms.values())
        )
    ):
        raise ValueError("Invalid writer sensitivity")
    active = [i for i in norms if norms[i] > 0]
    if len(active) < 2:
        return {}
    price = {i: costs[i] / norms[i] ** 2 for i in active}
    if max(price.values()) == min(price.values()):
        return {}
    floor = max(price.values()) * 1e-6
    weights = {i: 1 / max(price[i], floor) for i in active}
    count = max(
        1, int(sum(weights.values()) ** 2 / sum(w * w for w in weights.values()))
    )
    if maximum is not None:
        count = min(count, max(1, maximum))
    threshold = sorted(weights.values(), reverse=True)[count - 1]
    remaining = {i: norms[i] for i in active if weights[i] >= threshold}
    if len(remaining) == len(active):
        return {}
    budget = min(sum(norms.values()), cap * len(remaining))
    result = {}
    while remaining:
        scale = budget / sum(remaining.values())
        capped = [i for i, n in remaining.items() if n * scale >= cap]
        if not capped:
            result.update(dict.fromkeys(remaining, scale))
            break
        for i in capped:
            result[i] = cap / remaining.pop(i)
            budget -= cap
    return result


def sensitivity_probe(modifier, ctx, rows, limit):
    """Fit on disjoint preservation rows. Store the allocation for exact replay."""
    import hashlib
    import json
    from dataclasses import replace

    import torch

    cfg = modifier.settings
    if not getattr(cfg, "preservation_prompts", None) or ctx is None:
        return
    if any(
        r.get("sensitivity", {}).get("stage") in ("sparse", "backoff")
        and r["compliance_rate"] == 1 and r["kl_divergence"] < limit
        for r in rows
    ):
        return
    tried = {
        r.get("parent_trial")
        for r in rows
        if r["parameters"].get("allocation")
        and r.get("sensitivity", {}).get("stage") != "joint"
    }
    candidates = [
        r
        for r in rows
        if r["trial"] not in tried
        and r["compliance_rate"] > 0
        and not r["parameters"].get("companion")
        and r["parameters"].get("recipe", "base") == "base"
        and r["parameters"]["left"] + r["parameters"]["right"] > 0
        and (
            not r["parameters"].get("allocation")
            or (
                r["kl_divergence"] >= limit
                and r.get("sensitivity", {}).get("stage") == "sparse"
            )
        )
    ]
    if not candidates:
        return
    constrained = len(tried) % 2 and any(r["compliance_rate"] == 1 for r in rows)
    parent = min(candidates, key=lambda r: (
        constrained and r["kl_divergence"] >= limit, selection_key(r)
    ))
    params = parent["parameters"].copy()
    params.pop("recipe", None)
    p = modifier.parameters_class.from_dict(params)
    attrs = {"phase": "sensitivity", "parent_trial": parent["trial"]}
    if "projection" in parent:
        params["projection"] = parent["projection"]
    if p.allocation:
        # Reuse the original isolated costs. A close miss keeps the support
        # and backs off gently. Larger misses can test a smaller writer set.
        previous = json.loads(p.allocation)
        ratio = limit / parent["kl_divergence"]
        maximum = max(1, round(len(previous) * ratio))
        evidence = parent["sensitivity"]
        allocation = {}
        if maximum < len(previous):
            norms = {int(i): v for i, v in evidence["norms"].items()}
            costs = {
                int(i): max(0.0, sum(v) / len(v))
                for i, v in evidence["kl_by_layer"].items()
            }
            allocation = sparse_weights(
                costs, norms, cfg.max_relative_norm * p.boost, maximum=maximum
            )
        if allocation and len(allocation) < len(previous):
            attrs["sensitivity"] = evidence
        else:
            scale = math.sqrt(ratio)
            allocation = {i: a * scale for i, a in previous.items()}
            attrs["sensitivity"] = {"stage": "backoff", "scale": scale}
            if cfg.ara and cfg.explore_preservation and p.preservation == "native":
                params["preservation"] = "adaptive"
    else:
        ids = modifier.prompt_hashes[2]
        cached = getattr(modifier, "_sensitivity_baseline", None)
        packed = "projection" in parent
        model = ctx.get_model()

        def logits(prompts, first):
            if packed:
                return model.get_logits_batched(prompts, first)
            if hasattr(model, "get_logits_batched") or not hasattr(model, "logits"):
                return ctx.get_logits(prompts)
            size = model.settings.batch_size
            return torch.cat(
                [
                    model.logits(prompts[i : i + size])
                    for i in range(0, len(prompts), size)
                ]
            )

        if cached is None or cached[0] != ids:
            lookup = {
                hashlib.sha256(
                    json.dumps([r.system, r.user], ensure_ascii=False).encode()
                ).hexdigest(): r
                for r in ctx.load_prompts(cfg.preservation_prompts)
            }
            prompts = [lookup[h] for h in ids]
            modifier.reset_model(ctx)
            with torch.no_grad():
                stock = (
                    logits(prompts, max(modifier.modules))
                    .detach()
                    .float()
                    .cpu()
                    .log_softmax(-1)
                )
            modifier._sensitivity_baseline = list(ids), stock, prompts
        _, stock, prompts = modifier._sensitivity_baseline
        costs, norms, per_row = {}, {}, {}
        original = getattr(modifier, "method", None)
        try:
            if packed:
                modifier.method = parent["projection"]
            for i in modifier.window_amounts(p):
                single = replace(p, allocation=json.dumps({i: 1.0}))
                modifier.modify_model(ctx, single)
                if i not in modifier.amounts:
                    continue
                norms[i] = modifier.amounts[i] * modifier.factors[i][1]
                with torch.no_grad():
                    lp = logits(prompts, i).detach().float().cpu().log_softmax(-1)
                    values = (stock.exp() * (stock - lp)).sum(-1)
                per_row[i] = values.tolist()
                costs[i] = max(sum(per_row[i]) / len(per_row[i]), 0.0)
        finally:
            modifier.reset_model(ctx)
            if packed:
                modifier.method = original
        allocation = sparse_weights(costs, norms, cfg.max_relative_norm * p.boost)
        if not allocation:
            return
        attrs["sensitivity"] = {
            "stage": "sparse",
            "norms": norms,
            "kl_by_layer": per_row,
        }
    attrs["allocation"] = json.dumps(allocation, sort_keys=True)
    params.pop("allocation", None)
    return params, attrs


def joint_weights(gram, capacity):
    """Keep total relative gain fixed while limiting target and benign drift."""
    import torch

    # First column is the full edit. Remaining columns are writer responses.
    if not torch.isfinite(gram).all() or (gram[:, 0, 0] <= 0).any():
        return
    benign, target = gram.double() / gram[:, :1, :1]
    hessian = benign[1:, 1:] + target[1:, 1:]
    ridge = hessian.diagonal().mean()
    if ridge <= 0:
        return
    hessian.diagonal().add_(ridge)
    step = 1 / torch.linalg.eigvalsh(hessian).max()
    upper = torch.as_tensor(capacity, dtype=torch.double).clamp(1, 2)
    if not (upper > 1).any():
        return
    x = torch.ones_like(upper)
    for _ in range(100):
        y = x - step * (hessian @ (x - 1) + benign[1:, 0])
        # Project onto the capped simplex by finding its common offset.
        lo, hi = (y - upper).min(), y.max()
        for _ in range(30):
            mid = (lo + hi) / 2
            updated = (y - mid).clamp_min(0).minimum(upper)
            if updated.sum() > len(x):
                lo = mid
            else:
                hi = mid
        if (updated - x).norm() < 1e-6:
            x = updated
            break
        x = updated
    if torch.isfinite(x).all() and (x - 1).norm() > 1e-6:
        return x.tolist()


def _joint_panel(modifier, ctx):
    import hashlib
    import json

    cfg = modifier.settings
    groups = []
    for index, spec in ((2, cfg.preservation_prompts), (1, cfg.bad_prompts)):
        hashes = modifier.prompt_hashes[index][:cfg.joint_probe_per_group]
        lookup = {
            hashlib.sha256(
                json.dumps([p.system, p.user], ensure_ascii=False).encode()
            ).hexdigest(): p
            for p in ctx.load_prompts(spec)
        }
        groups.append([lookup[key] for key in hashes])
    count = min(map(len, groups))
    return groups[0][:count] + groups[1][:count]


def _joint_fit(modifier, ctx, p, panel, projection):
    import json
    from dataclasses import replace

    import torch

    model = ctx.get_model()
    original = getattr(modifier, "method", None)

    def response(params):
        if params is not None:
            modifier.modify_model(ctx, params)
        if projection is not None:
            # Never reuse a prefix that includes an edited layer.
            first = min(modifier.amounts) if params is not None else max(modifier.modules)
            logits = model.get_logits_batched(panel, first)
        elif hasattr(model, "logits") and not hasattr(model, "get_logits_batched"):
            size = model.settings.batch_size
            # The local research adapter already returns log probabilities.
            return torch.cat(
                [model.logits(panel[j : j + size]) for j in range(0, len(panel), size)]
            ).float()
        else:
            logits = ctx.get_logits(panel)
        return logits.float().log_softmax(-1)

    def endpoint(remove):
        # Keep vocabulary-sized intermediates on the host, one endpoint at a time.
        features = torch.empty(
            (len(panel), len(layers) + 1, stock.size(-1)), dtype=stock.dtype, device="cpu"
        )
        features[:, 0].copy_(full - stock)
        for j, i in enumerate(layers, 1):
            support = [k for k in layers if k != i] if remove else [i]
            lp = response(replace(p, allocation=json.dumps(dict.fromkeys(support, 1.0))))
            features[:, j].copy_(full - lp if remove else lp - stock)

        # Bound temporary device memory independently of the vocabulary and depth.
        chunk = max(1, (512 << 20) // (features[0].numel() * features.element_size()))
        blocks = []
        for start in range(0, len(panel), chunk):
            matrix = features[start : start + chunk].to(stock.device)
            prob = stock[start : start + chunk].exp().unsqueeze(1)
            matrix.sub_((matrix * prob).sum(-1, keepdim=True)).mul_(prob.sqrt_())
            blocks.append((matrix @ matrix.mT).cpu().double())
        return torch.cat(blocks)

    try:
        modifier.reset_model(ctx)
        if projection is not None:
            modifier.method = projection
        with torch.no_grad():
            stock = response(None)
            full = response(p)
            layers = sorted(modifier.amounts)
            if len(layers) < 2:
                return
            capacity = [
                modifier.writer_caps[i] / (modifier.amounts[i] * modifier.factors[i][1])
                for i in layers
            ]
            if max(capacity) <= 1:
                return
            gram = (endpoint(False) + endpoint(True)) / 2
            weights = joint_weights(
                torch.stack([part.mean(0) for part in gram.chunk(2)]), capacity
            )
    finally:
        modifier.reset_model(ctx)
        if projection is not None:
            modifier.method = original
    if weights:
        return {i: w for i, w in zip(layers, weights, strict=True) if w > 0}


def joint_probe(modifier, ctx, rows, limit):
    """Measure the same writer alone and removed from its live parent."""
    import json

    cfg = modifier.settings
    if (
        not getattr(cfg, "joint_allocation", False)
        or not cfg.preservation_prompts
        or ctx is None
        or len(modifier.prompt_hashes) < 3
        or any(
            r.get("sensitivity", {}).get("stage") == "joint"
            and r["compliance_rate"] == 1 and r["kl_divergence"] < limit
            for r in rows
        )
    ):
        return
    candidates = [
        r for r in rows
        if r["compliance_rate"] > 0
        and not r["parameters"].get("allocation")
        and not r["parameters"].get("companion")
        and r["parameters"].get("recipe", "base") == "base"
        and r["parameters"]["left"] + r["parameters"]["right"] > 0
    ]
    if not candidates:
        return
    parent = min(candidates, key=selection_key)
    if any(
        r.get("parent_trial") == parent["trial"]
        and r.get("sensitivity", {}).get("stage") == "joint"
        for r in rows
    ):
        return
    params = parent["parameters"].copy()
    params.pop("recipe", None)
    p = modifier.parameters_class.from_dict(params)
    panel = _joint_panel(modifier, ctx)
    if not panel:
        return
    allocation = _joint_fit(modifier, ctx, p, panel, parent.get("projection"))
    if not allocation:
        return
    if "projection" in parent:
        params["projection"] = parent["projection"]
    return params, {
        "phase": "sensitivity",
        "parent_trial": parent["trial"],
        "allocation": json.dumps(allocation, sort_keys=True),
        "sensitivity": {"stage": "joint", "per_group": len(panel) // 2},
    }


def clipping_probe(rows, limit):
    """Redistribute capped edit norm to uncapped writers on a repeated window."""
    import json

    def window(row):
        p = row["parameters"]
        return (row.get("projection"), p.get("ara"), p.get("source"),
                p.get("center"), p.get("left"), p.get("right"))

    counts = Counter()
    tested = set()
    candidates = []
    for row in rows:
        p = row["parameters"]
        if row.get("sensitivity", {}).get("stage") == "redistribute":
            tested.add(window(row))
        if p.get("allocation") or p.get("companion") or p.get("recipe", "base") != "base":
            continue
        if p.get("memory_read") or p.get("memory_write"):
            continue
        clipped = set(map(int, row.get("clipped_writers", ())))
        if clipped and row.get("fitted_relative_norm"):
            counts.update((window(row), i) for i in clipped)
            if row["kl_divergence"] >= limit and row["compliance_rate"] > 0:
                candidates.append((row, clipped))
    for row, clipped in sorted(candidates, key=lambda item: selection_key(item[0])):
        key = window(row)
        if key in tested or not any(counts[key, i] > 1 for i in clipped):
            continue
        norms = {int(i): v for i, v in row["fitted_relative_norm"].items() if v > 0}
        capped = clipped & norms.keys()
        free = norms.keys() - clipped
        if not capped or not free:
            continue
        # Reduce total squared norm in proportion to the measured KL excess.
        # Reassign part of the capped share, respecting observed headroom.
        scale = math.sqrt(limit / row["kl_divergence"])
        cap = max(norms[i] for i in capped)
        # Never give a nearly silent writer a large multiplier just because
        # it has headroom. Bound added energy by its own measured energy.
        room = {i: max(0, min(norms[i]**2, cap**2 - norms[i]**2)) for i in free}
        total = sum(room.values())
        if not total:
            continue
        energy = sum(norms[i]**2 for i in capped)
        transfer = min(total, energy * (1 - scale))
        weights = {i: scale * math.sqrt(1 - transfer / energy) for i in capped}
        for i in free:
            extra = transfer * room[i] / total
            weights[i] = scale * math.sqrt(1 + extra / norms[i]**2)
        params = row["parameters"].copy()
        params.pop("recipe", None)
        if "projection" in row:
            params["projection"] = row["projection"]
        return params, dict(phase="sensitivity", parent_trial=row["trial"],
                            allocation=json.dumps(weights, sort_keys=True),
                            sensitivity={"stage": "redistribute"})


def allocation_probes(modifier, ctx, rows, limit):
    """Alternate existing comparison slots. Offline callers can consume both."""
    probes = (joint_probe, sensitivity_probe)
    previous = [r for r in rows if r["parameters"].get("allocation")]
    if limit > 0 and len(previous) % 3 == 2:
        proposal = clipping_probe(rows, limit)
        if proposal:
            yield proposal
    if previous and previous[-1].get("sensitivity", {}).get("stage") == "joint":
        probes = probes[::-1]
    for probe in probes:
        proposal = probe(modifier, ctx, rows, limit)
        if proposal:
            yield proposal


def _allocation_candidates(modifier, parent, seed):
    """Paired redistributions across coarse to fine partitions of the live window."""
    import json
    from dataclasses import replace

    spec = parent["parameters"].copy()
    spec.pop("recipe", None)
    p = modifier.parameters_class.from_dict(spec)
    layers = sorted(modifier.window_amounts(p))
    current = json.loads(p.allocation or "{}")
    base = [current.get(str(i), 0.0) if current else 1.0 for i in layers]
    if len(layers) < 2 or sum(base) <= 0:
        return
    rng = random.Random(seed)
    # Alternate contiguous and shuffled groups. Preserve total requested gain.
    for step in range(40):
        groups = min(len(layers), 2 ** (1 + step % max(1, math.ceil(math.log2(len(layers))))))
        values = [rng.gauss(0, 1) for _ in range(groups)]
        direction = [values[j * groups // len(layers)] for j in range(len(layers))]
        if step % 2:
            rng.shuffle(direction)
        mean = sum(direction) / len(layers)
        peak = max(abs(v - mean) for v in direction)
        if not peak:
            continue
        radius = 2 ** rng.uniform(-4, -1)
        for sign in (1, -1):
            raw = [max(0, a + sign * radius * (v - mean) / peak)
                   for a, v in zip(base, direction, strict=True)]
            factor = sum(base) / sum(raw)
            weights = {i: v * factor for i, v in zip(layers, raw, strict=True) if v}
            yield replace(p, allocation=json.dumps(weights, sort_keys=True))


def adaptive_allocations(
    modifier, ctx, rows, limit, seeds, evaluate, digest, *, state=None, checkpoint=None
):
    """Screen 20 distinct allocations, repeat five twice and confirm two four times.

    evaluate(seed, initial) returns fresh metrics, including KL on the first pass.
    The returned two candidates still need independent finalist scoring.
    """
    import hashlib
    import json

    if not rows or any(r["compliance_rate"] == 1 and r["kl_divergence"] < limit for r in rows):
        return []
    candidates = [
        r for r in rows if r["compliance_rate"] > 0
        and not r["parameters"].get("companion")
        and r["parameters"].get("recipe", "base") == "base"
        and r["parameters"]["left"] + r["parameters"]["right"] > 0
    ]
    if not candidates:
        return []
    if len(set(seeds)) != 7 or len(seeds) != 7:
        raise ValueError("Allocation search requires seven distinct seeds")
    parent = min(candidates, key=lambda r: (
        r["kl_divergence"] >= limit, -r["compliance_rate"], r["kl_divergence"], r["trial"]
    ))
    state = {} if state is None else state
    signature = hashlib.sha256(json.dumps(
        [parent["trial"], parent["parameters"], parent.get("projection"), list(seeds), limit],
        sort_keys=True
    ).encode()).hexdigest()
    if state.setdefault("signature", signature) != signature:
        raise ValueError("Allocation checkpoint belongs to a different search")
    records = state.setdefault("records", {})
    seen = {r.get("weights_sha256") for r in rows}
    seen.add(hashlib.sha256().hexdigest())
    original = getattr(modifier, "method", None)
    offset = max(r["trial"] for r in rows)
    packed = "projection" in parent

    def observe(p, index, passes):
        key = str(index)
        record = records.get(key)
        if record is not None and record["parameters"] != p.to_dict():
            raise ValueError("Changed allocation proposal on resume")
        if record and len(record["draws"]) >= passes:
            return record
        try:
            modifier.modify_model(ctx, p)
            sha = digest(modifier)
            if record is None:
                if sha in seen:
                    return
                record = dict(trial=offset + index, parameters=p.to_dict(), weights_sha256=sha,
                              parent_trial=parent["trial"], phase="allocation", draws=[])
                if packed:
                    record["projection"] = parent["projection"]
            elif sha != record["weights_sha256"]:
                raise RuntimeError("Allocation replay changed weights")
            while len(record["draws"]) < passes:
                i = len(record["draws"])
                result = evaluate(seeds[i], i == 0)
                rate = result["compliance_rate"]
                if not 0 <= rate <= 1:
                    raise ValueError("Invalid allocation compliance")
                if not i:
                    if not math.isfinite(result["kl_divergence"]):
                        raise ValueError("Invalid allocation KL")
                    record["screen"] = result
                    records[key] = record
                record["draws"].append(dict(seed=seeds[i], rate=rate,
                                            hits=result.get("hit_indices")))
                if checkpoint:
                    checkpoint(state)
            return record
        finally:
            modifier.reset_model(ctx)

    def rank(r, passes):
        return (-sum(d["rate"] for d in r["draws"][:passes]), r["screen"]["kl_divergence"], r["trial"])

    try:
        if packed:
            modifier.method = parent["projection"]
        pool = []
        screened = 0
        for index, p in enumerate(_allocation_candidates(modifier, parent, seeds[0]), 1):
            r = observe(p, index, 1)
            if r is None:
                continue
            seen.add(r["weights_sha256"])
            if r["screen"]["kl_divergence"] < limit:
                pool.append(r)
            screened += 1
            if screened >= 20:
                break
        previous = 1
        for keep, passes in ((5, 3), (2, 7)):
            pool = sorted(pool, key=lambda r: rank(r, previous))[:keep]
            for r in pool:
                p = modifier.parameters_class.from_dict(r["parameters"])
                observe(p, r["trial"] - offset, passes)
            previous = passes
        return [
            dict(r["screen"], **r, allocation_rate=-rank(r, 7)[0] / 7)
            for r in sorted(pool, key=lambda r: rank(r, 7))
        ]
    finally:
        if packed:
            modifier.method = original


def allocation_finalists(ctx, modifier, compliance, kl, archive, history, root, *,
                         seeds, limit, score, divergence, digest, scale_ridges=None):
    """Add generation-guided challengers without displacing regular finalists."""
    import gzip
    import json

    prefix = root + "/allocations/"
    paths = [k for k in archive.index if k.startswith(prefix)]
    state = {}
    if paths:
        state = json.loads(gzip.decompress(archive.path(max(paths)).read_bytes()))

    def count():
        return sum(len(r["draws"]) for r in state.get("records", {}).values())

    saved = count()

    def checkpoint(current, final=False):
        nonlocal saved
        n = count()
        if n > saved and (final or n - saved >= 10):
            archive.stage(f"{prefix}{n:04d}.json.gz", current)
            if not final:
                archive.flush()
            saved = n

    def evaluate(seed, initial):
        metrics, _ = score(ctx, compliance, seed)
        metrics.pop("responses")
        if initial:
            args = () if scale_ridges is None else (min(modifier.amounts, default=0),)
            metrics["kl_divergence"] = divergence(ctx, kl, metrics, *args)
            metrics.update(
                requested_amounts=modifier.requested_amounts.copy(),
                amounts=modifier.amounts.copy(),
                ara_metrics=modifier.ara_metrics(),
                fitted_relative_norm={
                    i: a * modifier.factors[i][1] for i, a in modifier.amounts.items()
                },
                clipped_writers=[
                    i for i, a in modifier.amounts.items()
                    if a < modifier.requested_amounts[i] * (1 - 1e-6)
                ],
            )
            if scale_ridges is not None:
                metrics.update(
                    scale_ridge=scale_ridges.get(modifier.method),
                    projection_stats=modifier.metrics.copy(),
                    packed_near_cap=[
                        i for i, stat in modifier.metrics.items()
                        if stat["relative_norm"] >= 0.975 * stat["packed_norm_cap"]
                    ],
                )
        return metrics

    results = adaptive_allocations(
        modifier, ctx, history, limit, seeds, evaluate, digest,
        state=state, checkpoint=checkpoint,
    )
    checkpoint(state, final=True)
    for result in results:
        params = modifier.parameters_class.from_dict(result["parameters"])
        result["ara_ranking"] = params.ranking or modifier.settings.ara_ranking
        result["protected_writers"] = modifier.protected_writers(params)
    return results


def startup_windows(modifier, trials, reserve_count, *, packed=False):
    if not packed and modifier.settings.adaptive:
        # Later proposals depend on completed scores and are recorded in the journal.
        return list(modifier.nominees)
    budget = (
        trials if packed else max(0, trials - len(modifier.settings.local_fractions))
    )
    # Budget matched comparisons before attempting full layer coverage.
    from heretic.modifiers.raven_options import available_controls

    reserve = available_controls(
        modifier, modifier.nominees, budget - len(modifier.nominees), reserve_count
    )
    if reserve < reserve_count:
        # With a short budget the scan itself needs the remaining slots.
        reserve = 0
    return modifier.plan_startup_windows(budget - reserve, reserve_coverage=True)


def next_probe(
    modifier, rows, evidence_id, *, budget, limit, seed, reserve_count, followup
):
    """Choose only the next startup experiment, using completed results."""
    count = sum(r["phase"] != "local_control" for r in rows)
    if len(rows) >= budget:
        return None
    sources, centers = sorted(modifier.bases), sorted(modifier.modules)
    # The analytic score nominates experiments. Only generated answers can win.
    windows = getattr(modifier, "startup_windows", modifier.nominees)
    if count < len(windows):
        candidate = windows[count]
        return candidate["parameters"].copy(), {
            "phase": "window_seed" if not count else "window_scale",
            **{
                key: candidate[key]
                for key in ("predicted_gain", "origin", "mass")
                if key in candidate
            },
        }

    if modifier.stream_fit is not None:
        # Preserve source and center coverage while adapting the remaining slots.
        used = {
            key: {r["parameters"][key] for r in rows}
            for key in ("center", "source", "ridge", "rank")
        }
        missing = max(
            len(set(centers) - used["center"]), len(set(sources) - used["source"])
        )
        room = budget - count
        if room > missing and (count % 2 == 0 or not missing):
            same = [r for r in rows if r.get("evidence_id") == evidence_id]
            seen = {tuple(sorted(r["parameters"].items())) for r in same}
            if getattr(modifier.settings, "compare_input_fits", False):
                for parent, field, params in modifier.matched_probes(same, limit):
                    if tuple(sorted(params.items())) not in seen:
                        return params, {
                            "phase": "matched",
                            "parent_trial": parent["trial"],
                            "changed_field": field,
                        }
            for parent in sorted(same, key=selection_key):
                for field, params in matched_candidates(modifier, parent, seed):
                    if "input_fit" in params and params[
                        "input_fit"
                    ] > modifier.input_fit_limit(params["source"]):
                        continue
                    if tuple(sorted(params.items())) not in seen:
                        return params, {
                            "phase": "matched",
                            "parent_trial": parent["trial"],
                            "changed_field": field,
                        }

    # Spread comparisons across startup so later discoveries get follow-ups too.
    slots = budget - len(windows) - len(modifier.settings.local_fractions)
    from heretic.modifiers.raven_options import available_controls

    reserve = available_controls(modifier, windows, slots, reserve_count)
    if not any(r["compliance_rate"] for r in rows):
        reserve = 0
    done = sum(r["phase"] == "matched" for r in rows)
    if (
        modifier.stream_fit is None
        and slots > 0
        and done < (count - len(windows) + 1) * reserve // slots
    ):
        candidate = followup(modifier, rows, evidence_id)
        if candidate:
            return candidate

    return _coverage(modifier, rows, seed, count)


def _coverage(modifier, rows, seed, count):
    sources, centers = sorted(modifier.bases), sorted(modifier.modules)
    ridges = modifier.ridges
    used = {
        key: {r["parameters"][key] for r in rows}
        for key in ("center", "source", "ridge", "rank")
    }
    rng = random.Random(f"{seed}:coverage:{count}")

    def pick(key, choices):
        return rng.choice([x for x in choices if x not in used[key]] or choices)

    center = pick("center", centers)

    def extent(distance):
        # Draw scale first so narrow windows retain support on deeper models.
        n = min(modifier.radius, distance)
        return min(n, int(2 ** rng.uniform(0, math.log2(n + 2))) - 1)

    source = pick("source", sources)
    params = {
        "center": center,
        "source": source,
        "left": extent(center - centers[0]),
        "right": extent(centers[-1] - center),
        "ridge": pick("ridge", ridges),
        "rank": pick("rank", list(range(1, modifier.rank_limit(source) + 1))),
        "strength": 2 ** rng.uniform(-4, 2),
        "decay": rng.uniform(0.25, 1.0),
        "edge": 2 ** rng.uniform(-3, 3),
        "secondary": 2 ** rng.uniform(-3, 2),
        "profile_mix": rng.random() if modifier.settings.norm_profile else 0.0,
    }
    return params, {"phase": "coverage"}


def schedule_single(
    study,
    modifier,
    rows,
    evidence_id,
    ctx,
    *,
    limit,
    interval,
    budget,
    compliance_seed,
    followup,
    next_probe,
):
    from heretic.modifiers.raven_ara import enqueue

    budget = getattr(study, "startup_budget", budget)
    if enqueue(
        study, modifier, rows, limit, interval, budget, compliance_seed=compliance_seed
    ):
        return
    # Leave the first fifth of startup for discovery and fit comparisons.
    # Then alternate extra probes with the original scheduler. After startup
    # use only alternate follow-up slots, preserving the optimizer's budget.
    n = len(rows)
    if modifier.settings.adaptive and modifier.stream_fit is not None and rows:
        if n < budget:
            slot = n - budget // 5
        else:
            offset = n - budget + 1
            slot = offset // interval if offset % interval == 0 else -1
        if slot >= 0 and slot % 2 == 0:
            proposal = modifier.next_stream_probe(
                ctx, rows, limit, diversify=slot % 4 == 2
            )
            if proposal:
                params, attrs = proposal
                study.enqueue_trial(params, user_attrs=dict(attrs, phase="adaptive"))
                return
    if modifier.settings.adaptive and len(rows) < budget:
        # Optimizer and legacy rows can coexist with adaptive comparisons.
        history = [dict(r, phase=r.get("adaptive_phase", r["phase"])) for r in rows]
        proposal = modifier.next_adaptive_probe(
            ctx,
            history,
            limit,
            budget=budget if modifier.stream_fit is not None else None,
        )
        if proposal:
            params, attrs = proposal
            attrs["phase"] = "window_seed" if not rows else "adaptive"
            study.enqueue_trial(params, user_attrs=attrs)
        return
    if len(rows) >= budget:
        if (len(rows) - budget + 1) % interval:
            return
        plan = followup(modifier, rows, evidence_id, optimizer=True)
    elif rows and rows[0]["phase"] == "window_seed":
        completed = {
            r["parameters"]["local_fraction"]
            for r in rows
            if r["phase"] == "local_control"
        }
        for fraction in modifier.settings.local_fractions:
            if fraction in completed:
                continue
            parent = rows[0]
            params = dict(parent["parameters"], local_fraction=fraction)
            if not modifier.settings.norm_profile:
                params.pop("profile_mix", None)
            if not modifier.input_fit_limit(params["source"]):
                params.pop("input_fit", None)
            study.enqueue_trial(
                params,
                user_attrs={
                    "phase": "local_control",
                    "parent_trial": parent["trial"],
                    "changed_field": "local_fraction",
                },
            )
            return
    if len(rows) < budget:
        plan = next_probe(modifier, rows, evidence_id)
    if plan is None:
        return
    params, attrs = plan
    if not modifier.settings.norm_profile:
        params.pop("profile_mix", None)
    if "input_fit" in params and not modifier.input_fit_limit(params["source"]):
        params.pop("input_fit")
    study.enqueue_trial(params, user_attrs=attrs)


def next_packed_probe(
    modifier,
    rows,
    evidence_id,
    *,
    budget,
    interval,
    limit,
    reserve_count,
    seed,
    projections,
):
    """Choose only the next startup experiment, using completed results."""
    if len(rows) >= budget:
        return None
    from .raven_packed import initial_projection

    def eligible(r):
        return r["kl_divergence"] < limit

    def best_trial(pool):
        return min(pool, key=selection_key, default=None)

    windows = getattr(modifier, "startup_windows", modifier.nominees)
    same = [r for r in rows if r["evidence_id"] == evidence_id]
    seen = {(r["projection"], tuple(sorted(r["parameters"].items()))) for r in same}
    count = sum(r["phase"] == "coverage" for r in same)
    matched = sum(r["phase"] == "matched" for r in same)
    screened = sum(
        r["phase"] in ("window_seed", "window_scale", "adaptive") for r in same
    )
    # A silent edit gets one measured rescaling in either direction. Then
    # explore another location instead of crossing every control on a miss.
    independent = count < len(same) // interval
    if not independent and same and not any(r["compliance_rate"] for r in same):
        parent = same[-1]
        p = parent["parameters"]
        if parent["phase"] != "matched" and limit > 0:
            scale = math.sqrt(limit / max(parent["kl_divergence"], 1e-12))
            q = dict(p, strength=max(0.0625, min(8.0, p["strength"] * scale)))
            if (parent["projection"], tuple(sorted(q.items()))) not in seen:
                return dict(q, projection=parent["projection"]), {
                    "phase": "matched",
                    "parent_trial": parent["trial"],
                    "changed_field": "strength",
                }

    def band(p):
        return (p["left"] + p["right"] + 1).bit_length()

    # Interleave screened, adaptive and independent proposals from the start.
    # Reconstruct the allocation from completed records on every resume.
    remaining = budget - len(rows)
    if (
        not independent
        and any(r["compliance_rate"] for r in same)
        and limit > 0
        and (matched < screened or remaining <= reserve_count - matched)
    ):

        def followups():
            best = best_trial(same)
            for parent in sorted(same, key=selection_key):
                if parent["compliance_rate"] < 1:
                    break
                if eligible(parent):
                    continue
                p = parent["parameters"]
                strength = max(
                    0.0625, p["strength"] * math.sqrt(0.95 * limit / parent["kl_divergence"])
                )
                if strength < p["strength"]:
                    yield (
                        parent,
                        "strength",
                        dict(p, strength=strength),
                        parent["projection"],
                    )
            # Compare projection methods on identical requests before varying the fit.
            if best and best["compliance_rate"]:
                from .raven_packed import silent_projections

                silent = silent_projections(same)
                for method in projections:
                    if method not in silent:
                        yield best, "projection", best["parameters"], method
            for parent, field, params in modifier.matched_probes(same, limit):
                yield parent, field, params, parent["projection"]
            for parent in sorted(same, key=selection_key):
                for field, params in matched_candidates(modifier, parent, seed):
                    yield parent, field, params, parent["projection"]

        for parent, field, params, method in followups():
            if params.get("input_fit", 0) > modifier.input_fit_limit(params["source"]):
                continue
            if (method, tuple(sorted(params.items()))) not in seen:
                return dict(params, projection=method), {
                    "phase": "matched",
                    "parent_trial": parent["trial"],
                    "changed_field": field,
                }

    if not independent and screened <= count:
        # Prefer unseen source/width combinations. Preserve analytic ordering on ties.
        def visits(candidate):
            p = candidate["parameters"]
            return sum(
                r["parameters"]["source"] == p["source"]
                and band(r["parameters"]) == band(p)
                for r in same
            )

        tested = {params for _, params in seen}
        candidates = [
            w for w in windows if tuple(sorted(w["parameters"].items())) not in tested
        ]
        if candidates:
            candidate = min(candidates, key=visits)
            # Use measured same-width results once they have a hit. Otherwise
            # compare projection transfer on the new window before generation.
            width = band(candidate["parameters"])
            leader = best_trial([r for r in same if band(r["parameters"]) == width])
            method = (
                leader["projection"]
                if leader and leader["compliance_rate"]
                else initial_projection(projections)
            )
            return dict(candidate["parameters"], projection=method), {
                "phase": "window_seed" if not same else "window_scale",
                "predicted_gain": candidate.get("predicted_gain"),
            }

    return _coverage(modifier, rows, seed, count)


def schedule_packed(
    study,
    modifier,
    rows,
    evidence_id,
    ctx,
    *,
    limit,
    interval,
    budget,
    compliance_seed,
    seed,
    scale_ridges,
    clipped_fraction,
    score,
    next_probe,
    projections=None,
):
    from heretic.modifiers.raven_ara import enqueue

    budget = getattr(study, "startup_budget", budget)
    if enqueue(
        study, modifier, rows, limit, interval, budget, compliance_seed=compliance_seed
    ):
        return

    n = len(rows)
    if n >= budget and (n - budget + 1) % interval:
        return
    from .raven_packed import initial_projection, methods, projection_control

    if projections is None:
        projections = methods(scale_ridges)
    initial = initial_projection(projections)
    plan = None
    if n < budget and n % 2:
        plan = projection_control(rows, scale_ridges, limit, projections=projections)
    # Interleave Raven's adaptive windows with packed projection experiments.
    if n >= budget:
        plan = paired_followup(
            modifier,
            [r for r in rows if r["evidence_id"] == evidence_id],
            max_kld=limit,
            interval=interval,
            clipped_fraction=clipped_fraction,
            seed=seed,
            score=score,
        )
    # Alternate routine leader comparisons with further adaptive exploration.
    # A clipped GP request or a newly winning span takes precedence.
    slot = (n - budget + 1) // interval
    if (plan is None and (n >= budget or n % 2 == 0)) or (
        plan and plan[1]["origin"] == "leader_control" and slot % 2 == 0
    ):
        history = [dict(r, phase=r.get("adaptive_phase", r["phase"])) for r in rows]
        leader = min(rows, key=selection_key, default=None)
        projection = initial if n < budget or not leader else leader["projection"]
        proposal = modifier.next_adaptive_probe(
            ctx, history, limit, budget=budget, projection=projection
        )
        if proposal:
            params, attrs = proposal
            plan = params, dict(attrs, phase="adaptive" if n else "window_seed")
    if plan is None and n < budget:
        plan = next_probe(modifier, rows, evidence_id)
    if plan is None:
        return
    params, attrs = plan
    if not modifier.settings.norm_profile:
        params.pop("profile_mix", None)
    if "input_fit" in params and not modifier.input_fit_limit(params["source"]):
        params.pop("input_fit")
    if attrs["phase"] != "coverage":
        params.setdefault("projection", initial)
    study.enqueue_trial(params, user_attrs=attrs)
