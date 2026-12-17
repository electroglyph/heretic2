"""Paired Raven experiments derived from completed measurements."""

import math
import random
from collections import Counter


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
        shorter = _omit_last(p, rank)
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
    modifier, rows, *, max_kld, interval, clipped_fraction, seed, score
):
    """Recover clipped GP requests, then compare finalists at fixed projection."""

    def key(method, params):
        return method, tuple(sorted(params.items()))

    seen = {key(r["projection"], r["parameters"]) for r in rows}

    def proposal(parent, field, params, origin):
        method = parent["projection"]
        if key(method, params) not in seen and params[
            "input_fit"
        ] <= modifier.input_fit_limit(params["source"]):
            return dict(params, projection=method), {
                "phase": "matched",
                "parent_trial": parent["trial"],
                "changed_field": field,
                "origin": origin,
            }

    recent = [r for r in rows[-interval:] if r["phase"] == "optimizer" and r["amounts"]]
    for row in sorted(recent, key=score, reverse=True):
        clipped = row["clipped_writers"]
        if not clipped or len(clipped) < clipped_fraction * len(row["amounts"]):
            continue
        applied = {int(k): v for k, v in row["amounts"].items()}
        requested = {int(k): v for k, v in row["requested_amounts"].items()}
        ratios = sorted(applied[i] / requested[i] for i in clipped)
        p = row["parameters"]
        strength = max(0.0625, p["strength"] * 0.9 * ratios[len(ratios) // 2])
        candidate = proposal(
            row, "strength", dict(p, strength=strength), "clipping_control"
        )
        if candidate:
            return candidate

    def priority(row):
        return (
            row["kl_divergence"] >= max_kld,
            -row["compliance_rate"],
            row["kl_divergence"],
        )

    leader = min(rows, key=priority, default=None)
    if (
        leader
        and leader["kl_divergence"] < max_kld
        and leader.get("changed_field", leader.get("adaptive_phase"))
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
        key=priority,
    )
    pool[:2] = sorted(
        pool[:2], key=lambda r: (r["kl_divergence"] >= max_kld, counts[r["trial"]])
    )
    for parent in pool:
        for field, params in matched_candidates(modifier, parent, seed):
            candidate = proposal(parent, field, params, "leader_control")
            if candidate:
                return candidate


def record_comparison(row, parent, field, modifier, scale_projections):
    changed = [k for k, v in row["parameters"].items() if parent["parameters"][k] != v]
    same_projection = row["projection"] == parent["projection"]
    valid = changed == [field]
    if field in ("scale_ridge", "projection"):
        from heretic.modifiers.raven_packed import methods

        valid = (
            not changed
            and not same_projection
            and row["projection"] in methods(scale_projections)
            and parent["projection"] in methods(scale_projections)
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
