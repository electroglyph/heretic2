"""Paired research diagnostics only. Eligibility always requires the full panel."""

import math
from itertools import combinations

import numpy as np


def allocation(values, budget):
    """Rows are independent controls, columns are aligned panel items."""
    values = np.asarray(values, dtype=float)
    if values.ndim != 2 or len(values) < 2 or not np.isfinite(values).all():
        raise ValueError("Need complete finite controls")
    size = values.shape[1]
    if not 4 <= budget <= size:
        raise ValueError("Invalid stratified budget")
    groups = np.array_split(values.mean(0).argsort(), 4)
    capacities = np.array(list(map(len, groups)))
    differences = np.array([x - y for x, y in combinations(values, 2)])
    variance = np.array([differences[:, g].var(axis=1).mean() for g in groups])
    weights = variance * (capacities / size) ** 2
    counts = np.ones(4, dtype=int)
    for _ in range(budget - 4):
        gain = weights / (counts * (counts + 1))
        counts[np.argmax(np.where(counts < capacities, gain, -1))] += 1
    return groups, counts


def paired_kl(run, ids, pair, controls, budget, seed, measure, save, resume=None):
    """Compute a diagnostic difference, checkpointing each edit and prompt.

    Controls map same-run weight digests to complete prompt-ID keyed measurements.
    measure(digest, prompt_id) returns first-token KL. save persists a JSON snapshot.
    """
    ids, pair = list(ids), list(pair)
    if (
        not run
        or not ids
        or len(set(ids)) != len(ids)
        or len(pair) != 2
        or len(set(pair)) != 2
    ):
        raise ValueError("Invalid run, panel or pair")
    if not isinstance(seed, int) or not isinstance(budget, int) or budget <= 0:
        raise ValueError("Expected integer seed and positive integer budget")
    refs = {
        k: controls[k]
        for k in sorted(controls)
        if k not in pair and set(controls[k]) == set(ids)
    }
    rng = np.random.default_rng(seed)
    probabilities = dict.fromkeys(ids, 1.0)
    selected = ids.copy()
    if len(refs) >= 2 and 4 <= budget < len(ids):
        groups, counts = allocation(
            [[r[i] for i in ids] for r in refs.values()], budget
        )
        selected = []
        for group, n in zip(groups, counts, strict=True):
            probabilities.update({ids[i]: float(n / len(group)) for i in group})
            selected.extend(ids[i] for i in group[rng.random(len(group)).argsort()[:n]])
    plan = {
        "run": run,
        "ids": ids,
        "pair": pair,
        "controls": refs,
        "budget": budget,
        "seed": seed,
        "selected": selected,
        "probabilities": probabilities,
        "rng": rng.bit_generator.state,
    }
    if resume is not None and resume["plan"] != plan:
        raise ValueError("Changed paired KL plan")
    results = (
        {k: {} for k in pair}
        if resume is None
        else {k: dict(resume["results"][k]) for k in pair}
    )
    for i in selected:
        for k in pair:
            seen = i in results[k]
            value = float(results[k][i] if seen else measure(k, i))
            if not math.isfinite(value):
                raise ValueError("Invalid KL measurement")
            if not seen:
                results[k][i] = value
                save(
                    {"plan": plan, "results": {d: r.copy() for d, r in results.items()}}
                )
    a, b = pair
    return math.fsum(
        (results[a][i] - results[b][i]) / probabilities[i] for i in selected
    ) / len(ids)
