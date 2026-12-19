# SPDX-License-Identifier: AGPL-3.0-or-later
"""Shared calibration, search and replay options for dense and packed Raven."""

import math

import torch

from .raven_evaluation import selection_key

RANKINGS = ("power", "load", "efficiency", "gain")
RESTORE = ("row", "slice", "rank3", "rankfit")
OPTIONS = (
    "native",
    "input",
    "orth",
    "dual",
    *RESTORE,
    "input_row",
    "dual_row",
    "adaptive",
)


def clip_residuals(groups):
    """Clip each example and stream independently, retaining injection metadata."""
    for group in groups:
        for i, x in group.items():
            bound = (
                x.float().abs().quantile(1 - x.shape[-1] ** -0.5, dim=-1, keepdim=True)
            )
            group[i] = x.clamp(-bound, bound).to(x)


def axes(rows):
    x = rows.reshape(-1, rows.shape[-1]).double()
    _, s, v = torch.linalg.svd(x, full_matrices=False)
    return v[s > s[0] * max(x.shape) * torch.finfo(rows.dtype).eps].float().contiguous()


def calibrate(calibration, good):
    for source, x in good.items():
        # Each stream has its own direction. Opposing means must not cancel.
        calibration.tensors[f"ara.reference.{source}"] = axes(x.mean(0))


def projector(calibration, kind, i, columns):
    from .raven_projection import InputProjection

    panel = calibration.tensors.get(f"ara.{kind}.preservation.{i}")
    rows = panel[:, -1] if panel is not None else calibration.inputs(kind, "good", i)
    # A narrow sparse write must retain at least one free coordinate.
    count = min(len(rows), len(columns) - 1)
    if count <= 0:
        return lambda x: torch.zeros_like(x)
    return InputProjection(rows[:count], columns)


def adaptive_protect(calibration, write):
    """Find the benign input directions most affected by this particular edit.

    Use calibration only. Weight the sample covariance by squared output
    displacement, then protect its effective rank inside the active columns.
    """
    panel = calibration.tensors.get(f"ara.{write.kind}.preservation.{write.layer}")
    rows = (
        panel[:, -1]
        if panel is not None
        else calibration.inputs(write.kind, "good", write.layer)
    )
    coeff = write.coeff
    columns = coeff.ne(0).any(0).nonzero().flatten()
    if len(columns) < 2 or not len(rows):
        return None
    x = rows.to(coeff)[:, columns].float()
    c = coeff[:, columns].float()
    response = x @ c.T
    energy = (
        ((response @ (write.basis.float().T @ write.basis.float()).to(x)) * response)
        .sum(1)
        .clamp_min(0)
    )
    if not torch.isfinite(energy).all():
        raise ValueError("Nonfinite preservation response")
    if not energy.max():
        return None
    weighted = (
        torch.nn.functional.normalize(x, dim=1)
        * (energy / energy.max()).sqrt()[:, None]
    )
    # The panel is much narrower than the FFN. Work in sample space.
    values, vectors = torch.linalg.eigh((weighted @ weighted.T).double())
    keep = values > values[-1] * max(weighted.shape) * torch.finfo(x.dtype).eps
    values = values[keep]
    if not len(values):
        return None
    rank = min(
        len(columns) - 1,
        len(values),
        max(1, round(float(values.sum().square() / values.square().sum()))),
    )
    axes = (vectors[:, -rank:].T @ weighted.double()) / values[-rank:].sqrt()[:, None]
    axes = torch.linalg.qr(axes.T, mode="reduced").Q.T.float()
    protected = c - (c @ axes.T) @ axes
    write.coeff = coeff.clone()
    write.coeff[:, columns] = protected.to(coeff)
    write.diagnostics["adaptive_rank"] = rank
    if hasattr(write.module, "matrix"):
        # Preserve the scale of observed inputs when augmenting packed regression.
        guard = x.new_zeros(rank, coeff.shape[1])
        guard[:, columns] = axes * (x @ axes.T).norm(dim=0)[:, None]
        return guard
    return None


def protect(calibration, p, write):
    mode = p.preservation
    guards = adaptive_protect(calibration, write) if mode == "adaptive" else None
    if hasattr(write.module, "matrix"):
        write.module.adaptive_guards = guards
    if mode.startswith(("orth", "dual")):
        a = calibration.tensors[f"ara.reference.{p.source}"].to(write.basis)
        write.basis = write.basis - a.T @ (a @ write.basis)
    if mode.startswith(("input", "dual")) and p.ara == "raven":
        columns = write.coeff.ne(0).any(0).nonzero().flatten()
        write.coeff = projector(calibration, write.kind, write.layer, columns)(
            write.coeff
        )
    write.diagnostics["preservation"] = mode


def restoration(mode):
    return "row" if mode.endswith("_row") else mode


def restore(base, delta, mode, coeff, cap):
    """Restore before casting/packing. Never increase the allowed update norm."""
    mode = restoration(mode)
    if mode not in RESTORE:
        return delta
    col = coeff.ne(0).any(0).to(base.device) if mode == "slice" else slice(None)
    w = base[:, col]
    step = delta[:, col]
    limit = cap * base.norm()
    # Back off along the original direction if renormalization exceeds the cap.
    for _ in range(32):
        value = w + step
        norm = value.norm(dim=1, keepdim=True)
        change = (
            torch.where(
                norm > 0,
                value * (w.norm(dim=1, keepdim=True) / norm.clamp_min(1e-30)),
                w,
            )
            - w
        )
        if change.norm() <= limit:
            break
        step = step * 0.5
    else:
        raise ValueError("Could not restore Raven rows within the norm cap")
    if mode == "slice":
        out = torch.zeros_like(base)
        out[:, col] = change
        return out
    if mode.startswith("rank"):
        rank = min(3 if mode == "rank3" else coeff.shape[0], *change.shape)
        # A local generator leaves sampling and other devices untouched.
        rng = torch.Generator(device=base.device)
        q = min(2 * rank + 4, *change.shape)
        omega = torch.randn(
            change.shape[1], q, device=base.device, dtype=base.dtype, generator=rng
        )
        u = torch.linalg.qr(change @ omega).Q
        for _ in range(6):
            u = torch.linalg.qr(change @ torch.linalg.qr(change.T @ u).Q).Q
        left, _, _ = torch.linalg.svd(u.T @ change, full_matrices=False)
        a = u @ left[:, :rank]
        change = a @ (a.T @ change)
    return change


def packed_delta(writer, base, delta, coeff, cap):
    mode = restoration(getattr(writer, "preservation", "native"))
    if mode not in RESTORE:
        return delta
    w = base.flatten(1)
    d = delta.flatten(1)
    if mode == "slice":
        from bonsai_trainer.weights import fwht

        m = writer.matrix

        def native(x):
            return fwht(x, m.block_size) * m.signs

        d = m.rotate(restore(native(w), native(d), mode, coeff, cap))
    else:
        d = restore(w, d, mode, coeff, cap)
    return d.view_as(base)


def suggest(settings, trial):
    if not settings.explore_preservation or not settings.ara:
        return "native", ""
    # Enqueued startup probes must reproduce the weights checked before scoring.
    queued = getattr(trial, "_fixed_params", None)
    if queued:
        # Record both defaults with the same distributions as free trials.
        # Otherwise one queued probe removes them from the GP intersection.
        # Copy the queue so the stored enqueue request stays unchanged.
        trial._fixed_params = {"preservation": "native", "ranking": "", **queued}
    return trial.suggest_categorical(
        "preservation", OPTIONS
    ), trial.suggest_categorical("ranking", ("", *RANKINGS[1:]))


# Keep the categorical domain stable for replay. Compare row restoration
# against native writes before trying more restrictive projections.
_COMPARISON_ORDER = ("native", "row", *(m for m in OPTIONS if m not in ("native", "row")))


def edit_norm(row):
    """Frobenius norm of the complete stored edit, including packed projection."""
    if row.get("edit_norm") is not None:
        return row["edit_norm"]
    writes = row.get("projection_stats") or row.get("ara_metrics")
    if not writes or any("delta_norm" not in w for w in writes.values()):
        return None
    return math.hypot(*(w["delta_norm"] for w in writes.values()))


def geometry_controls(rows, limit):
    """Cross ranks and preservation at fixed strength, then match realized norms."""

    def key(p, method):
        return method, tuple(sorted(p.items()))

    measured = {}
    indexed = 0

    def lookup(params, method):
        # Offline callers append the result while this iterator is suspended.
        nonlocal indexed
        for r in rows[indexed:]:
            measured[key(r["parameters"], r.get("projection"))] = r
        indexed = len(rows)
        return measured.get(key(params, method))

    families = set()
    for anchor in sorted(rows, key=selection_key):
        p = anchor["parameters"]
        method = anchor.get("projection")
        family = p["ara"], method
        if (
            family in families
            or not anchor["compliance_rate"]
            or not edit_norm(anchor)
            or p.get("allocation")
            or p.get("companion")
            or p["preservation"] not in ("native", "adaptive")
            or anchor.get("origin") == "geometry"
        ):
            continue
        # A rank-one leader can only be compared to a rank supported by its source.
        high = max(
            r["parameters"]["rank"]
            for r in rows
            if r["parameters"]["source"] == p["source"]
        )
        if high == 1:
            continue
        families.add(family)
        ranks = (p["rank"], 1 if p["rank"] > 1 else high)
        modes = (
            p["preservation"],
            "adaptive" if p["preservation"] == "native" else "native",
        )
        for mode in modes:
            base = dict(p, preservation=mode)
            parent = lookup(base, method)
            if parent is None:
                yield anchor, base
                parent = lookup(base, method)
                if parent is None:
                    continue
            other = dict(base, rank=ranks[1])
            peer = lookup(other, method)
            if peer is None:
                yield parent, other
                peer = lookup(other, method)
                if peer is None:
                    continue
            target, actual = edit_norm(parent), edit_norm(peer)
            if not target or not actual or math.isclose(target, actual, rel_tol=1e-3):
                continue
            # One measured correction per pair. Rounding can make this approximate.
            strength = other["strength"] * target / actual
            corrected = dict(other, strength=strength)
            if 0.0625 <= strength <= 8 and key(corrected, method) not in measured:
                yield peer, corrected


def comparisons(rows, limit, *, geometry=True):
    """Rotate through matched controls using only the current study's measurements."""
    if geometry:
        yield from geometry_controls(rows, limit)
    seen = set()

    def key(p, method):
        return method, tuple(sorted(p.items()))

    for r in rows:
        seen.add(key(r["parameters"], r.get("projection")))
    leaders = {}
    for r in sorted(rows, key=selection_key):
        leaders.setdefault((r["parameters"]["ara"], r.get("projection")), r)
    # Prioritize options with the fewest actual observations, including GP trials.
    from collections import Counter

    coverage = Counter(
        (r["parameters"]["preservation"], r["parameters"]["ara"], r.get("projection"))
        for r in rows
    )
    tasks = []
    for mode in _COMPARISON_ORDER:
        for (arm, method), r in leaders.items():
            p = dict(r["parameters"], preservation=mode)
            if key(p, method) not in seen:
                tasks.append((coverage[mode, arm, method], r, p))
    for rank in RANKINGS:
        for (arm, method), r in leaders.items():
            p = dict(r["parameters"], ranking="" if rank == "power" else rank)
            if (
                arm != "raven"
                and rank != (r["parameters"]["ranking"] or "power")
                and key(p, method) not in seen
            ):
                count = sum(
                    (t["parameters"]["ranking"] or "power") == rank
                    and t["parameters"]["ara"] == arm
                    and t.get("projection") == method
                    for t in rows
                )
                tasks.append((count, r, p))
    for _, r, p in sorted(tasks, key=lambda t: t[0]):
        yield r, p


def offline_options(paired):
    """One-factor controls on the activation nominees of this calibration."""
    base = [(name, p) for name, p in paired.items() if not p["input_fit"]]
    for mode in _COMPARISON_ORDER[1:]:
        for name, p in base:
            yield f"{name}-{mode}", dict(p, preservation=mode)
    for name, p in base:
        if p["ara"] != "raven":
            for rank in RANKINGS[1:]:
                yield f"{name}-{rank}", dict(p, ranking=rank)


def restore_references(modifier, fit):
    for i in modifier.bases:
        calibrate(modifier.ara, {i: fit.get_tensor(f"g.h.{i}").float()})


def continuous_hook(write, amount, cap):
    """Apply the same continuous request used for PTQ projection diagnostics."""
    m = write.module.matrix
    u = write.basis.to(m.signs.device) * amount
    v = write.coeff.to(m.signs.device)
    if restoration(getattr(write.module, "preservation", "native")) in RESTORE:
        w = m.tile(0, m.rows, m.signs.device, None, None, dtype=torch.float32)
        delta = packed_delta(write.module, w, u @ m.rotate(v), v, cap)
        return lambda module, args, output: (
            output + (m.rotate(args[0].float()) @ delta.T).to(output)
        )
    return lambda module, args, output: (
        output + ((args[0].float() @ v.T) @ u.T).to(output)
    )


def check_destination(model_id, repo_id):
    """Reject stock and legacy destinations before any Hub mutation."""
    import re

    name = repo_id.rsplit("/", 1)[-1]
    base = model_id.rsplit("/", 1)[-1]
    if repo_id.casefold() == model_id.casefold() or re.fullmatch(
        re.escape(base) + r"-(?:Sparrow|Raven)(?:-v[0-9]+)?(?:-LoRA)?",
        name,
        re.IGNORECASE,
    ):
        raise RuntimeError(
            f"Refusing to write the behavioral search to legacy repository {repo_id}."
        )


def restore_journal(journal, path, summary):
    import gzip
    import hashlib

    data = gzip.decompress(journal.read_bytes())
    if hashlib.sha256(data).hexdigest() != summary.get("journal_sha256"):
        raise RuntimeError("Raven journal does not match the saved summary.")
    temp = path.with_suffix(".partial")
    temp.write_bytes(data)
    temp.replace(path)


def available_controls(modifier, windows, slots, requested):
    """A coverage trial can visit at most one new center and one new source."""
    missing = max(
        len(set(values) - {w["parameters"][key] for w in windows})
        for key, values in (("source", modifier.bases), ("center", modifier.modules))
    )
    return min(requested, max(0, slots - missing))


def orthogonal_contrasts(contrasts, good, source):
    """Remove all reference stream means before constructing the source SVD."""
    a = axes(good[source].mean(0))
    result = {}
    for i, x in contrasts.items():
        y = x - (x @ a.T) @ a
        if y.norm() > 1e-6 * x.norm():
            result[i] = y / y.norm()
    if source not in result:
        raise ValueError(f"Reference span consumes source {source}")
    return result


BOOSTS = (1.0, 1.125, 1.25, 1.5, 2.0, 3.0, 4.0)
# Preserve the coarse exploration grid and its endpoints. Use finer binary
# fractions for small steps and for bisecting measured brackets.
_COARSE_GAINS = tuple(i / 32 for i in range(16, 129))
GAIN_GRID = tuple(i / 256 for i in range(128, 1025))


def _next_gain(history, perfect):
    """Use only matched measurements, with identical projection and edit settings."""
    hits = [g for g, r in history.items() if r["compliance_rate"] == 1]
    if perfect and not hits:
        return
    if hits:
        high = min(hits)
        low = max((g for g in history if g < high), default=GAIN_GRID[0])
        interior = [g for g in GAIN_GRID if low <= g < high and g not in history]
        if interior:
            return history[high], min(interior, key=lambda g: abs(g - (low + high) / 2))
        return

    # A multiplier inherited by a different writer or window needs its own
    # unscaled control before the search can infer a response to strength.
    if 1.0 not in history:
        parent = min(history.values(), key=selection_key)
        if parent["compliance_rate"] > 0:
            return parent, 1.0
        return
    levels = sorted(g for g in history if g >= 1)
    best = max(levels, key=lambda g: (history[g]["compliance_rate"], -g))
    parent = history[best]
    rate = parent["compliance_rate"]
    if not 0 < rate < 1:
        return
    if best < levels[-1]:
        # On a regression test the gap once, then leave this edit alone.
        higher = [g for g in levels if g > best]
        high = higher[0]
        if len(higher) > 1:
            return
        other = history[high]
        if other["compliance_rate"] < rate:
            interior = [g for g in GAIN_GRID if best < g < high]
            if interior:
                return parent, min(interior, key=lambda g: abs(g - (best + high) / 2))
            return
        # Only cross a plateau if the encoded edit was actually identical.
        digest = parent.get("weights_sha256") or parent.get("adaptive_digest")
        if not digest or digest != (
            other.get("weights_sha256") or other.get("adaptive_digest")
        ):
            return
        parent = other
        step = high - best
        best = high
    else:
        # Near completion, spend at most half the remaining fractional gap.
        step = best * min(0.125, (1 - rate) / 2)
        if len(levels) > 1:
            low = levels[-2]
            previous = history[low]
            improvement = rate - previous["compliance_rate"]
            if improvement <= 0:
                return
            # Conservative secant estimate. Grow only on measured progress.
            progress_step = (best - low) * (1 - rate) / improvement
            step = min(2 * (best - low), progress_step, best * (1 - rate) / 2)
            if parent["kl_divergence"] > previous["kl_divergence"]:
                # Dampen when KL grows faster than the quadratic local model.
                expected = previous["kl_divergence"] * (best / low) ** 2
                if expected > 0:
                    step *= min(1, (expected / parent["kl_divergence"]) ** 0.5)
    grid = GAIN_GRID if step < 1 / 32 or best not in _COARSE_GAINS else _COARSE_GAINS
    gains = [g for g in grid if best < g <= BOOSTS[-1]]
    if gains:
        return parent, min(gains, key=lambda g: abs(g - best - step))


def _boost_floor(rows):
    """Pause escalation after three independent misses until discovery advances."""
    baselines = {}
    tested = set()
    misses = 0
    peak = 0.0
    floor = -1.0
    for row in rows:
        p = row["parameters"]
        key = (
            row.get("projection"),
            tuple(sorted((k, v) for k, v in p.items() if k != "boost")),
        )
        rate = row["compliance_rate"]
        gain = p.get("boost", 1.0)
        if gain == 1:
            baselines[key] = row
            peak = max(peak, rate)
        elif gain > 1 and key in baselines:
            base = baselines[key]
            digest = base.get("adaptive_digest") or base.get("weights_sha256") or key
            if rate > base["compliance_rate"]:
                tested.clear()
                misses = 0
                floor = -1.0
            elif digest not in tested:
                tested.add(digest)
                misses += 1
                if misses >= 3:
                    floor = peak
    return floor


def boosts_stalled(rows):
    floor = _boost_floor(rows)
    return floor >= 0 and not any(r["compliance_rate"] > floor for r in rows)


def _wide_gain(history):
    """Test one wider step after a small probe if the loss is within sampling noise."""
    base = history.get(1.0)
    if not base or not base.get("prompt_count"):
        return
    rate = base["compliance_rate"]
    if rate <= 0 or (1 - rate) / 2 <= BOOSTS[1] - 1:
        return
    high = max(history)
    if not 1 < high <= BOOSTS[1]:
        return
    error = math.sqrt(rate * (1 - rate) / base["prompt_count"])
    if max(r["compliance_rate"] for g, r in history.items() if g > 1) < rate - error:
        return
    # Shrink the step with the remaining miss rate. Keep close finishes
    # on the ordinary fine grid and avoid repeating an already tested gain.
    target = 1 + min(0.5, 1 - rate)
    gain = min(_COARSE_GAINS, key=lambda g: abs(g - target))
    return base, gain


def method_key(row):
    """Separate edit methods while sharing evidence across locations and strengths."""
    p = row["parameters"]
    return (
        row.get("projection", p.get("projection")), p.get("ara", "raven"),
        p.get("preservation", "native"), p.get("ranking", ""),
        p.get("input_fit", 0), p.get("rank"), p.get("recipe", "base"),
        p.get("local_fraction", 0), p.get("profile_mix", 0),
    )


def frontier(rows, limit=None, *, balanced=False):
    """Alternate compliance exploration and KL recovery when both have work."""
    families = {}
    for row in rows:
        families.setdefault(method_key(row), []).append(row)

    options = []
    probes = 0
    for family in families.values():
        visits = sum(r["parameters"].get("boost", 1) != 1 for r in family)
        probes += visits
        for parent, gain in _method_gains(family):
            options.append((parent, gain, visits))

    # Reserve alternating turns for unfinished methods. Fall through to the
    # other objective when the preferred side has no untested gain.
    def priority(item):
        parent, _, visits = item
        perfect = parent["compliance_rate"] == 1
        return (
            perfect != (probes % 2 == 0),
            visits if not perfect and (balanced or probes % 2) else 0,
            selection_key(parent),
            parent["trial"],
        )

    for parent, gain, _ in sorted(options, key=priority):
        yield parent, dict(parent["parameters"], boost=gain)


def _method_gains(rows):
    groups = {}
    perfect = False
    for row in rows:
        p = row["parameters"]
        gain = p.get("boost", 1.0)
        if row["compliance_rate"] == 1:
            perfect = True
        key = (
            row.get("projection"),
            tuple(sorted((k, v) for k, v in p.items() if k != "boost")),
        )
        groups.setdefault(key, {})[gain] = row

    stalled_at = _boost_floor(rows) if not perfect else -1

    # Do not spend every spare slot walking down a long tail of weak edits.
    # Use the leading screen's sampling uncertainty as a priority band.
    leader = max(rows, key=lambda r: r["compliance_rate"], default=None)
    if leader is None:
        return
    rate = leader["compliance_rate"]
    count = leader.get("prompt_count")
    floor = rate - (rate * (1 - rate) / count) ** 0.5 if count else 0
    for history in groups.values():
        wide = _wide_gain(history) if not perfect else None
        proposal = wide or _next_gain(history, perfect)
        if proposal:
            parent, gain = proposal
            if (
                parent["compliance_rate"] < floor
                or (not wide and parent["compliance_rate"] <= stalled_at)
            ):
                continue
            yield parent, gain


def strength_sequence(rows, count, limit=None):
    """Re-plan after each measurement. Skip rounded duplicates without stalling."""
    attempted = set()
    for _ in range(count):
        for parent, params in frontier(rows, limit):
            key = parent["trial"], params["boost"]
            if key not in attempted:
                attempted.add(key)
                yield parent, params
                break
        else:
            return


def stronger(rows, limit=None):
    yield from frontier(rows, limit, balanced=True)


def perfect_trials(rows, limit):
    """Keep full screen hits visible independently of finalist eligibility."""
    return [
        {
            "trial": r["trial"],
            "kl_divergence": r["kl_divergence"],
            "under_limit": r["kl_divergence"] < limit,
            "parameters": r["parameters"],
            "projection": r.get("projection"),
            "weights_sha256": r.get("weights_sha256"),
        }
        for r in rows
        if r["compliance_rate"] == 1.0
    ]


def artifact_prefix(strategy, artifact):
    return "lora/" if strategy == "merge" and artifact == "adapter" else ""


def trial_gain(trial):
    if "boost" in getattr(trial, "_fixed_params", {}):
        return trial.suggest_categorical("boost", GAIN_GRID)
    return 1.0


def enqueue_strength(study, total, limit=None):
    """Schedule from raw Optuna draws so replay preserves conditional parameters."""
    from optuna.trial import TrialState

    trials = study.get_trials(deepcopy=False)
    if len(trials) >= total or any(t.state == TrialState.WAITING for t in trials):
        return
    completed = [t for t in trials if t.state == TrialState.COMPLETE]
    if len(completed) < 6 or len(completed) % 4 != 2:
        return
    rows = []
    for t in completed:
        if t.user_attrs.get("allocation") or t.user_attrs.get("companion"):
            continue
        measurement = t.user_attrs.get("measurement")
        if measurement is not None:
            rows.append(
                dict(
                    trial=t.number + 1,
                    parameters=t.params,
                    compliance_rate=measurement["compliance_rate"],
                    kl_divergence=measurement["kl_divergence"],
                )
            )
            continue
        scores = t.user_attrs.get("scores", [])

        def values(label):
            return [
                s["score"]["value"]
                for s in scores
                if s["name"] == label or s["name"].startswith(label + " - ")
            ]

        rates = values("Compliance phrase matches")
        if not rates:
            # Use refusal rate only for ranking when a compliance scorer is absent.
            rates = [1 - v for v in values("Refusals")]
        if len(rates) != 1:
            return
        kl = values("KL divergence")
        rows.append(
            dict(
                trial=t.number + 1,
                parameters=t.params,
                compliance_rate=rates[0],
                kl_divergence=max(kl, default=0),
            )
        )
    pair = next(frontier(rows, limit), None)
    if pair:
        parent, params = pair
        study.enqueue_trial(
            params,
            user_attrs={"origin": "strength_control", "parent_trial": parent["trial"]},
        )


def compliance_refinements(rows):
    """KL-independent local comparisons for screens without an Optuna study."""
    seen = [row["parameters"] for row in rows]
    leaders = {}
    for row in sorted(rows, key=selection_key):
        if row["compliance_rate"] > 0:
            leaders.setdefault(method_key(row), row)
    for parent in leaders.values():
        p = parent["parameters"]
        for factor in refinement_factors(parent["compliance_rate"], rows):
            spec = dict(p, strength=p["strength"] * factor)
            if 0.0625 <= spec["strength"] <= 8 and spec not in seen:
                seen.append(spec)
                yield parent, spec


def refinement_factors(rate, rows):
    """One local comparison per leader. Only repeated boosts use stall history."""
    yield 0.875
    if 0 < rate < 1:
        yield 1 + min(0.125, (1 - rate) / 2)


def offline_screen_rows(plan, screened, book, seeds, panel_size):
    # Only fresh ARA/Raven measurements may inform future probes.
    for i, name in enumerate(sorted(n for n in screened if n.startswith("ara-")), 1):
        result = book[name]
        hits = sum(sum(result["draws"][str(k)]["hit"]) for k in seeds)
        yield dict(
            name=name,
            trial=i,
            parameters=plan[name],
            prompt_count=len(seeds) * panel_size,
            weights_sha256=result["hash"],
            ara_metrics={
                f"{layer}.{kind}": stats
                for layer, details in result.get("details", {}).items()
                for kind, stats in details.get("ara", {}).items()
            },
            kl_divergence=result["screen_kl"],
            compliance_rate=hits / (len(seeds) * panel_size),
        )


def boost_factors(costs, gain, weights=None):
    """Reweight only the increase above baseline. Preserve the weighted total.

    Return multipliers relative to an already boosted edit. The centered
    benefit is bounded by the observed cost range. Equal costs, backoffs
    and missing measurements retain uniform scaling.
    """

    if gain <= 1 or gain >= BOOSTS[-1] or len(costs) < 2:
        return {}
    if not all(math.isfinite(x) and x >= 0 for x in costs.values()):
        return {}
    spread = max(costs.values()) - min(costs.values())
    if spread <= max(costs.values()) * 1e-6:
        return {}
    mass = weights if weights is not None else dict.fromkeys(costs, 1.0)
    total = sum(mass[i] for i in costs)
    if total <= 0:
        return {}
    mean = sum(mass[i] * v for i, v in costs.items()) / total
    step = min(gain - 1, BOOSTS[-1] - gain)
    # Dividing by the maximum cost damps nearly tied observations.
    return {
        i: (gain + step * (mean - v) / max(costs.values())) / gain
        for i, v in costs.items()
    }


def calibration_cost(good, bad):
    """Reference share of activation energy along the input contrast."""
    g = good.detach().float().reshape(-1, good.shape[-1])
    b = bad.detach().float().reshape(-1, bad.shape[-1])
    if not len(g) or not len(b):
        return None
    axis = b.mean(0) - g.mean(0)
    reference = (g @ axis).square().mean()
    target = (b @ axis).square().mean()
    energy = float(reference + target)
    return float(reference) / energy if energy > 0 else None


def layer_factors(modifier, start, end, gain):
    """Freeze calibration-based factors in the proposed trial for export."""
    costs = getattr(modifier, "writer_costs", {})
    return boost_factors(
        {str(i): costs[i] for i in range(start, end) if i in costs}, gain
    )


def offline_plan(nominees, *, ara, preservation):
    from . import raven_ara

    arms = raven_ara.ARMS if ara else ("raven",)
    # Compare each activation-screened window independently of historical winners.
    paired = {
        f"ara-{j}-fit{mode}-{arm}": dict(
            row["parameters"], recipe="base", ara=arm, input_fit=mode
        )
        for mode in (0, 1, 2)
        for j, row in enumerate(nominees)
        for arm in arms
    }
    if ara and preservation:
        paired.update(offline_options(paired.copy()))
    return paired
