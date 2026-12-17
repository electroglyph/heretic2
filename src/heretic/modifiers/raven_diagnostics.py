"""Post-selection Raven diagnostics. Never feed these observations into search."""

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
