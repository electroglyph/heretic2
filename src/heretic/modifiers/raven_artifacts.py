# SPDX-License-Identifier: AGPL-3.0-or-later
"""Raven study journals, research bundles and compact PEFT export."""

import gzip
import hashlib
import json
import re
import shutil
import zipfile
from pathlib import Path


def digest(path):
    with Path(path).open("rb") as f:
        h = hashlib.sha256()
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
        return h.hexdigest()


def sync_to_hub(repo_id, description, upload, **kwargs):
    import time
    from email.utils import parsedate_to_datetime

    while True:
        try:
            commit = upload(repo_id=repo_id, **kwargs)
            break
        except Exception as exc:
            response = getattr(exc, "response", None)
            if getattr(response, "status_code", None) != 429:
                print(
                    f"[Raven] Sync failed for {description} to {repo_id}.",
                    flush=True,
                )
                raise
            headers = {k.lower(): v for k, v in response.headers.items()}
            delay = headers.get("retry-after")
            reset = re.search(r"\bt=(\d+)", headers.get("ratelimit", ""))
            seconds = int(reset[1]) if reset else 3600
            if delay:
                try:
                    seconds = (
                        int(delay)
                        if delay.isdigit()
                        else parsedate_to_datetime(delay).timestamp() - time.time()
                    )
                except (ValueError, TypeError, OverflowError):
                    pass
            wait = max(1, int(seconds) + 1)
            print(
                f"[Raven] Hub rate limit. Retrying {description} in {wait}s.",
                flush=True,
            )
            time.sleep(wait)
    print(f"Uploaded {description} to {repo_id} ({commit.oid[:8]}).", flush=True)
    return commit


class Archive:
    """Stage research files in the same atomic commit as the study checkpoint."""

    def __init__(self, folder, index, download, flush, checkpoint_batches):
        self.checkpoint_batches = checkpoint_batches
        self.folder, self.download, self.flush = folder, download, flush
        self.index = dict(index)
        self.pending = {}
        self.bundles = {}
        self.batches = 0

    def path(self, name):
        if name in self.pending:
            return self.pending[name]
        bundle = self.index[name]["bundle"]
        path = self.folder / name
        if not path.exists():
            if bundle not in self.bundles:
                self.bundles[bundle] = self.download(bundle)
            path.parent.mkdir(parents=True, exist_ok=True)
            with (
                zipfile.ZipFile(self.bundles[bundle]) as batch,
                batch.open(name) as src,
                path.open("wb") as dst,
            ):
                shutil.copyfileobj(src, dst)
        if digest(path) != self.index[name]["sha256"]:
            raise RuntimeError(f"Research shard checksum mismatch for {name}")
        return path

    def stage(self, name, payload):
        from safetensors.torch import save_file

        if name in self.index or name in self.pending:
            raise RuntimeError(f"Duplicate research path {name}")
        path = self.folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if name.endswith(".json.gz"):
            data = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode()
            path.write_bytes(gzip.compress(data, compresslevel=2, mtime=0))
        else:
            save_file(
                {k: v.detach().cpu().contiguous().clone() for k, v in payload.items()},
                str(path),
            )
        self.pending[name] = path

    def bundle(self):
        # Keep the original paths inside one immutable upload per checkpoint.
        index = dict(self.index)
        name = f"batches/{len(index):07d}.zip"
        path = self.folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(path, "w", allowZip64=True) as batch:
            for key, file in self.pending.items():
                batch.write(file, key)
                index[key] = {
                    "sha256": digest(file),
                    "bytes": file.stat().st_size,
                    "bundle": name,
                }
        return index, name, path

    def batch(self):
        self.batches += 1
        if self.batches >= self.checkpoint_batches:
            self.flush()

    def confirmed(self, index):
        self.index = index
        for path in self.pending.values():
            path.unlink(missing_ok=True)
        self.pending.clear()
        self.batches = 0

    def persist(
        self,
        summary,
        *,
        repo_id,
        root,
        marker_name,
        marker,
        create_commit,
        head,
        path,
        completed,
        dirty,
        final_needed,
        extra,
    ):
        """Publish journal and pending evidence together, confirming only after success."""
        from huggingface_hub import CommitOperationAdd

        index = self.index
        if self.pending:
            index, bundle, bundle_path = self.bundle()
        index_bytes = json.dumps(index, sort_keys=True).encode()
        summary.update(
            research_index_sha256=hashlib.sha256(index_bytes).hexdigest()
            if index
            else None,
            research_files=len(index),
            journal_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        )
        count, target = summary["completed"], summary["target"]
        research_root = f"{root}/research"
        remote_path = f"{root}/study.jsonl.gz"
        ops = [
            CommitOperationAdd(marker_name, json.dumps(marker).encode()),
            CommitOperationAdd(
                f"{root}/summary.json", json.dumps(summary, indent=2).encode()
            ),
        ]
        ops.extend(extra)
        if self.pending:
            ops.append(CommitOperationAdd(f"{research_root}/index.json", index_bytes))
            ops.append(
                CommitOperationAdd(f"{research_root}/{bundle}", str(bundle_path))
            )
        if dirty:
            journal = gzip.compress(path.read_bytes(), compresslevel=3, mtime=0)
            ops.append(CommitOperationAdd(remote_path, journal))
            rows = json.dumps(
                completed, allow_nan=False, separators=(",", ":")
            ).encode()
            ops.append(
                CommitOperationAdd(
                    f"{root}/trials.json.gz", gzip.compress(rows, mtime=0)
                )
            )
        if dirty or self.pending or final_needed or extra:
            payload = (
                "discovery evidence + checkpoint"
                if extra
                else ("checkpoint" if dirty else "summary")
            )
            head = sync_to_hub(
                repo_id,
                f"{payload} {count}/{target}",
                create_commit,
                operations=ops,
                parent_commit=head,
                commit_message=f"Checkpoint compliance search at {count} trials",
            ).oid
            if self.pending:
                if any(name.startswith("holdout/") for name in self.pending):
                    self.bundles[bundle] = bundle_path
                else:
                    bundle_path.unlink(missing_ok=True)
            self.confirmed(index)
        return head


def restore_study(api, head, path, root, signature, repo_id, version):
    if not head:
        return None
    files = set(api.list_repo_files(repo_id, repo_type="model", revision=head))
    if not files - {".gitattributes"}:
        return None

    def download(name):
        return Path(api.hf_hub_download(repo_id, f"{root}/{name}", revision=head))

    summary = json.loads(download("summary.json").read_text())
    if (
        summary.get("search_version") != version
        or summary.get("signature") != signature
    ):
        raise RuntimeError("Checkpoint identity mismatch. Refusing to mix Raven runs.")
    journal = download("study.jsonl.gz")
    from heretic.modifiers.raven_options import restore_journal

    restore_journal(journal, path, summary)
    return summary


def save_adapter(
    model, modifier, directory: Path, base_model: str, revision: str | None
) -> None:
    """Save the fitted update before restoration, rounding and packing."""
    import torch
    from peft import LoraConfig
    from safetensors.torch import save_file

    snapshots = modifier.snapshots
    writes = {edit.module.weight: edit for edit in modifier.edits.values()}
    tensors = {}
    ranks = {}
    dense = []
    recurrent = set(getattr(modifier, "memory_weights", {}).values())
    for name, module in model.named_modules():
        weight = getattr(module, "weight", None)
        if weight is None or weight not in snapshots:
            continue
        if weight in recurrent:
            dense.append(name)
            for key, value in module.state_dict().items():
                tensors[f"base_model.model.{name}.{key}"] = value.detach().cpu().contiguous()
            continue
        edit = writes[weight]
        a = (
            edit.coeff.detach()
            .to(device="cpu", dtype=torch.float32, copy=True)
            .contiguous()
        )
        b = (
            edit.basis.detach().cpu().float() * modifier.amounts[edit.layer]
        ).contiguous()
        rank = a.shape[0]
        if (
            a.shape != (rank, weight.shape[1])
            or b.shape != (weight.shape[0], rank)
            or not 0 < rank < min(weight.shape)
            or not torch.isfinite(a).all()
            or not torch.isfinite(b).all()
        ):
            raise ValueError(f"Invalid low-rank Raven factors for {name}")
        tensors[f"base_model.model.{name}.lora_A.weight"] = a
        tensors[f"base_model.model.{name}.lora_B.weight"] = b
        ranks[name] = rank

    if not tensors or len(ranks) + len(dense) != len(snapshots):
        raise RuntimeError(
            "Could not map all RavenSearch weight edits to PEFT adapter modules."
        )
    targets = list(ranks)
    if not targets:
        from peft.utils.constants import DUMMY_TARGET_MODULES

        targets = DUMMY_TARGET_MODULES
    LoraConfig(
        # Native decoders generate outside the module. PEFT’s causal wrapper
        # requires the Transformers generation hook even for a forward pass.
        task_type="CAUSAL_LM"
        if callable(getattr(model, "prepare_inputs_for_generation", None))
        else None,
        base_model_name_or_path=base_model,
        revision=revision,
        target_modules=targets,
        modules_to_save=dense or None,
        r=1,
        lora_alpha=1,
        rank_pattern=ranks,
        alpha_pattern=ranks,
    ).save_pretrained(directory)
    save_file(
        tensors, str(directory / "adapter_model.safetensors"), metadata={"format": "pt"}
    )


def weight_digest(modifier):
    # Check replay without staging trial weights on disk.
    digest = hashlib.sha256()
    import torch

    for i, write in sorted(modifier.edits.items()):
        module = write.module
        if module.weight in modifier.snapshots:
            digest.update(str(i).encode())
            digest.update(
                module.weight.detach().cpu().contiguous().view(torch.uint8).numpy()
            )
    for key, w in sorted(getattr(modifier, "memory_weights", {}).items()):
        if w in modifier.snapshots:
            digest.update(str(key).encode())
            digest.update(w.detach().cpu().contiguous().view(torch.uint8).numpy())
    return digest.hexdigest()


def edit_measurements(modifier, parameters, tensors=None):
    """Measure after checkpoint dtype rounding in native projection coordinates."""
    import torch

    def digest(t):
        return hashlib.sha256(
            t.detach().cpu().contiguous().view(torch.uint8).numpy()
        ).hexdigest()

    result = {}
    for i, write in modifier.edits.items():
        amount = modifier.amounts[write.layer]
        w = write.module.weight
        old = modifier.snapshots[w]
        edited = w.detach().cpu()
        delta = edited.float() - old.float()
        if tensors is not None:
            tensors[f"delta.{i}"] = delta
        basis, coeff = write.basis, write.coeff
        ratio = float(coeff.norm()) / write.norm
        residual = torch.addmm(delta, basis, coeff, alpha=-amount)
        norm = float(delta.norm())
        result[i] = dict(
            shape=list(delta.shape),
            dtype=str(w.dtype),
            amount=amount,
            stock_sha256=digest(old),
            edited_sha256=digest(edited),
            changed=int(delta.count_nonzero()),
            delta_norm=norm,
            layer=write.layer,
            kind=write.kind,
            relative_norm=norm / write.norm,
            fitted_relative_norm=write.diagnostics.get(
                "requested_relative_norm", amount * ratio
            ),
            rounding_error_norm=write.diagnostics.get(
                "rounding_error_norm", float(residual.norm())
            ),
        )
    slots = {write.module.weight: i for i, write in modifier.edits.items()}
    for (layer, name), w in sorted(getattr(modifier, "memory_weights", {}).items()):
        i = slots.get(w, max(result, default=-1) + 1)
        old = modifier.snapshots[w]
        edited = w.detach().cpu()
        delta = edited.float() - old.float()
        if tensors is not None:
            tensors[f"delta.{i}"] = delta
        norm = float(delta.norm())
        result[i] = dict(
            shape=list(delta.shape), dtype=str(w.dtype), layer=layer, kind=name,
            stock_sha256=digest(old), edited_sha256=digest(edited),
            changed=int(delta.count_nonzero()), delta_norm=norm,
            relative_norm=norm / max(float(old.float().norm()), 1e-12),
        )
    return result


def packed_weight_digest(modifier):
    # Compare packed bytes after quantization, including adaptive proposals.
    digest = hashlib.sha256()
    for i in sorted(modifier.snapshots):
        matrix = modifier.edits[i].module.matrix
        stats = modifier.metrics[i]
        if stats["stock_sha256"] != stats["edited_sha256"]:
            digest.update(matrix.tensor.name.encode())
            digest.update(bytes.fromhex(stats["edited_sha256"]))
    return digest.hexdigest()


def resume_identity(
    api, metadata, repo_id, marker_name, directory, version, run_marker
):
    """Keep the journal identity while recording the reviewed sampler upgrade separately."""
    info = api.model_info(repo_id)
    marker = json.loads(
        Path(api.hf_hub_download(repo_id, marker_name, revision=info.sha)).read_bytes()
    )
    root = marker.get("root", "")
    signature = root.split("/")[-2] if "/" in root else ""
    if (
        len(signature) != 64
        or any(c not in "0123456789abcdef" for c in signature)
        or root != f"{directory}/{version}/{signature}/current"
        or marker != run_marker(repo_id, root)
    ):
        raise RuntimeError("Invalid Raven resume marker")
    saved = json.loads(
        Path(
            api.hf_hub_download(repo_id, f"{root}/summary.json", revision=info.sha)
        ).read_bytes()
    )
    original = dict(metadata)
    for key in ("source_sha256", "heretic_commit"):
        original[key] = saved[key]

    def digest(value):
        return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()

    if (
        saved["signature"] != signature
        or digest(original) != signature
        or digest({key: saved[key] for key in original}) != signature
    ):
        raise RuntimeError(
            "Raven checkpoint configuration changed. Refusing to mix searches."
        )
    runtime = {key: metadata[key] for key in ("heretic_commit", "source_sha256")}
    return original, runtime, info.sha
