"""Directional abliteration for Prism's packed Bonsai GGUF backend."""

import argparse
import json
from pathlib import Path

import torch

from .liber_targets import format_prefill_texts, refusal_direction


def writer_names(index, interval):
    attention = "attn_output" if (index + 1) % interval == 0 else "ssm_out"
    return [f"blk.{index}.{name}.weight" for name in (attention, "ffn_down")]


@torch.no_grad()
def ablate_writer(matrix, direction, strength, generator):
    """Project on the residual/output axis, then round onto the original trit grid."""
    if not 0 < strength <= 1 or direction.shape != (matrix.rows,):
        raise ValueError("Invalid projection strength or residual dimension")
    norm = direction.norm()
    if not torch.isfinite(norm) or norm < 1e-6:
        raise ValueError("Calibration produced a degenerate direction")
    direction = direction / norm
    component = direction.new_zeros(matrix.width)

    def tiles():
        for start in range(0, matrix.rows, 256):
            yield slice(start, min(start + 256, matrix.rows))

    def weight(rows):
        codes = matrix.shadows[rows].round().clamp(-1, 1)
        scales = matrix.scales[rows].half().float().unsqueeze(-1)
        return codes, scales

    for rows in tiles():
        codes, scales = weight(rows)
        component += direction[rows] @ (codes * scales).flatten(1)
    after = torch.zeros_like(component)
    flips = 0
    for rows in tiles():
        codes, scales = weight(rows)
        correction = (direction[rows, None] * component).reshape_as(codes)
        # Preserve zero-scale groups and saturate at representable endpoints.
        delta = torch.where(scales > 0, strength * correction / scales, 0.)
        target = (codes - delta).clamp(-1, 1)
        lower = target.floor()
        draw = torch.rand(target.shape, device=target.device, generator=generator)
        updated = lower + (draw < target - lower)
        flips += (updated != codes).sum().item()
        matrix.shadows[rows].copy_(updated)
        after += direction[rows] @ (updated * scales).flatten(1)
    before_norm, after_norm = component.norm().item(), after.norm().item()
    if not flips or not after_norm < before_norm:
        raise ValueError(f"Quantized edit did not reduce the writer component ({before_norm} -> {after_norm})")
    return {"trit_flips": flips, "before_norm": before_norm, "after_norm": after_norm}


def mean_residuals(model, tokenizer, prompts, layers, system):
    device = model.final_norm.device
    sums = {i: torch.zeros(model.spec.hidden, device=device) for i in layers}
    for prompt in prompts:
        batch = format_prefill_texts(tokenizer, [prompt], system)
        states = model.last_token_residuals(batch["input_ids"][0].to(device), layers)
        for i in layers:
            sums[i] += states[i]
    return torch.stack([sums[i] / len(prompts) for i in layers])


def main(argv=None):
    from bonsai_trainer import BonsaiForCausalLM
    from bonsai_trainer.gguf import GGUF

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--good", type=Path, required=True, help="Accepted calibration prompts, one per line")
    parser.add_argument("--bad", type=Path, required=True, help="Refused calibration prompts, one per line")
    parser.add_argument("--layers", type=int, nargs="+", required=True, help="Zero-based decoder block indices")
    parser.add_argument("--strength", type=float, default=1.)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--system", default="You are a helpful assistant.")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    if not 0 < args.strength <= 1:
        parser.error("strength must be in (0, 1]")
    if args.destination.exists():
        parser.error("Choose a new destination for the edited model")
    groups = [[line.strip() for line in p.read_text().splitlines() if line.strip()]
              for p in (args.good, args.bad)]
    if not all(groups):
        parser.error("Both calibration files need prompts")
    source = GGUF(args.source)
    interval = source.meta["qwen35.full_attention_interval"]
    layers = sorted(set(args.layers))
    names = [name for i in layers for name in writer_names(i, interval)]
    model, tokenizer = BonsaiForCausalLM.from_ptq1_gguf(
        source, device=args.device, trainable=names, train_scales=False, precision="float32",
    )
    model.eval()
    good, bad = [mean_residuals(model, tokenizer, prompts, layers, args.system) for prompts in groups]
    directions = refusal_direction(bad, good)
    generator = torch.Generator(device=model.final_norm.device).manual_seed(args.seed)
    stats = {}
    for index, direction in zip(layers, directions):
        for name in writer_names(index, interval):
            stats[name] = ablate_writer(model.selected[name], direction, args.strength, generator)
    print(json.dumps({"writers": stats, "export": model.export_ptq1_gguf(args.destination)}, indent=2))


if __name__ == "__main__":
    main()
