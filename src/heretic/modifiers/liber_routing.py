# SPDX-License-Identifier: AGPL-3.0-or-later
"""Local hyperconnection router preservation using frozen, unedited calibration activations."""

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass
class RouterReference:
    inputs: Tensor
    interior: Tensor
    target_layer: int | None
    gain: Tensor | None
    logits: Tensor | None
    weight: Tensor | None


def router_kl(delta, gain, weight, logp, probability):
    """KL(base || projected) over every expert, including inactive experts."""
    shift = (delta * gain) @ weight.T
    # Re-normalize the original logits after adding the projected shift.
    return (probability * (logp - (logp + shift).log_softmax(-1))).sum(-1).mean()


class HyperconnectionRouting:
    """Collect the direct residual path to the next reachable router.

    Freeze RMS denominators, stream mixing, and intermediate branches at their
    baseline values. A shared expert cannot affect the gate that preceded it.
    """

    def __init__(self, layers, writers):
        from heretic.raven_architectures.properties import WRITER_PATHS, feed_forward

        self.layers = layers
        self.parts = {}
        self.writers = {}
        for i, layer in enumerate(layers):
            outputs = [w for parent, child in WRITER_PATHS
                       if (w := getattr(getattr(layer, parent, None), child, None)) is not None]
            ffn = feed_forward(layer, outputs[0]) if len(outputs) == 1 else None
            hc = getattr(layer, "mlp_hyper_connection", None)
            if (ffn is None or ffn.gate is None or
                getattr(layer, "attn_hyper_connection", None) is None or
                not hasattr(hc, "input_mix_weight_up") or not hasattr(hc, "hc_norm") or
                not hasattr(layer.mlp, "gate") or
                list(writers[i]) != [outputs[0], ffn.output]):
                raise ValueError(f"Incompatible hyperconnection router or writers at layer {i}")
            self.writers[i] = (outputs[0], ffn.output)
            for j in (0, 1):
                self.parts[i, j] = []

    @contextmanager
    def capture(self, batch_size, rows, positions):
        # Hooks retain only selected rows, never full prompt sequences.
        saved = {}
        indices = {}

        def hook(key, source):
            def take(module, args, output):
                x = source(args, output).detach()
                if x.device not in indices:
                    indices[x.device] = (rows.to(x.device), positions.to(x.device))
                saved[key] = x.reshape(batch_size, -1, x.shape[-1])[indices[x.device]]
            return take

        with ExitStack() as stack:
            for i, layer in enumerate(self.layers):
                hc = layer.mlp_hyper_connection
                for name, module, source in (
                    ("attention", layer.attn_hyper_connection, lambda a, out: out[2]),
                    ("residual", hc, lambda a, out: a[0]),
                    ("mix", hc.input_mix_weight_up, lambda a, out: out),
                    ("mlp", hc, lambda a, out: out[2]),
                    ("gate", layer.mlp.gate, lambda a, out: out[0]),
                    ("shared", layer.mlp.shared_expert_gate, lambda a, out: out),
                ):
                    stack.callback(module.register_forward_hook(hook((i, name), source)).remove)
                for j, writer in enumerate(self.writers[i]):
                    stack.callback(writer.register_forward_hook(hook((i, j), lambda a, out: a[0])).remove)
            yield

        for i, layer in enumerate(self.layers):
            norm = layer.mlp_hyper_connection.hc_norm
            width = layer.mlp.gate.weight.shape[1]
            residual = saved[i, "residual"].float().unflatten(-1, (-1, width))
            inv_rms = (residual.square().mean(-1, keepdim=True) + norm.eps).rsqrt()
            mixing = saved[i, "mix"].float().sigmoid() * (1 + norm.weight.detach().float())
            scale = mixing.unflatten(-1, (-1, width)) * inv_rms
            for j in range(min(i, 1) + 1):
                src = i - j
                injection = saved[src, "mlp" if j else "attention"].to(scale.device).float()
                gain = (scale * injection.unsqueeze(-1)).mean(1)
                if j:
                    gain *= saved[src, "shared"].to(scale.device).float().sigmoid()
                self.parts[src, j].append((saved[src, j].cpu(), positions >= 0,
                                           gain.bfloat16().cpu(), saved[i, "gate"].cpu()))
        last = len(self.layers) - 1
        self.parts[last, 1].append((saved[last, 1].cpu(), positions >= 0, None, None))

    def finish(self):
        refs = {}
        for (i, j), parts in self.parts.items():
            x, mask, gains, logits = zip(*parts, strict=True)
            target = i + j
            routed = target < len(self.layers)
            refs[i, j] = RouterReference(
                torch.cat(x), torch.cat(mask), target if routed else None,
                torch.cat(gains) if routed else None, torch.cat(logits) if routed else None,
                self.layers[target].mlp.gate.weight.detach() if routed else None,
            )
        self.parts.clear()
        return refs


Qwen4Routing = HyperconnectionRouting
