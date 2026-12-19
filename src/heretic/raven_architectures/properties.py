# SPDX-License-Identifier: AGPL-3.0-or-later
"""Decoder contracts shared by live calibration, checkpoint inspection and replay."""

from __future__ import annotations

from dataclasses import dataclass

from torch import nn

WRITER_PATHS = (
    ("self_attn", "o_proj"),
    ("self_attn", "o_b_proj"),
    ("linear_attn", "out_proj"),
    ("self_attn", "out_proj"),
    ("conv", "out_proj"),
)


def text_config(config):
    getter = getattr(config, "get_text_config", None)
    if callable(getter):
        return getter()
    return getattr(config, "text_config", None) or config


def stream_count(config):
    text = text_config(config)
    return max(
        getattr(text, key, 1) or 1 for key in ("hc_count", "hc_mult", "raon_mhc_streams")
    )


def hybrid_convolution(config):
    kinds = getattr(text_config(config), "layer_types", None) or ()
    return "conv" in kinds and any("attention" in kind for kind in kinds)


def connection(layer, branch, index):
    # Long connections return (mixed, residual, injection). Short connections
    # put the injection first and may also expose a mixing matrix.
    found = None
    # Routed mHC returns (pre, post, residual). Only post injects the write.
    routed = "self_attn" if branch == "attn" else branch
    for name, slot in (
        (f"{branch}_hyper_connection", 2),
        (f"{branch}_hc", 0),
        (f"{routed}_raon_mhc", 1),
    ):
        module = getattr(layer, name, None)
        if module is None:
            continue
        if found or not isinstance(module, nn.Module):
            raise ValueError(f"Ambiguous Raven {branch} connection at layer {index}")
        found = module, slot
    return found


def attention_streams(model, modules):
    layers = model.get_layers()
    declared = stream_count(getattr(model.model, "config", None))
    connections = {
        i: spec for i in modules if (spec := connection(layers[i], "attn", i))
    }
    if declared > 1 and not connections:
        raise ValueError(
            f"Decoder advertises {declared} streams without supported attention injection"
        )
    if connections and len(connections) != len(modules):
        raise ValueError("Mixed attention stream layouts across Raven writers")
    return connections


def parallel(model):
    if hasattr(model, "get_layers"):
        return bool(attention_streams(model, model.writers))
    # Offline archives have no live decoder.
    return getattr(model, "parallel_streams", False)


def linear_output(module, width):
    if (
        not isinstance(module, nn.Linear)
        or module.weight.is_meta
        or not module.weight.is_floating_point()
    ):
        raise ValueError("ARA requires a resident floating-point output projection")
    if module.out_features != width:
        raise ValueError("FFN and attention output widths differ")
    return module


@dataclass(frozen=True)
class FeedForward:
    output: nn.Module
    gate: nn.Module | None = None
    routed: nn.Module | None = None


def feed_forward(layer, attention):
    if getattr(layer, "raven_no_ffn", False):
        return None
    mlp = getattr(layer, "mlp", None)
    for owner, name, shared in (
        (mlp, "down_proj", False),
        (getattr(mlp, "shared_expert", None), "down_proj", True),
        (getattr(mlp, "shared_experts", None), "down_proj", True),
        (getattr(layer, "feed_forward", None), "w2", False),
        (getattr(layer, "shared_mlp", None), "output_linear", True),
    ):
        writer = getattr(owner, name, None)
        if writer is None:
            continue
        output = linear_output(writer, attention.out_features)
        gate = getattr(mlp, "shared_expert_gate", None) if shared else None
        routed = getattr(mlp, "routed_output", None)
        if routed is not None:
            routed = linear_output(routed, attention.out_features)
            if routed.weight is output.weight:
                raise ValueError("Routed and shared writers must be independent")
        return FeedForward(output, gate, routed)
    return None


def transform_logits(logits, *, config):
    config = text_config(config)
    multiplier = getattr(config, "output_multiplier", None)
    if multiplier is not None:
        logits = logits * multiplier
    cap = getattr(config, "final_logit_softcapping", None)
    return (logits / cap).tanh() * cap if cap else logits


def prepare_decoder(model, expected=None):
    from heretic.modifiers.raven import writers

    model.model.eval()
    model.writers = writers(model)
    if expected is not None and len(model.writers) != expected:
        raise ValueError("Incomplete Raven writer coverage")
    model.parallel_streams = parallel(model)
    mode = "parallel stream" if model.parallel_streams else "single stream"
    print(f"Raven detected {mode} across {len(model.writers)} writers.", flush=True)


def fit_options(config, parallel):
    options = config["modifier"]["RavenSearch"].copy()
    # Parallel writers share a joint inverse and use their own guarded input fits.
    options.setdefault("adaptive", True)
    options.setdefault("compare_input_fits", parallel)
    if not parallel:
        options.update(guard_offset=None, compare_input_fits=False)
    return options


def search_settings(model, config):
    from heretic.modifiers.raven_search import Settings

    return Settings.model_validate(fit_options(config, parallel(model)))


def checkpoint_writers(config, keys, *, model_id, fail):

    text = config.get("text_config") or config
    depth = text.get("num_hidden_layers")
    layer_types = text.get("layer_types")
    if (
        not isinstance(depth, int)
        or depth < 1
        or (layer_types and len(layer_types) != depth)
    ):
        fail(f"Invalid decoder depth or layer types in {model_id}.")
    # Match the text backbones exposed by Heretic's Model.get_layers().
    prefixes = ("model.language_model.layers.", "model.layers.")
    layouts = []
    for prefix in prefixes:
        found = set()
        for i in range(depth):
            matches = [
                f"{parent}.{child}"
                for parent, child in WRITER_PATHS
                if f"{prefix}{i}.{parent}.{child}.weight" in keys
            ]
            if len(matches) > 1:
                fail(f"Ambiguous attention output at {prefix}{i}.")
            if matches:
                found.add(i)
            elif not layer_types or "attention" in layer_types[i]:
                break
        else:
            if found:
                layouts.append(found)
    if len(layouts) != 1:
        fail(
            f"Expected one compatible text decoder with independent attention outputs in {model_id}."
        )
    return len(layouts[0])


def describe_fit(summary, config, p):
    discovery = summary.get("discovery") or {}
    parallel = discovery.get("residual_streams", 1) > 1
    cfg = fit_options(config, parallel)
    if parallel:
        # Scaled and displacement fits immediately follow the available
        # preservation modes. Older manifests only recorded the settings.
        modes = discovery.get("preservation_modes")
        if modes is None:
            writers = discovery.get("writers")
            selective = cfg.get("selective_preservation", True) and (
                writers is None or len(writers) > 1
            )
            modes = (
                (3 if selective else 2)
                if cfg.get("preservation_prompts") is not None
                else 0
            )
        labels = (
            "native stream gates",
            "stream gates preserving −8 and −2",
            "stream gates preserving −8, −2 and −1",
            "three-position stream gates on the higher-risk half of active writers",
        )[: modes + 1] + ("scaled stream gates", "stream displacement fit")
        fit = labels[p.get("input_fit", 0)]
        startup = (
            "adaptive startup slots. Parallel residual streams use jointly allocated writer updates. "
            f"The guard offset was {cfg.get('guard_offset')}. Startup screens windows and uses completed "
            "scores to refine strengths, spans and stream fits. It tests underused sources and "
            "lower strengths for high scorers above the KL limit. Local directions use each writer’s mean target injection across streams. "
        )
    else:
        startup = (
            "adaptive startup slots. Startup explores window widths, then revisits strength, fit and "
            "layer choices. Fit comparisons prioritize preservation at positions −8, −2 and −1 "
            "and retain the two-position and native fits. "
        )
        fit = {
            0: "native inputs",
            1: "extra preservation positions −8 and −2",
            2: "extra preservation positions −8, −2 and −1",
            3: "three-position preservation on the higher-risk half of active writers",
        }[p.get("input_fit", 0)]
    return cfg, fit, startup


def delta_writer(module):
    """Value-first recurrence with separate write and erase gates."""
    if not callable(getattr(module, "_core", None)):
        return False
    if not all(isinstance(getattr(module, key, None), nn.Linear)
               for key in ("v_proj", "o_proj", "b_proj", "rda_w_proj")):
        return False
    conv = getattr(getattr(module, "v_conv1d", None), "weight", None)
    return (
        isinstance(conv, nn.Parameter)
        and conv.ndim == 2
        and conv.shape[0] == module.v_proj.out_features
        and getattr(module.v_conv1d, "bias", None) is None
        and module.b_proj.out_features > 0
        and module.b_proj.in_features
        == module.rda_w_proj.in_features
        == module.v_proj.in_features
        and module.b_proj.out_features == module.rda_w_proj.out_features
        and module.v_proj.out_features == module.o_proj.in_features
        and module.v_proj.out_features % module.b_proj.out_features == 0
    )


def fused_delta_writer(module):
    """Grouped gated delta rule with contiguous Q, K, V and depthwise SiLU."""
    if not all(
        isinstance(getattr(module, name, None), nn.Linear)
        for name in ("in_proj_qkv", "in_proj_a", "in_proj_b", "out_proj")
    ):
        return False
    conv = getattr(module, "conv1d", None)
    k = getattr(module, "num_k_heads", 0)
    v = getattr(module, "num_v_heads", 0)
    keys = k * getattr(module, "head_k_dim", 0)
    values = v * getattr(module, "head_v_dim", 0)
    width = keys * 2 + values
    return (
        keys > 0
        and values > 0
        and v % k == 0
        and getattr(module, "activation", None) in ("silu", "swish")
        and isinstance(conv, nn.Conv1d)
        and conv.in_channels == conv.out_channels == conv.groups == width
        and conv.bias is None
        and conv.stride == conv.dilation == (1,)
        and module.in_proj_qkv.out_features == width
        and module.out_proj.in_features == values
        and module.in_proj_a.out_features == module.in_proj_b.out_features == v
        and module.in_proj_a.in_features
        == module.in_proj_b.in_features
        == module.in_proj_qkv.in_features
        and all(
            getattr(getattr(module, name, None), "shape", None) == (v,)
            for name in ("A_log", "dt_bias")
        )
    )


def delta_writers(model):
    found = {}
    if not callable(getattr(model, "batch", None)):
        return found
    for i, layer in enumerate(model.get_layers()):
        for name in ("self_attn", "linear_attn"):
            module = getattr(layer, name, None)
            if (
                delta_writer(module)
                or fused_delta_writer(module)
                or isinstance(getattr(module, "recurrent_value", None), nn.Linear)
            ):
                found[i] = module
                break
    return found
