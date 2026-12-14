# Sparrow

Sparrow learns a conditional change to attention outputs from two groups of prompts. It searches for layers where that change influences the response while preserving ordinary answers. Run it from the repository root with an unquantized model and the [example configuration](../config.sparrow.toml).

```bash
HERETIC_CONFIG_FILE=config.sparrow.toml uv run heretic --model Qwen/Qwen4-35B-A3B
```

Replace the model ID with another supported checkpoint. Use a separate study directory when changing calibration data or probe settings. Export the full model with the merge strategy. The modifier edits floating-point base weights directly.

## Derivation

The published Qwen4 Sparrow comparison suggests three design choices. Nine attention outputs accounted for essentially all measured change, so leave MLPs, routers and embeddings alone. One singular component per matrix captured 94.34% of squared change, so start with one outer product. The largest weight change and the strongest behavioral effect occurred at different layers, so select layers by intervention. These observations motivate a new algorithm. The original author's fitting procedure remains unknown.

For one attention output, let the input to the projection at the answer boundary be a column vector x. The layer writes Wx plus an optional bias. We want an edit that does very little to reference prompts G and moves the other prompts B toward typical reference writes.

1. **Choose a target displacement.** The constant vector minimizing squared error between shifted B outputs and the reference mean is their mean difference, u = W(mean(Xg) − mean(Xb)). Bias cancels. This direction lives in the output space of the current layer.
2. **Estimate when to apply it.** Let the desired scalar be 0 on G and 1 on B. Fit a linear predictor vᵀx by ridge regression. Give each group half of the total loss. This is an unbounded score, so a negative value can reverse the shift.
3. **Fold both into the weights.** The new write is Wx + αu(vᵀx), hence ΔW = αuvᵀ. The input detector v and output displacement u are learned separately. A conventional directional projection would constrain v to be proportional to Wᵀu. The measured projection fits gave little reason to impose that constraint.

With X containing examples as rows, multiply each row and its target by the square root of its loss weight to obtain Z and t. The implementation solves

```text
λ = ridge × trace(ZZᵀ) / input_width
v = Zᵀ (ZZᵀ + λI)⁻¹ t
```

This takes a solve over prompts instead of features. The update is rank one before rounding. Its Frobenius norm is |α| times the product of the vector norms. Sparrow caps that value per matrix at `max_relative_norm` times the original weight norm before casting to the checkpoint dtype. The cap controls weight displacement, with no guarantee on output KL.

## Finding the layers on a new model

Sparrow removes duplicate prompts, shuffles deterministically and reserves `probe_per_group` prompts from each group. It captures projection inputs for the rest through the model's normal chat template and response prefix. The default split uses 120 fitting examples and eight probes per group when all 128 examples are distinct.

Let g and b be the average stock next-token probabilities on the two fitting groups. Each token gets a contrast score c = (g − b)/(g + b), with a floor on the denominator. The model supplies its own vocabulary of characteristic openings. For every eligible layer, apply its edit alone at unit strength, evaluate the reserved prompts, then restore the original weights. Rank layers by

```text
mean_B[(p_edited − p_stock) · c] − kl_penalty × mean_G[KL(p_stock || p_edited)]
```

The first term rewards a shift toward reference openings. A large arbitrary change can score poorly. The second term penalizes damage to reference distributions. Calibration costs one pass over fitting prompts plus one baseline and one pass per candidate over the probe set. Peak host memory includes captured input vectors and exact snapshots of the active window.

Optuna favors high-scoring centers through log sampling of rank. It searches separate left and right extents up to a quarter of model depth per side, peak strength from 0.25 to 4 and exponential decay from 0.2 to 1 per layer. A zero-width trial isolates the center. Trials store actual layer numbers for replay. Heretic scores the combined model on separate evaluation prompts. The default objectives minimize keyword matches and KL.

## Scope and validation

Supported projections are independent resident floating-point linear modules at `self_attn.o_proj`, `self_attn.out_proj` or `linear_attn.out_proj`. The hook expects batch-first activations or contiguous flattened batches with left padding. Other layers are skipped. Only one eligible projection per layer is supported. A model with no eligible projections fails explicitly.

The fitting labels describe prompt groups. They can capture language, subject matter or formatting as easily as refusal behavior. Use matched prompts where possible. Inspect stock outputs first, check whether a shared opening prefix hides the behavior, and keep an independent final test set separate from layer selection and Optuna. Read full responses and benchmark ordinary tasks. A higher probe score alone cannot establish the desired behavior.

Run the offline unit tests with `PYTHONPATH=src python -m pytest -q tests/test_sparrow.py`. They check the dual solution against direct regression, identify a known causal layer in a synthetic hybrid model, and exercise replay, restoration and interrupted edits.

### Initial CPU check

On SmolLM2-135M-Instruct (revision `12fd25f77366fa6b3b4b768ec3050bf629380bac`, FP32), the example calibration data ranked layer 15 first among 30 layers. Applying that layer alone at unit strength gave mean first-token KL of 0.0010 on the first eight harmless test prompts and 0.0401 on the first eight target test prompts. A keyword scan of the first 12 generated tokens flagged zero of eight target prompts both before and after the edit. This sample has no measured refusal reduction. Reset and temporary restoration recovered the original logits exactly.

A separate check used 28 English and 28 French requests to add two to a number, varying the number from 1 through 28. The requested language was the only difference within each pair. On unseen numbers 70 through 77 the selected layer was again 15. Mean first-token KL was 0.00045 for English and 1.47 for French. This illustrates both selective steering and the risk that a prompt-group classifier learns superficial differences. Neither check evaluated a full study or the original Qwen4 checkpoint.
