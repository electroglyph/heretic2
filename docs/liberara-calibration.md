# LiberARA calibration on Qwen4

## Follow-up experiment — coverage-aware prompt sampling

Keep the prompt budget fixed. Try selecting benign prompts that exercise experts
rarely reached in calibration. This is a proposal for a separate experiment.
The current sampler chooses evenly spaced prompts and never changes the top-eight
router or its weights.

In the [340-trial run](https://huggingface.co/electroglyph/Qwen4-35B-A3B-uncensored-experimental/tree/de0cb9c08c05909fef75c74a3b210135296e5209/heretic_checkpoints/compliance-search/qwen4-35b/dense-budget-v1/analysis-v3-routing-16/liberara-bb19195b117500ca/analysis),
the median layer activated 63 of 256 experts at the answer-start position across
1,520 prompts. That number describes a single token position. First check how
much the midpoint and final user tokens expand coverage using the saved
interior counts. Then compare coverage-aware and evenly spaced selections on
the same prompts, token positions, trial parameters and evaluation batches.
Track per-layer coverage, held-out router KL, continuation KL and task accuracy.
Use only calibration examples to select prompts. Rare experts may be irrelevant
to the held-out distribution.

## Current measurement

The script keeps answer-start targets and adds benign writer preservation at
distinct user positions. It estimates routing changes with baseline stream
mixing, RMS scales and injection gates held fixed. Attention targets the same
layer's router. Shared experts target the next router through the direct residual
path, holding intervening attention and embedding updates fixed. The final
shared expert has no downstream router. Compare the local estimates with the
measured fixed-prefix routing data before interpreting an improvement.

The end-of-study controls compare the winner with the router penalty disabled
and then with both additions disabled. Compare these two controls to isolate
the effect of the extra positions.

## Joint residual preservation

Set `joint_prompts` to a separate benign calibration split to enable this
experiment. The Qwen4 notebook uses eight prompts from `train[1000:1008]`.
It caches unedited decoder outputs at the user midpoint, final user token and
answer start. Each trial measures the combined edits at the last edited layer
using all four residual streams together. Drift is the mean of per-position
L2 changes divided by the matching unedited activation norms.

Above the soft target (default 0.35), try up to two smaller common scales
for dense edits. Preserve the selected row norms before rounding. Keep the
lowest measured drift, including the full update as a candidate. The trial
stores `joint_scale` for replay. Older records default to full scale.

Compare against the unattenuated edit and a fixed scale of 0.85 on held-out
prefixes. These checks measure distribution drift. Establishing task quality
requires separate evaluation. Neither the target nor the fixed scale has
been validated on the full model.
