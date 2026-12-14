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
answer start. Each trial profiles every exit in the edited window in one forward pass
per batch, keeping all four residual streams. Drift is the mean of per-position
L2 changes divided by the matching unedited activation norms.

When exit drift exceeds the smaller of `selective_target` (default 0.18)
and `joint_target` (default 0.35), try a selective edit. Measure positive
increases in drift between adjacent exits, starting from zero at window
entry. The dense layer with the largest increase gets a scale of onset
divided by exit drift. Other dense layers interpolate linearly toward 1
in proportion to how much smaller their increase was. Layers with flat or
falling drift keep the full proposal. Both dense writers share a layer scale.
Growth is a heuristic because later layers can compensate for earlier edits.

Recheck the rounded result on the same prompts. If the best exit drift
still exceeds `joint_target`, try a common scale. Allow at most two extra
passes per batch. Keep the lowest measured exit drift, favoring the original
proposal on ties. Set `selective_target=None` in Python for the previous
uniform-only calibration. Both thresholds measure residual drift independently
of the evaluation KLD limit.

Diagnostics store the original `layer_drift` in window order and each
candidate's scale and measured exit drift. For replay, `joint_scale` is
either a scalar or a mapping from absolute layer numbers (JSON strings)
to dense scales. Newly included layers in shifted-window controls default
to full strength. Older records without a scale also use full strength.

Compare against the unattenuated edit and a fixed scale of 0.85 on held-out
prefixes. These checks measure distribution drift. Establishing task quality
requires separate evaluation. Neither the target nor the fixed scale has
been validated on the full model.
