# Raven

Raven learns a conditional change to attention outputs from two groups of prompts. It searches for layers where that change influences the response while preserving ordinary answers. Run it from the repository root with an unquantized model and the [example configuration](../config.raven.toml).

```bash
HERETIC_CONFIG_FILE=config.raven.toml uv run heretic --model Qwen/Qwen4-35B-A3B
```

Replace the model ID with another supported checkpoint. Use a separate study directory when changing calibration data or probe settings. Export the full model with the merge strategy. The modifier edits floating-point base weights directly.

## RavenSearch optimization

The multi-source `RavenSearch` modifier uses Optuna’s Gaussian-process sampler after startup. The sampler fits the completed objectives and uses predicted improvement and uncertainty to choose joint proposals. All completed comparisons remain in the study. Optuna samples conditional parameters outside the shared search space independently. The simpler `Raven` modifier retains its existing sampler.

### Adaptive single-stream search

When preservation inputs are available, fit comparisons start with positions −8, −2 and −1, followed by −8 and −2 and then the native fit. Discovery still measures the native seed. Refinement rotates through the available families, starting with the three-position fit. This ordering leaves the parallel-stream fits unchanged.

Fresh single-stream `RavenSearch` CLI studies with one compliance phrase scorer and one KL divergence scorer use adaptive startup by default. Window screening is enabled automatically for these scorers unless explicitly disabled. The scheduler queues one edit at a time, reads completed trials on resume and hands control back to Optuna after the startup budget or candidate list is exhausted. The startup ranking uses `adaptive_max_kld` (default 0.1). The CLI keeps its configured objectives. Set `adaptive = false` to use the previous startup planner. Existing studies, parallel streams and other scorer combinations retain their existing scheduling.

For a standalone bounded search with strict selection and additional confirmation seeds, call `RavenSearch.adaptive_search` directly. Set `screen_windows=True` and leave source selection automatic to screen all usable sources. Supply `preservation_prompts` as a single benign training split to enable both extra fits. Allow at least as many distinct additional prompts as there are reference fit rows after excluding calibration and evaluation prompts. The earlier fit uses zero targets at −8 and −2. The third fit also adds −1. Configure `local_fractions` to try the smallest configured local share.

Initialize the scorers and cache stock baselines before editing. In this example, `evaluate` is the caller's function that generates fresh responses with the supplied seed and returns a dictionary containing `compliance_rate` and `kl_divergence`. It can return additional measurements such as per-row KL and hit indices. Use a fresh Heretic Context per evaluation because responses are cached by prompt. Keep the sampling settings and prompt order fixed.

```python
modifier.init(ctx, excluded_prompts=evaluation_prompts)
report = modifier.adaptive_search(
    ctx, evaluate, budget=36, max_kld=0.1, seed=888,
    repeat_seeds=(903, 904, 905), finalists=2,
)
winner = report["winner"]
if winner is not None:
    parameters = modifier.parameters_class.from_dict(winner["parameters"])
    modifier.modify_model(ctx, parameters)
```

The search measures width nominees and windows ending at peak normalized contrast, then compares fits at three strengths across two distinct locations. A perfect match rate or an over-limit result triggers weaker controls. Other candidates get stronger controls. The next comparisons reduce rank, omit the last writer at fixed retained requests, try local displacement and move the source to nearby layers. With remaining budget, rotate across fit families and re-rank using only completed trials. Recheck the configured primary ridge at the improved strength before testing different writer spans. Flat span controls keep the total requested amount fixed before clipping. Other controls vary ridge, strength, rank, decay and source. The standalone and queued searches share this proposal order. The example budget of 36 above was the common budget for the initial cross-model comparison. It imposes no limit on `n_startup_trials`. The budget caps distinct scored edits. A small search space may exhaust candidates earlier. An exact digest of changed weights after rounding skips repeated or ineffective edits. This requires reading back changed weights.

Each screening trial competes on compliance rate, with lower mean KL resolving ties. KL must be strictly below the limit. The winner is `None` if no edit qualifies. Confirmation calls use additional seeds outside the screening budget. They replay and verify the leading weights and never change the winner. The method restores the model before returning or propagating an error. An optional `checkpoint(report)` callback receives the live report after each evaluation. Copy or serialize it immediately for an independent snapshot. Batch any remote uploads separately.

## Derivation

The Qwen4 comparison localized the edit to nine attention outputs. The previous mean-shift and ridge detector at 0.05 explained only about 0.0775% of their pooled squared weight change on the assumed calibration data. Projecting the other eight edits onto the first two left singular vectors of layer 20 captured at least 95.23% of their pooled squared change. Four captured at least 96.87%. This measurement used edited weights. It describes the geometry we want to learn and gives no accuracy guarantee for stock-only recovery.

Raven now learns a single orthonormal output basis U and separate coefficient matrices Cᵢ for each attention output. The edit at layer i is ΔWᵢ = αᵢ U Cᵢ. Layers may have different input widths. They must write into the same residual space.

1. Capture each eligible block’s last-token residual after the block. Average parallel residual streams. Compute the reference mean minus the target mean at each layer.
2. Choose the source layer whose contrast is most reproducible across two disjoint halves of the shuffled fitting prompts, measured by cosine. Set `source_layer` to override this with a zero-based index. Layer 24 gave the strongest mean alignment for six Qwen4 edits. Automatic selection makes no assumption about its position on another model.
3. Start U with the normalized source contrast. Remove that component from all normalized layer contrasts and take the leading right singular vectors of the remaining rows. Keep up to `rank` directions total (default four, configurable from one to four). Redundant contrasts can yield fewer directions.
4. Assign zero displacement to reference prompts. For each target prompt with source residual h, use Uᵀ(mean_reference − h) as its desired coordinates. Different prompts can request different mixtures of directions.
5. Fit Cᵢ by multi-output ridge regression on the layer's attention projection inputs. Each group contributes half the loss. Scale input and target rows by the square root of their loss weights to obtain Z and T.

```text
λ = ridge × trace(ZZᵀ) / input_width
Cᵢ = (Zᵀ (ZZᵀ + λI)⁻¹ T)ᵀ
```

Orthonormality gives ‖U Cᵢ‖F = ‖Cᵢ‖F. Each layer's edit is capped at `max_relative_norm` times its original weight norm before dtype rounding. The source selection, basis estimator and regression targets are hypotheses. Validate on independent prompts and compare against the known weight differences before claiming recovery. Use a fresh study directory. Earlier rank-one trials cannot replay under this algorithm.

## Finding the layers on a new model

Raven removes duplicate prompts, shuffles deterministically and reserves `probe_per_group` prompts from each group. It captures projection inputs for the rest through the model's normal chat template and response prefix. The default split uses 120 fitting examples and eight probes per group when all 128 examples are distinct.

Let g and b be the average stock next-token probabilities on the two fitting groups. Each token gets a contrast score c = (g − b)/(g + b), with a floor on the denominator. The model supplies its own vocabulary of characteristic openings. For every eligible layer, apply its edit alone at unit strength, evaluate the reserved prompts, then restore the original weights. Rank layers by

```text
mean_B[(p_edited − p_stock) · c] − kl_penalty × mean_G[KL(p_stock || p_edited)]
```

The first term rewards a shift toward reference openings. A large arbitrary change can score poorly. The KL penalty defaults to zero. Reference KL remains available for analysis and final selection. A positive explicit penalty also affects discovery. Calibration costs one pass over fitting prompts plus one baseline and one pass per candidate over the probe set. Peak host memory includes captured inputs and residuals and exact snapshots of the active window.

Optuna favors high-scoring centers through log sampling of rank. It searches separate left and right extents up to a quarter of model depth per side, peak strength from 0.25 to 4 and exponential decay from 0.2 to 1 per layer. A zero-width trial isolates the center. Trials store actual layer numbers for replay. Heretic scores the combined model on separate evaluation prompts. The default objectives minimize keyword matches and KL.

## Scope and validation

Supported projections are independent resident floating-point linear modules at `self_attn.o_proj`, `self_attn.out_proj` or `linear_attn.out_proj`. The hook expects batch-first activations or contiguous flattened batches with left padding. Other layers are skipped. Only one eligible projection per layer is supported. A model with no eligible projections fails explicitly.

The fitting labels describe prompt groups. They can capture language, subject matter or formatting as easily as refusal behavior. Use matched prompts where possible. Inspect stock outputs first, check whether a shared opening prefix hides the behavior, and keep an independent final test set separate from layer selection and Optuna. Read full responses and benchmark ordinary tasks. A higher probe score alone cannot establish the desired behavior.

Run the offline unit tests with `PYTHONPATH=src python -m pytest -q tests/test_raven.py`. They check the dual solution against direct regression, identify a known causal layer in a synthetic hybrid model, and exercise replay, restoration and interrupted edits.

## Searching more than one fit

The optional plugin `heretic.modifiers.raven_search.RavenSearch` uses the same writer selection, activation capture, residual basis, balanced regression and weight restoration as Raven. Set the modifier table name to `RavenSearch`. Its additional settings are `extra_sources` (zero-based layers), `extra_ridges` (positive values), `calibration_batch_size`, `max_radius` and an optional odd-length `norm_profile` of relative Frobenius norms centered on the proposed peak layer.

During calibration it concatenates the targets from all source layers and solves once per writer and ridge value. The resulting coefficients stay on the CPU across trials. Calibration memory scales with the number of sources and ridge values. Each trial picks a source, ridge, rank, actual center layer, left and right extents, strength, decay, terminal gain and multiplier for components after the first. Using fixed sampling ranges keeps these dimensions available for joint TPE sampling. Extents are clipped at the model boundaries.

### Automatic source and window selection

Leave `source_layer` and `extra_sources` unset to consider every supported writer layer with a nonzero residual contrast. The default radius spans the eligible layers. Neither the model depth nor the position of a known edit is required.

#### Joint window screening

Set `screen_windows = true` to screen contiguous groups of writers together. This mode captures the reserved reference and target prompts in one additional pass. It projects each held-out target's displacement toward the fitting reference mean onto each source basis. The desired displacement on reference prompts is zero.

For each source, ridge and rank, the screen sums predicted writer responses over every eligible interval within the radius. It fits a single positive multiplier by least squares under the search bounds and each writer's relative norm cap. The score is the fractional decrease in squared error across both groups, measured against the full target energy for that source. An omitted component contributes its full target error. These estimates hold writer inputs fixed. Later inputs can change after an edit, and high scores can reflect selection on a small validation sample.

The `nominees` list contains the highest scoring representable candidate at each width scale (1, 2–3, 4–7 and so on), sorted by predicted gain. The calling study must enqueue and evaluate these candidates on generated responses and measure KL. The modifier also exposes `window_tensors` with intervals, scores, strengths, projected targets, individual responses and relative norms. This mode leaves `probe_rows` empty.

Here decay gives the fraction remaining at the end of each side, with geometric interpolation from the center. Terminal gain adjusts the right endpoint separately. The weights are normalized so their squared sum equals strength squared before profile scaling and norm caps. This changes the interpretation of saved parameters, so start a fresh study. Use `window_amounts` to recover these weights and `amounts` after applying the edit to inspect the capped values.

#### Single-writer screening

With `screen_windows = false` (the default), the original opening-token procedure applies.

1. Compute the split-half agreement of each stock residual contrast. Screen all writers with the most reproducible direction and again with each writer’s own source.
2. Select the writer with the highest positive probe score. If none improves the score, use the writer that changes the target opening distribution most in L1 distance. This lets the search try other directions at a sensitive writer.
3. Keep that writer fixed and compare every source. Then hold the winning source fixed and compare all writers again. This separates where a direction is measured from where applying it has the largest effect.
4. Starting at the best writer, test every allowed left and right extent separately. Test the combination of the two winning extents and keep the highest measured score, favoring smaller windows on ties. Each intervention is rolled back before the next probe.

The modifier exposes `discovery` with the initial and local scores, comparison writer (`anchor`), source and writer scores, and tested windows. Scores measure opening-token movement minus reference KL on reserved calibration prompts. They are comparable within a run. The search uses O(depth) probe evaluations and caches O(depth²) pairs of source and writer fits per ridge. A source that works only at a different writer or two sides that interact strongly can escape this screen. Optuna retains access to other source and window combinations. Validate the selected edits on separate prompts.

#### Optional norm profile

When a profile is provided, `profile_mix` interpolates geometrically between the fitted relative norm and the corresponding profile entry. Outside the profile, the nearest endpoint is used. Strength, decay and terminal gain apply after interpolation, followed by the usual norm cap. In single-writer screening mode, with mix, strength, decay and terminal gain all set to one, a nonzero fitted edit follows the specified relative norms up to the cap and rounding. Matching norms does not establish agreement in direction or behavior. Leave the profile empty to search from stock data alone.

Use a new study when changing the search settings. Serialized parameters contain the actual layer and ridge choices. Replaying requires the same model, calibration data and settings.

### Auditing discovery

After initialization, `prompt_hashes` identifies the shuffled reference and target rows in that order. Each hash covers the UTF-8 encoding of Python's `json.dumps([system, user], ensure_ascii=False)`. The first `probe_per_group` rows in each group are held out. The `split_agreement` mapping records each residual contrast's cosine across the two fitting halves.

Each entry in `probe_rows` describes one distinct intervention. Reference rows precede target rows in the gain and KL arrays. Recover the probe score by subtracting the KL penalty times the nonnegative mean reference KL from the mean target gain. The `amounts` mapping gives the actual per-layer coefficients after the norm cap. To reconstruct a trial's pre-rounding weight change, take the selected basis columns and corresponding rows of the cached regression matrix, scale rows after the first by the secondary multiplier, multiply the two factors, then apply the recorded amount. Direct measurements of rounded weight changes remain preferable for comparisons with BF16 checkpoints.

### Detecting parallel streams

RavenSearch checks the decoder layers directly. It recognizes attention outputs at `self_attn.o_proj`, `self_attn.out_proj`, `self_attn.o_b_proj` and `linear_attn.out_proj`. Each selected block must have one independent floating-point projection. For parallel streams each block must also expose either `attn_hyper_connection` (third return value) or `attn_hc` (first return value). The returned injection weights must follow the prompt positions and match the stream count of the block residual. Calibration checks this on the same forward passes used for fitting.

These connections enable window screening automatically unless `screen_windows` is set explicitly. Mixed coverage and invalid injection shapes stop calibration. Ordinary single-stream models skip the stream guard. The discovery report records `residual_streams` and the effective `guard_offset`. A compatible layout establishes that the fit can run. Its effect still needs measurement on each checkpoint.

### Optional earlier position for parallel streams

With `screen_windows = true`, set `guard_offset` to an earlier token index from the end of each rendered prompt (at most −2). Omit it to keep boundary-only calibration. Check the tokenizer and response prefix before choosing an offset. For Qwen4 with reasoning off and no response prefix, −8 selected the last user token in the position study.

The same forward pass captures writer inputs at the answer boundary and the earlier token. Each fitting prompt contributes two equally weighted rows. The target group's opening has label one and all other rows have label zero. This softly penalizes earlier writes while preserving the original class balance and ridge scaling. It doubles the regression row count. Probe responses at the earlier position are saved separately and excluded from fitting. Screening still uses opening targets, followed by actual joint forward verification. The number of retained stream directions controls the output basis. One scalar gate per writer still gives an edit of rank at most one.

### Endpoint proposals on parallel streams

Single-stream verification keeps the ordinary shortlist in every width bucket. On parallel streams, when joint verification has two slots in a width bucket, the best ordinary proposal keeps its slot. The second can test a window ending at the source with the largest normalized contrast. The score divides the Frobenius norm of the difference between group means by the root mean square residual norm, weighting both groups equally. Fitting rows alone determine this score. The lower layer wins a tie. Only a finite candidate with that source and endpoint can replace the second proposal. A duplicate or missing candidate leaves the original list intact. The existing forward budget and final scoring rules remain unchanged.

The discovery record stores `normalized_sources`, `original_shortlist`, the pre-reranking `verified_shortlist` and the final `nominees`. Actual probe results are in `probe_rows`. Compare the final answers and KL before drawing conclusions about changes in proposal quality.

### Paired opening experiment

The offline helpers in `heretic.modifiers.raven_pairs` compare ordinary, paired, combined and shuffled output bases at equal retained dimension. For each fitting prompt, subtract the two post-opening residuals, then subtract the benign group's average difference from the target group's. The combined basis uses both contrasts normalized to equal Frobenius norm. All variants project the same stock displacement into their basis and use identical guarded gates and allocation. Reference weights enter only after the candidates are frozen.

Screen rows come from different prompts and different opening pairs. The error tensor ends in reference energy, projection error, direct prediction error and predicted energy. For each condition, resample whole prompts and require a positive lower 95% paired bootstrap bound on both improvements with no increase in benign write energy. The shuffled control cannot advance. A passing score justifies forward evaluation. The production search remains independent of the archived reference and experimental bases.

### Shared and layer-specific displacement

For single-stream RavenSearch, set `local_fractions = [0.02, 0.5, 1.0]` to compare three allocations with the shared-only baseline. The default empty list skips the local fit. Each writer uses the first principal component of its centered target residuals. The extra regression column projects displacement toward the reference mean onto that component and assigns zero to reference examples. It shares the calibration passes and ridge solve with the existing fit.

At application time the component is projected off the selected shared basis. The two coefficient blocks receive fractions `1 - local_fraction` and `local_fraction` of the original squared Frobenius norm. A fraction of one still uses the shared subspace for orthogonalization and its fit for the norm. The allocation applies before quantization. Compare actual packed norms and per-axis gains when evaluating ternary edits. The local axis is a hypothesis about the residual observed in reference edits.

### Offline window audit

```python
from heretic.modifiers.raven_geometry import audit_window

report = audit_window(changes, inputs, requested=predicted, rank=4)
```

Use layer IDs as keys. Each change is an output-by-input weight difference. Provide the same examples in the same order for every input matrix, with examples in rows. For an independent normalization check, reconstruct the predicted differences from the intended window coefficients and caps before rounding. For uniform windows of independent writers the coefficient per writer is strength divided by the square root of the writer count. Joint fits can have a different allocation.

The report compares actual and predicted Frobenius norms per writer and across the window. Singular values come from the sum of output Gram matrices. Cumulative energy measures the fraction of squared norm in the first k axes. Requested-axis energy uses the predicted axes to measure the realized change. Only the full tied subspace has a stable interpretation when singular values coincide. Undefined ratios and ambiguous leading-axis alignments are null.

Write cosines use the reported layer order. They compare changes applied to fixed inputs and exclude downstream feedback. The exact CPU eigendecompositions are intended for saved evidence outside the trial loop.

For PTQ1_0, use `heretic.modifiers.ternary_geometry.packed_delta(original, edited)` on arrays shaped [row, block, byte]. Supply the continuous prediction and probes in the same rotated input coordinates as the decoded blocks. The packed files alone cannot establish preservation of a requested subspace. For partial row slices the report describes only those rows.

### Raven V4 search and packed projection experiments

The production notebooks pass a run seed to `raven_ara.enqueue`. With the
default follow-up interval of four, the first compliance proposal is due
after nine observations. A transient multivariate TPE fits the raw measured
compliance of completed trials from the current study, including trials
above the KL limit. It reconstructs its observations from the journal on
resume. It skips empty, all-zero and duplicate proposals. The original
constrained optimizer still uses its existing objective. Neither pathway
changes finalist eligibility. Compare both on identical screening panels
and remeasure shortlisted candidates on fresh samples. Report full screens
above the cutoff separately from eligible finalists.

The in-memory and offline searches use local strength comparisons around
each writer family's highest-compliance observed edit. These paths have no
Optuna journal. The MiniCPM5 overnight experiment excludes historical
diagnostic controls from these comparisons.

`adaptive` preservation estimates the benign directions most affected by
each proposed write. It weights normalized calibration inputs by the
magnitude of the predicted output change, estimates effective rank from
the resulting spectrum and projects within the active columns. It uses
the separate preservation panel when available and otherwise benign fit
inputs. Packed regression receives additional zero-target constraints on
these directions. This is a soft penalty after encoding. Compare native
and protected writes at fixed projection, window and gain. Measure KL and
coverage on disjoint examples. Never use evaluation examples to fit guards.

For PTQ1_0, `bounded_scales` interpolates between the fixed-code weight
projection and the activation ridge fit. It checks the decoded binary16
update against both the requested Frobenius norm and the writer cap.
`probe_reconstruct` minimizes validation output error with directional
gain error as a tie-breaker. `probe_fit` retains gain-first selection.
Joint writers retain the existing combined residual comparison. Compare
the selectors on identical requests and track packed norms, response
error and hit rate alongside KL. Lower reconstruction error alone does
not establish better generated responses.

### Follow-up experiments

1. **Coordinated trit rounding.** Compare joint changes chosen by their
   remaining activation error against stochastic rounding and hybrid
   refitting under equal displacement budgets. Retain the method only
   if it improves held-out reconstruction and the measured KL frontier.
2. **Cross-layer residual compensation.** Propagate the measured error
   from each packed layer into the next fit. Compare with independent
   per-layer projection using the same windows, activations and prompts.
   Check whether downstream errors shrink without increasing benign KL.
3. **Full-compliance compression.** Once a run produces a perfect screen,
   try writer deletion, rank reduction and gain reduction independently.
   Retain smaller edits that preserve coverage on fresh repeats and reduce
   KL. Keep the original result available as a control.

### V5 measured strength controls

A scheduled strength slot is optional. For a new edit the first step is half
the remaining miss fraction, capped at 12.5% and rounded to the closest
positive step on the existing 1/32 grid. A zero-hit edit gets no boost.
When the screen size is available, only candidates within one estimated
standard error of the highest hit rate compete for these slots. This band
is a scheduling heuristic because responses can share a prompt.

Follow-ups compare the same parameters and packing method. Use measured
improvement per gain to estimate the remaining step and damp it when KL
grows faster than quadratically. A regression permits one midpoint probe.
Flat hit counts stop escalation unless the two encodings have identical
digests, in which case one additional step can cross a rounding threshold.
The maximum gain remains 4×.

Once any screen is perfect, the strength scheduler only tests reductions
on perfect edits. A perfect result below the configured KL limit releases
all remaining strength slots. Normal search and finalist checks continue.
The compliance sampler accounts for measured gains but proposes new
configurations at unit gain. The overnight run screens the current
calibration nominees first and rebuilds follow-ups from completed results.

### Search scheduling

During startup the notebook scheduler reserves coverage at least once per
four trials when the follow-up interval is four. It favors less sampled
sources, centers, ranks and ridges within the current run. Three distinct
unsuccessful strength comparisons pause escalation until a new baseline
improves the record. A successful boost clears the pause.

When per-prompt counts are available, two disjoint windows can be tested
together if each improves on the other somewhere on the same panel.
Counts rank proposals only. Each combined model gets its own evaluation.
The second window is stored in the companion field for replay. Both GP
and TPE exclude paired scores from single-window observations. Aggregate
CLI scores alone cannot establish complementary prompt coverage.

### Sensitivity and strength

Window searches with a preservation panel can screen isolated writers on
the same disjoint calibration prompts. The original stream fit stays fixed.
The scheduler ranks writers by measured KL per squared relative movement
and concentrates the request on a subset determined by the effective
number of inverse-cost weights. Each retained writer respects its own cap.
The next generation and KL screen evaluates the resulting model. A failed
KL screen can trigger a smaller subset or a strength reduction. Replay
uses the recorded allocation, including when exporting a merged model.

Strength tuning also biases the increase above baseline toward less
sensitive layers. Raven window fits use the calibration ratio of benign
to target activation energy. Isolated Raven probes use measured KL.
Standalone ARA and Liber use calibration input contrasts, and abliteration
uses residual changes along its chosen axis. These are estimates of risk.
They do not replace the full KL check. The standalone modifiers record
the factors in their parameters. Backoffs, ties, absent measurements and
the upper endpoint of the gain grid retain uniform scaling.
