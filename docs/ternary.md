# Ternary GGUF abliteration

Install this Heretic branch and the local trainer in the same CUDA Python environment with `python -m pip install -e ~/style/trainer -e ~/heretic2`. The packed backend has its own command because Heretic's regular modifier search constructs a Transformers model and uses dense or LoRA writers, generation and trial reset. This command uses Liber's chat prefill and refusal-direction estimator.

Supply one prompt per line in each file. Use examples that the source model answers in the good set and examples that it refuses in the bad set. Choose held-out prompts separately. Start with one zero-based layer to bound master-weight memory.

```bash
heretic-ternary source.gguf edited.gguf --good accepted.txt --bad refused.txt --layers 32
```

The method estimates a post-block direction at the final prompt token, orthogonalizes it against the accepted-prompt mean and subtracts its component from each selected attention and FFN output writer. These writers output in residual coordinates, so left projection preserves the stored input rotations. Seeded stochastic rounding preserves small fractional edits in expectation inside the quantization range. The command checks the actual packed-grid projection norm for each writer and verifies the exported GGUF. Evaluate refusal rates and retained quality on held-out prompts in Prism. Writer norms measure the intervention, while behavioral results depend on the calibration data and selected layers.
