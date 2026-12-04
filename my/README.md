# Best accepted SmolLM2 benchmark

Inside hzk-1201, run `bash my/run` from this checkout, or execute `my/run` directly.
The launcher activates the local environment and reinstalls this checkout editable.

Defaults: full32 layers, GBS36/MBS9/SEQ4096, one NPU0, two checkpointed layers,
native SDPA, exact native head backward, 30 optimizer updates. Updates9–30 are
summarized with causal useful FLOPs and270TFLOPS/card. Recompute is excluded from
the useful-work numerator. No parameter/gradient dumps or checkpoints are saved.
Each update is timed around the complete train_step with explicit NPU synchronization.
This timing boundary is distinct from the newer code_new/my callback timer.

The default deterministic repeated-text workload is generated in the output directory.
Override MODEL_DIR, DATA_PATH, DEVICE or OUTPUT_DIR with environment variables.
Outputs default to ../benchmark30/<timestamp>: recipe.yaml, steps.jsonl,
train.log, result.json. Errors return nonzero and do not print successful MFU.

This runs the best previously accepted algorithm; it does not search for new
configurations or guarantee a particular MFU. Performance runs are separate from
numerical-equivalence acceptance. Only the first2 layers use whole-layer checkpoint;
other layers rebuild the up projection and selected intermediates.
