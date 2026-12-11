# Trainer Performance Optimization Collaboration Protocol

This protocol turns the design in `Orchestrator-workers.md` into an operational contract that can be loaded by the
Orchestrator and both Workers. It contains the complete constraints and exchange formats; runtime operation does not
depend on the design draft at the repository root. The YAML blocks below define an **agent exchange protocol**, not
the Trainer configuration schema. Replace every placeholder in an actual handoff.

The sole user-facing entry point is [trainer-performance-expert](trainer-performance-expert.md).
[trainer-activation-worker](trainer-activation-worker.md) and
[trainer-model-worker](trainer-model-worker.md) are internal roles invoked by the Orchestrator as needed. They do not
provide standalone user entry points. Load both the applicable role instructions and this protocol with every
delegation.

## Roles and Permissions

| Role | Responsibilities | Writable scope | Runtime permission |
| --- | --- | --- | --- |
| Orchestrator | User interaction, baseline freeze, pair assembly, accounting, measurement, selection, and delivery | Dedicated task directory, ledger, assembly directories, and delivery directory | Schedules all training and dynamic checks |
| AC Worker | Verify AC semantics, prepare the baseline and AC candidates, and review matching and interactions | Its assigned candidate directories | Static checks only; must not execute the model |
| MODEL Worker | Verify model identity and recompute risks, implement equivalent model candidates, and prepare validation materials | Its assigned candidate directories | Static checks only; must not execute the model |

Treat the original model, original YAML, and HyperParallel framework source as read-only. Do not create `_agent` files
in the original model directory. Permitted optimizations are limited to copies of the model code and the
`activation_checkpoint` subtree in copies of the YAML. Preserve model functionality, the training objective,
input/output semantics, and effective training work.

The Orchestrator assembles candidates only. Return model changes to the MODEL Worker and AC changes to the AC Worker.
Workers must not overwrite one another's files, question the user directly, recursively delegate training, or select
the final solution. A static check must not execute the model implicitly through an import or any similar mechanism;
all checks that execute a model belong to the Orchestrator.

These task boundaries continue to apply when another agent, skill, or tool is referenced. Do not use another tool's
default workflow to change the parallel strategy, batch size, input scale, precision, optimizer, or training
objective. Do not bypass accounting through a standalone benchmark, profile, or validation run. The existing log
diagnostic entry point for general Trainer tasks is the Trainer diagnosis branch of
[hf-model-precision-validation](../skills/hf-model-precision-validation/SKILL.md), together with the
[Trainer Monitoring and Diagnostics Guide](../../docs/trainer_monitor_diagnostics.md). That entry point does not
automatically require the full acceptance matrix, and its existing diagnostic baseline does not replace this task's
unified experiment baseline. Route RL-owned work through the [RL entry point](../rules/hyper-rl.md) instead of applying
the general Trainer workflow. See the [code-style rules](../rules/code-style.md) and
[distributed rules](../rules/distributed.md) for their respective constraints.

## Frozen Inputs and Measurement Protocol

Establish the following from local source code, configuration, launch scripts, logs, and information already supplied
by the user:

- The original model scripts and all related modules actually loaded, the target YAML, framework path and revision,
  and dependency versions.
- The real launch command and working directory; GPU/NPU count, model, and topology; environment availability; and
  how exclusive access to the measurement devices is maintained.
- Batch size, gradient accumulation, parallel strategy, precision, training hyperparameters, input shapes or sequence
  length distribution, and data order.
- Initial parameters or checkpoint, initial optimizer state, random seed, and input identity. The same seed does not
  imply identical parameters or identical data.
- How warmup is identified and how many steps are excluded, the fixed number of measured steps, the timing source,
  unit, and boundary, and the distributed aggregation method.
- How to save logs and safely stop the entire distributed job after enough samples have been collected.
- The actual candidate-model loading mechanism, legal AC structure, and runtime semantics in the current revision.

Freeze these as a measurement protocol, environment manifest, and original-file manifest, each with an ID and
fingerprint. Use the same protocol in every round. When a critical fairness condition cannot be established reliably,
the Orchestrator asks the user a consolidated question; Workers report the gap only. If neither the user nor an
applicable existing benchmark specifies a warmup policy or measured-step count, do not invent defaults. Use a
user-specified or project-applicable error tolerance. If a difference cannot be judged and no reliable standard
exists, ask the user instead of relaxing the tolerance. If an original file or the environment changes externally,
verify and report the change; never silently mix old and new inputs in one comparison.

## Single Baseline

The common baseline is `B = (M0, A_base)`: a frozen snapshot of the original model, with every safely recomputable
region recomputed and every region that is unsafe to recompute excluded while its activations are saved.

1. The MODEL Worker inspects the actual model implementation and reports module locations, code evidence, and the
   recompute impact of stochastic behavior, router decisions, dropout, mutable state, side effects, non-pure
   behavior, and related risks.
2. The AC Worker verifies checkpoint coverage and exclusion rules. It confirms from current source or documentation
   the structure and matching behavior of `activation_checkpoint.full.exclude_region.save`, and that excluded
   regions are in fact saved and not recomputed. If the current revision expresses this differently, it supplies an
   equivalent legal configuration supported by implementation evidence. If that cannot be established, it returns
   `NEED_INFO`.
3. The Orchestrator combines evidence from both Workers and freezes `A_base`, its safe coverage, and the
   save-exclusion manifest. Every exclusion requires evidence. Do not exclude all modules indiscriminately, and do
   not change the baseline's safety boundary after it is frozen.
4. The first training run must use this exact baseline. If the user's original YAML is not this configuration, it may
   be treated only as an ordinary candidate after a separate measurement.

Create the baseline YAML by copying the original YAML and fully replacing only the AC subtree. Record baseline
failures, OOMs, and repeats as separate baseline attempts. They do not consume candidate budget and may be retried
under the same training conditions. Never manufacture a substitute baseline by shrinking the batch or changing other
training conditions. Without a valid baseline, do not begin formal candidate performance comparisons; relative
improvement is `null`, and the delivery status is `INCOMPLETE`. The Workers do not create separate baselines, and a
candidate's parent version never becomes a new comparison baseline.

## Candidate Preparation, Identity, and Compatibility

A complete candidate is `Candidate = (M_i, A_j)`. Track model-only `(M_i, A_base)`, AC-only `(M0, A_j)`, and joint
`(M_i, A_j)` sources without imposing fixed search phases or quotas. A model-only slowdown or OOM describes that pair
only. A model that saves activation memory may still be beneficial with a lower-recompute AC configuration. When
both dimensions have viable candidates, explicitly consider joint experiments; never combine independent search
results into a final solution without testing the exact pair.

Each Worker should normally propose three to five distinct candidates with explicit hypotheses, or fewer when fewer
rational candidates exist. Use `PROPOSED` when only an idea exists. Use `PREPARED` only when real files, complete
configuration, fingerprints, and loading instructions are present. Every new candidate is `UNTESTED`; citing a
parent candidate's run ID does not transfer that candidate's measured result.

For every exact pair, the Orchestrator reviews module names and types, operator matching, recompute boundaries,
activation count/size/lifetime, shape/dtype/layout, peak device-memory location, swap host-memory and transfer cost,
RNG and state, in-place operations and aliasing, backward gradients and parallel partitioning, and asynchronous-copy
lifetimes. A selective rule that matches nothing or changes coverage must be explained and resolved. Equivalence when
calling the model alone does not establish equivalence when the model is combined with recompute or swap.

| Compatibility status | Meaning and next step |
| --- | --- |
| `NEEDS_REVIEW` | Version mismatch, missing information, or matching/boundaries require adaptation; return it to the applicable Worker |
| `REJECTED` | Configuration is confirmed illegal, the change is out of scope, or semantics are wrong; do not launch training |
| `STATIC_READY` | Executable files, syntax, matching, and hard constraints have been checked; dynamic validation may be scheduled |
| `RUNTIME_VALIDATED` | The exact pair passed the required correctness checks and training measurement; bind the status to run IDs and validation scope |

Any change to model or AC content creates a new version; compatibility and runtime results do not transfer
automatically. After a model change, have the AC Worker recheck the safe coverage, save exclusions, and matching of
`A_base`. If adaptation is required, create a new AC ID while retaining the frozen baseline `(M0, A_base)`. When the
Workers disagree, obtain additional code evidence or define the smallest useful check. Do not run a pair while a hard
semantic issue remains unresolved; a purely performance-related disagreement may be resolved experimentally.

## Assembly and Actual Loading

The Orchestrator creates a non-conflicting task directory, exclusive Worker directories, and formal pair directories.
Replace the complete `activation_checkpoint` subtree in a copy of the original YAML with the AC Worker's complete
subtree. Never layer a partial patch over old rules. Compare effective parsed values and confirm that everything
outside that subtree remains unchanged. Also verify includes or inherited configuration, relative data and weight
paths, and external dependencies. Preserve the YAML's textual formatting when practical.

Use one launch template, substituting only recorded path placeholders such as the candidate model entry point, YAML
copy, and isolated output directory. The MODEL Worker supplies either an already supported loading method or an
isolated copy that preserves module names and directory structure. The Orchestrator records the actual imported
module path, file-content fingerprints, and evidence for the AC targets that took effect. This prevents an original
model run from being recorded as a candidate run.

Do not invent a model-switching CLI option. Do not modify non-AC YAML fields or framework registration logic merely
to load a copy. If the existing entry point cannot meet these constraints, describe the exact additional changes and
ask the user; meanwhile, complete every artifact that can be prepared independently.

Freeze files after registration. Record fingerprints for the model file set, AC fragment, and assembled YAML. A
revision receives a new ID and directory. Keep only one pair identity for identical content under identical
measurement conditions, and deduplicate exact duplicates. Refuse to launch when one ID resolves to different
content. Mark repeated runs with the reason for the repeat or retry, and never overwrite earlier records.

## Training Budget and Persistent Ledger

The default global limit is **15 candidate training launches**. The user may explicitly change the limit. It is not
reset per Worker, round, or optimization dimension, and resuming a task does not reset it. All baseline launch
attempts are counted separately and do not consume candidate budget. Determine the category from the exact artifacts
and baseline identity; a purpose label cannot exempt a candidate from the budget.

Before sending any training launch attempt to an executor, persist the run ID, pair ID, purpose, executor, category,
and command:

- For a candidate, reserve one budget unit before launch. OOM, launch failure, runtime error, stop, rerun, and repeat
  do not refund it.
- For the baseline, increment only `baseline_training_launch_attempts`; candidate used and remaining counts do not
  change.
- Fixed-rank child processes belonging to one distributed job count as one launch. Restarting the job is a new
  launch.
- A candidate correctness check, profile, or package validation consumes candidate budget whenever it launches
  Trainer.
- Record standalone correctness checks that do not launch Trainer separately. They are not performance samples.
  Workers still may not execute dynamic checks.

Only the Orchestrator schedules training, sequentially by default. It also schedules any other check that occupies
measurement devices or materially changes their load. Implicit automatic retries are prohibited. Every retry must
receive a new run ID and a new ledger entry. When resuming, inspect the ledger, logs, jobs, and rank states first. If
launch status is unclear, do not launch again and do not treat the unknown state as unconsumed budget. Stop and clean
up all ranks belonging to the current task before starting the next job. Reserve budget for necessary correctness and
final-package validation, but do not run low-value experiments merely to use all 15 launches.

## Correctness and Performance Measurement

Every model change requires a code-level semantic review first. The MODEL Worker prepares runnable check materials;
the Orchestrator schedules all dynamic checks. Under identical inputs, shapes, dtypes, parameters, seeds, and
train/eval state, compare outputs, loss, gradients, and—where required—one parameter-update step. Validate the final
pair when recompute, swap, RNG, or mutable state is involved. Follow project requirements and the frozen tolerances;
never trade lower precision or less effective work for speed.

Correctness status is `PASS`, `FAIL`, `NOT_RUN`, or `INCONCLUSIVE`, accompanied by the exact versions, input coverage,
and evidence. Passing syntax checks or static review is not dynamic correctness. Small-scale validation does not
prove equivalence in every scenario. A pair whose required validation cannot be completed may remain as pending
material but cannot participate in the final valid ranking.

Prefer an existing `step_time` from the training logs. Exclude warmup according to the frozen rule and collect the
fixed number of valid steps:

```text
mean_step_time = sum(valid step_time samples) / number of valid steps
baseline_reduction_percent = (baseline mean - candidate mean) / baseline mean * 100%
```

Keep all frozen conditions, timing sources, statistical formulas, and effective workloads identical. Retain every
per-step sample, the sample count, unit, mean, and any available variability measure. For distributed timing, define
the global step and rank aggregation explicitly; do not count multiple ranks from the same step as independent
samples. If the logs provide no trustworthy timing, an external method that does not modify framework source may be
used, but it must identify real step boundaries and account for asynchronous device execution and distributed
timing. Never divide total process duration by the step count. Never selectively remove steady-state data loading,
communication, backward, or optimizer stalls.

Use `null`, not zero, for missing auxiliary measurements such as device or host memory. In this repository,
`performance/step_time` from the meter excludes subsequent metric processing and log writing. Cite the diagnostic
documentation and report that boundary. Do not describe it as full training-loop duration including all logging
overhead, and do not change the timing boundary between candidates. After collecting enough samples and confirming
that data has been flushed to storage, stop the job safely.

When an observed gain is smaller than distinguishable variability, prioritize a repeat within the remaining budget.
Retain all valid repeats; do not select only the fastest run. When evidence is insufficient to establish a stable
advantage, report that “the observed mean is lower, but the advantage is not yet stable”; do not claim statistical
significance. If the baseline is invalid or a measurement is invalid, set the corresponding mean and improvement to
`null`.

## Search and Feedback Loop

1. Freeze the context and send both Workers the same input identity and the current-round task. Static analysis and
   candidate preparation may proceed in parallel.
2. Freeze the baseline from the MODEL Worker's risk evidence and the AC Worker's coverage evidence. Measure the
   baseline first and account for it separately.
3. Collect executable candidates and review compatibility. Return model diffs to the AC Worker and AC constraints to
   the MODEL Worker.
4. Among `STATIC_READY` pairs, sample based on expected benefit, OOM risk, evidence quality, complementarity,
   information value, difference from already measured pairs, and implementation or semantic risk. Record the
   experimental hypothesis; do not mechanically divide quota between optimization dimensions.
5. The Orchestrator records and executes required checks and training, preserving successful, OOM, failed, and
   incomplete results.
6. Return the exact model and AC versions, run ID, failure stage and evidence, baseline comparison, and true remaining
   budget to both Workers. When memory or the bottleneck changes, ask the other dimension to reanalyze. A revised
   artifact is still a new, untested candidate.
7. Stop when the budget is exhausted, the user asks to stop, or neither Worker has a legal candidate worth pursuing.
   Deliver based on the valid results already obtained.

## Final Selection and Solution Package

An exact pair is valid only if it actually ran, completed warmup and the required measured steps, did not OOM or
error, was measured fairly, used legal YAML, loaded the intended artifacts, applied the intended rules, and passed
all required semantic and correctness checks. Select the lowest mean `step_time` among the valid baseline and valid
candidates. An observed speedup exists only when the candidate is strictly faster than the baseline.

When results are approximately tied, prefer the solution with smaller changes, clearer maintenance, fewer hardware
or internal-implementation dependencies, and more device-memory headroom. Without corresponding model-only and
AC-only measurements, do not attribute separate gains to each dimension or claim proven synergy. “Best” means only
the best valid pair actually measured within this task's budget, never a global or theoretical optimum.

Deliver into a new, non-conflicting directory:

| File or directory | Required contents |
| --- | --- |
| `model/` | The model and required modules from the measured pair. If only AC changed, include and identify a snapshot of the original model. |
| `train.yaml` | The complete matching YAML copy |
| `run.md` | Exact command, working directory, loading method, dependency versions, data and weight paths, measurement instructions, and normal-training instructions |
| `manifest.json` | Task, baseline, pair, model, and AC IDs; fingerprints; measured run IDs; environment; file manifest; and delivery status |
| `report.md` and experiment records | Baseline and candidate statistics, budget and baseline-attempt counts, failures and OOMs, per-step data or logs, diffs, exclusion evidence, correctness, and limitations |

The model and YAML must be used together, and the package must contain only the exact content that was measured. Do
not add an untested change while packaging. Prefer to train from the future delivery directory. If files are moved,
reverify fingerprints, imports, relative configuration paths, and the runtime entry point. A move that changes runtime
semantics or configuration creates a new pair and must be validated within the remaining budget; prior results do not
transfer. Large datasets and weights need not be copied, but external dependencies must be recorded. If a runnable
package cannot be produced within the permitted scope, report the entry-point limitation.

The final report includes the baseline and winning pair identities, AC configuration, means, improvement percentage,
diffs from both dimensions, compatibility evidence, whether each isolated dimension was measured, timing method,
candidate-budget limit and usage, baseline-attempt count, failure and OOM counts, correctness method and result,
package path and measured run IDs, fingerprint proof that the original model and YAML were unchanged, and all
measurement limitations and uncertainties. Clearly distinguish static expectations, measured results, and the
measured winner. If no candidate is better, use `BASELINE_RETAINED` and state that no valid pair outperformed the safe
full-recompute baseline. If the baseline or a required validation cannot be completed, use `INCOMPLETE`. Untested
materials alone do not constitute a successful optimization.

## Structured Task

```yaml
task_id: "<task ID>"
round_id: "<round ID>"
worker: "<AC or MODEL>"
request: "<ANALYZE / PREPARE / ADAPT / REVISE>"
question: "<question to answer in this round>"
baseline:
  id: "<baseline ID>"
  model_id: M0
  ac_id: A_base
  run_ids: []
context:
  original_model_root: "<read-only model path>"
  original_yaml: "<read-only YAML path; readable content must be supplied>"
  framework_root_and_revision: "<source path and revision>"
  target_model_manifest: "<file manifest and content fingerprint for the designated model>"
  target_ac_artifact: null
  environment_and_measurement: "<environment, training entry point, measurement protocol, and known OOM conditions>"
  other_worker_reports: []
  previous_run_records: []
candidate_output_dir: "<new directory exclusive to this Worker>"
budget:
  candidate_training_budget_max: 15
  candidate_training_launches_used: 0
  candidate_training_launches_remaining: 15
  baseline_training_launch_attempts: 0
baseline_exclusion_manifest: []
# For each exclusion, provide:
# - module_or_region: "<module or region>"
#   model_evidence: "<MODEL Worker source location and behavioral risk>"
#   ac_match_rule: "<match rule verified by the AC Worker>"
#   save_exclusion_effect_evidence: "<implementation evidence that the current revision saves and does not recompute>"
```

Read budget values from the real ledger. The initial values above are examples only and do not grant a Worker
permission to train. When the task is not frozen or information is incomplete, mark the missing information
explicitly; never use a placeholder as if it were confirmed data.

## Worker Return Report

```yaml
task_id: "<task ID>"
round_id: "<round ID>"
worker: "<AC or MODEL>"
status: "<READY / NEED_INFO / NO_VALID_CANDIDATE>"
observations:
  - statement: "<confirmed fact>"
    evidence: "<source/documentation location or run ID supplied by the Orchestrator>"
constraints: []
candidates:
  - id: "<AC-001-v1 or MODEL-001-v1>"
    kind: "<AC or MODEL>"
    parent_candidate_ids: []
    based_on_model_id: "<designated model version>"
    based_on_model_fingerprint: "<model file-set fingerprint>"
    based_on_ac_id: "<AC version on which this candidate is based>"
    source_run_ids: []
    change: "<specific change>"
    artifacts:
      - path: "<actual artifact path>"
        content_hash: "<content fingerprint>"
        purpose: "<artifact purpose>"
    preparation_status: "<PROPOSED / PREPARED>"
    training_status: UNTESTED
    expected_effect:
      step_time: "<expected direction, rationale, and uncertainty; use unknown when unknown>"
      peak_device_memory: "<expected effect>"
      host_memory_and_transfer: "<expected effect>"
    evidence: []
    interaction_effects:
      module_or_operator_mapping_changes: []
      recompute_boundary_changes: []
      activation_lifetime_and_layout_changes: []
      potentially_unsafe_recompute_regions: []
      rng_state_aliasing_or_gradient_risks: []
    compatibility:
      reviewed_model_ids: []
      reviewed_ac_ids: []
      required_conditions: []
      incompatible_with: []
      needs_review: []
    static_checks:
      status: "<PASS / FAIL / NOT_RUN / INCONCLUSIVE>"
      evidence: []
    correctness_plan: "<check materials, criteria, and coverage for the Orchestrator to execute>"
    risk: "<LOW / MEDIUM / HIGH>"
    requires_training_validation: true
rejected_candidates: []
information_needed: []
questions_for_other_worker: []
recommended_next: []
```

An AC artifact must contain a complete replacement AC subtree, a diff against the baseline or parent candidate, and
per-rule matching and effectiveness evidence. A MODEL artifact must contain an actually loadable model file set, a
diff, loading instructions, and required validation materials; an unapplied patch is not prepared. `PREPARED`
requires real paths and fingerprints; otherwise use `PROPOSED`. `source_run_ids` are evidence references only, not
performance results for the new version. Record an uncertain interaction as `unknown` or in `needs_review`; an empty
list must not be used to imply that the absence of an effect has been proven.

## Pair Registration

```yaml
pair_id: "<unique pair ID>"
model_id: "<M0 or model-candidate ID>"
model_fingerprint: "<model file-set fingerprint>"
ac_id: "<A_base or AC-candidate ID>"
ac_fingerprint: "<AC fingerprint>"
assembled_yaml_fingerprint: "<fingerprint of the complete assembled YAML>"
load_entry: "<entry point, working directory, and files that must be loaded>"
measurement_protocol_id: "<frozen protocol ID>"
compatibility_status: "<NEEDS_REVIEW / REJECTED / STATIC_READY / RUNTIME_VALIDATED>"
compatibility_evidence: []
experiment_hypothesis: "<expected benefit or hypothesis to test>"
run_ids: []
```

A Worker report does not replace pair registration. `RUNTIME_VALIDATED` must cite valid runs and correctness coverage
for the exact pair.

## Training Result and Feedback

```yaml
run_id: "<unique run ID>"
pair_id: "<exact pair ID>"
purpose: "<BASELINE / EXPERIMENT / REPEAT / CORRECTNESS / PACKAGE_VALIDATION>"
model_id: "<M0 or candidate ID>"
ac_id: "<A_base or candidate ID>"
artifact_fingerprints: "<fingerprints of model, AC, and complete effective YAML>"
measurement_protocol_id: "<frozen protocol ID>"
executor: "<actual executor>"
launch_command_and_workdir: "<real command and working directory>"
launch_category: "<BASELINE or CANDIDATE>"
launch_index_within_category: 1
budget_after_launch:
  candidate_training_budget_max: 15
  candidate_training_launches_used: "<actual used count>"
  candidate_training_launches_remaining: "<actual remaining count>"
baseline_training_launch_attempts: "<actual baseline-attempt count>"
status: "<VALID / OOM / LAUNCH_FAILED / RUN_ERROR / INVALID_MEASUREMENT / CORRECTNESS_FAILED / STOPPED>"
warmup_steps_excluded: null
measured_steps: null
mean_step_time: null
step_time_unit: null
step_time_samples_or_log: null
variability: null
peak_device_memory: null
peak_host_memory: null
correctness:
  status: "<PASS / FAIL / NOT_RUN / INCONCLUSIVE>"
  evidence: []
effective_model_and_ac_evidence: []
baseline_reduction_percent: null
failure_stage_and_reason: null
next_questions_for_workers: []
```

Before launch, persist the identity, budget, and pending-launch event. Preserve event records during the run and fill
in the final status afterward. A process crash must not erase consumed budget. Use `VALID` only for a measurement that
satisfies every validity condition. Failed or unavailable measurements remain `null`. Feedback must include the
failure stage and concrete evidence; “it got slower” or “it OOMed” alone is insufficient. Workers must not modify
historical run results.

## Design Review Scenarios

- A model-only candidate is slower but uses less device memory: preserve the opportunity for a joint candidate and
  ask the AC Worker to generate lower-recompute candidates for that model.
- Model fusion removes a selective target: return the pair to `NEEDS_REVIEW`; revise and recheck it before launch.
- Fourteen candidate launches have been used and the next joint experiment OOMs: the used count becomes 15 and there
  is no automatic retry. Select from validated results. A baseline repeat is still accounted for separately and may
  not be used to run an untested candidate. If the baseline remains best, retain the baseline.
