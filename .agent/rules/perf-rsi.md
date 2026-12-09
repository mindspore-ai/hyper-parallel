# Training performance and MFU work: how to use the RSI assets

Scope: any task whose goal is training throughput, step time, MFU or HFU, and any numerical
failure met on the way. Other tasks are not bound by this file. The model, its parent result,
its target and its known failure points come from the task itself, never from this file.

## 0. Receipts, not intentions

"Used the RSI assets" means the receipts listed below exist and the report gives their paths.
Claimed use without receipts counts as no use. Before reporting a round, run

```bash
python .agent/scripts/rsi_check.py <run-dir>
```

and attach its output. It lists every missing receipt per trial; an evaluator runs the same
script. If an asset is not good enough, follow section 8 instead of working around it.

## 1. Whole-job trials: always through `mfu-riser`

- Start every whole-job run with `skills/mfu-riser/scripts/mfu_riser.py trial`, never by calling
  a launch script directly. Wire the five argv stages as described in
  `skills/strategy-validator` and `skills/mfu-riser/references/contracts.md`.
- Required receipts: `controller.json` and `history.jsonl` in the run directory; `context.json`,
  `result.json`, `measurement.json` and one log per stage in every trial.
- The parent is the current best validated result; the target moves with each new best.
- Screen with a short window. Stop a candidate early when its first steps are clearly slower than
  the parent and record it as `discard` with the reason. Profile only a result that beats its
  parent. Do not rerun an unchanged configuration.
- Run the long acceptance window (at least 20 steady steps) and one independent confirmation only
  after screening reaches the target (`mfu-riser/SKILL.md` step 7).
- The numerical precheck window must cover every known failure point: more parameter updates than
  the earliest failing step, comparing the parent's gradient-norm trajectory and the finiteness of
  key gradients at each update. Breach means `crash`. Put the check script in `validator_files`.
- Numerical faults and OOM are `crash`; keep the trial directory as found.
- mfu-riser has no retry state. A candidate that was not measured for a non-performance reason goes
  into the plan note and a local retry list; after the fix rerun it as a new trial against the
  best result at that time, with `retry-of <trial id>` in the note.
- Configure the follow-up commands (`commands.diagnose_numeric`, `commands.profile_keep`, see
  `skills/mfu-riser/references/contracts.md`) so the controller runs the precision diagnosis on a
  numerical failure and the profile on a keep without being asked.

## 2. Operator and component experiments: always through `autoresearch`

- `skills/autoresearch/scripts/autoresearch.py`: `init`, then `baseline`, then one `iterate` per
  candidate.
- The target file must be inside a git repository. If the remote source tree is not one, run
  `git init` in the candidate's directory as a local-only repository: no remote, no push.
- `gate_cmd` is the numerical comparison. A selection kernel (top-k, index-based block choice,
  sort) needs tied-score cases in its gate. `bench_must_match` carries the activation marker.
- Mark the change scope with `--changes <scope>`. A candidate blocked by environment or numerics
  gets `--revisit-on <scope>` and is retried from `retry_ready` after the fix.
- Before writing a fused kernel, read `skills/perf-playbook/references/ascend-fusion/index.md` and
  choose by measured shapes and backward support.

## 3. Numerical faults (NaN, gradient blow-up, loss spike)

Advance through the state table in `skills/perf-playbook/references/failure-repair.md`:
Observed → Localized → Repaired locally → Replayed → Accepted. Every report names the state.

- `skills/cluster-debug`: find the first real error across rank logs, not the loudest one.
- `skills/precision`: `collect_dump.py`, `precision_hook.py`, `diff_dump.py` locate the first
  divergent API or module (`references/triage-nan-spike-diverge.md`). Downstream NaN is a symptom.
  Known msprobe traps: instrumentation is in-process only (no environment switch);
  `PrecisionDebugger` is a process singleton, so baseline and candidate need separate launches;
  `step` is a list, not a range (`[0,2]` skips step 1); in `statistics` tasks `MaxRelativeErr` is
  a percent string, and a parser that skips rows failing `float()` reports the whole table as
  equal; never judge by the `Result` column; point compare at step directories.
- `skills/formal-verification`: `scripts/verify.py plan --profile <dtensor|fsdp|pipeline|activation|
  tensor-parallel|checkpoint|training-core>`, matching the suspect area. A CPU mock checks call
  contracts only; it cannot prove device-stream behaviour.
- `skills/debug` once the fault reproduces on one node.
- When unrelated candidates hit the same fault, first tabulate every failing run at zero device
  cost: what changed, the step, the first failing rank and micro-batch, shared code paths. Spend
  whole-job time only to separate the common factors found.
- Look up earlier cases by symptom before diagnosing:
  `python .agent/scripts/rsi_learning.py lookup --query "<symptom words>"`.

## 4. Selection, planning and implementation

- Rank candidates as in `skills/mfu-riser/references/planner.md`: estimated critical-path seconds
  saved times the measured realization rate of the same kind (measured ÷ predicted saving).
  Bundle items below the screening resolution when their components are bitwise equal and do not
  conflict. Removing work ranks above moving communication.
- Look for an existing implementation before writing one: `skills/knowledge-retrieval`, and the
  advisors `agents/fsdp-dev-expert`, `pipeline-dev-expert`, `activation-dev`, `ep-dev-expert`.
  HP `fully_shard` already offers `set_reshard_after_forward`, `set_reshard_after_backward`,
  `set_requires_gradient_sync`, `set_modules_to_forward_prefetch` and
  `set_modules_to_backward_prefetch`; replace hand-written retention, accumulation or prefetch
  logic with them where equivalent.
- Layout, schedule, batch and recompute: price locally and check memory with
  `skills/parallel-strategy-analyzer` or `skills/sapp-parallel-strategy`; measure with
  `skills/strategy-optimizer` or `/optimize-strategy`, `/validate-strategy`. Run
  `skills/mfu-riser/scripts/plan_accumulation.py` before sweeping the global batch.
- Memory accounting: `skills/memory-analysis`. Rank selective retention by seconds saved per extra
  GiB (`planner.md`, decision table row 2).
- MoE: after changing routing or dispatch, check correctness with `skills/routing-validator` and
  collect facts with `skills/moe-profiler`; use `skills/moe-optimizer` when imbalance or All-to-All
  dominates.
- Profiling: collect with `skills/profiling`, extract operator shapes and times with
  `skills/mfu-riser/scripts/collect_state.py`, audit all ranks with `audit_rank_steps.py`. Do not
  write scripts that duplicate them.
- Review your own patch with `skills/code-review` or `agents/code-verifier` before it enters a
  candidate.

## 5. Consolidating experience

- Run `autoresearch.py learn` after each round, and `mfu_riser.py finalize` at the end of a phase,
  which writes `REPORT.md` and `RSI_REPORT.html`.
- General lessons go into `learning/registry.json`. Look up first (`rsi_learning.py lookup`); a
  lesson already covered gets a case added, not a rewrite. Deployment details (hosts, addresses,
  paths, site configuration) never enter the repository.

## 6. Usually not needed for performance work

`hf-model-integration`, `hf-model-precision-validation`, `feature-doc`, `gate-doctor`, `autogit`,
`agents/llamafactory-hp`.

## 7. Reporting every whole-job result

Trial id, parent trial id, decision (keep, discard, crash) and reason, receipt paths, evidence that
the change took effect (call counts or markers), and the `rsi_check.py` result. Fault reports add
the current failure-repair state.

## 8. When an asset falls short

Say what is missing, propose the smallest patch, commit it to the assets and use it. Do not build a
parallel scaffold beside them.
