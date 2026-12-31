# HyperInfraRSI evolution protocol

Extend the existing [run and adapter contract](contracts.md) before initialization.
The following policy is an example. Budget in device-seconds using the same device
unit as `workload.world_size`. Keep the baseline, hardware, startup configuration,
noise calibration and method comparison fixed across arms.

```json
{
  "evolution": {
    "archive_size": 6,
    "confirmations": 2,
    "max_device_seconds": 144000,
    "trial_device_seconds": 7200
  }
}
```

Without this object the original single-run search and confirmation behavior applies.
Linked series always preserve the target, noise, minimum acceptance length and
evolution policy. Start a separate campaign for a new objective. Previously
initialized runs cannot enable the policy in place.

## Admission, accounting and confirmation

- Use the usual `mfu_riser.py init`, `trial`, `status`, `recover` and `finalize`.
  Linked series created with `--parent-run` share the original ledger. Preserve
  its absolute path on a filesystem with reliable POSIX locks and atomic rename.
  Independent roots do not share resources or accounting. Allocate disjoint devices
  externally. A controller lock serializes actual launches within a run.
- The controller reserves one full trial before launch. `wait_for_budget` means a
  sibling holds the reservation. Retry status after that trial settles. If even a
  fresh reservation no longer fits, stop and review the best valid result.
- The stage cutoff uses the smaller of remaining series time and reserved seconds
  divided by world size. Charge the greater of elapsed time times world size and
  verified allocation time. This conservative estimate includes queueing and cleanup.
  Cancellation and cleanup can overrun a reservation. Report the overshoot and block
  further launches when insufficient funds remain. Use the scheduler for a hard cap.
  Failed cleanup leaves the reservation pending until `recover` charges at least its
  face value. Running a check twice cannot refund a settled trial.
- For acceptance, repeat the same source and actions the declared number of times.
  Every repeat must be within the noise band and reach the target. Read
  `target_confirmed` in controller.json or `stop_reason=target_confirmed` in status.
  A single `confirmed` decision only describes repeatability of that individual run.
  A failed repeat rejects that source for this series and restores the previous
  reference, if any. A rejected baseline remains a comparator, not a qualified
  target. Replan instead of repeatedly sampling until a lucky pass.

## Search workflow

1. Read `status` and collect proposals independently. Let the host planner decide
   how to split ideas between agents. Never let multiple writers share a live
   candidate workspace. Optional `lesson_ids` in candidate plans name existing
   registry keys. Set `learning_repository` to a stable absolute checkout when
   using isolated workspaces. Usage records pin each revision. Counts and charges
   show co-occurrence with trials, not causal benefit.
2. For a comparable trace, use the read-only rank command below. Keep alternatives
   that release memory even if the modeled immediate benefit is small.
3. In screening only, the benchmark adapter can emit `screen.json` with the
   trial's `trial_token` and `source_digest`. An explicit `engaged: false` defers
   the trial. An independently justified `upper_mfu_percent` at or below the
   noise-adjusted best also defers when the plan has `allow_early_stop: true`.
   Do not opt in for stepping stones. Deferred trials still run cleanup and are
   billed. They never become archive or acceptance evidence. Absent this file,
   execute every phase. Never feed a replay estimate into a positive gate.
4. The validator may include `memory_peak` with positive `bytes`,
   `scope: "max_over_all_ranks"`, `evidence` and `sha256` in measurement.json.
   The adapter must independently verify the all-rank peak over comparable phases.
   Without it, no memory advantage is inferred. The bounded archive prioritizes
   nondominated MFU/peak combinations, then alternatives from distinct scopes.
   Only fully measured trials for the current validation level enter. Failed trials
   and confirmations cannot seed branches.
5. Restore a branch into a new location. Only declared source files are staged.
   Add dependencies separately, apply the proposed change, and copy the returned
   `parent`, `workspace`, `explore_from` and `explore_digest` into the candidate plan.
   The branch is provenance, not a new baseline. Declare all effective actions.
   Compare against the current best, including its numerical and path checks.
   Regenerate stale plans if the best or the archive changes.

## Commands

```bash
tool=.agent/skills/mfu-riser/scripts/rsi_replay.py
python3 "$tool" rank /runs/current /runs/batch.json
python3 "$tool" restore /runs/current "$TRIAL_ID" /runs/new-branch
python3 "$tool" compare /runs/control /runs/challenger
python3 "$tool" review /runs/pairs.json
```

Example batch for `rank`. Use actual IDs, digest, measured trace and cost estimates.

```json
{
  "parent": "replace-with-best-id",
  "source_digest": "replace-with-best-digest",
  "events": [
    {"id": "compute", "seconds": 4, "after": []},
    {"id": "comm", "seconds": 6, "after": []},
    {"id": "join", "seconds": 1, "after": ["compute", "comm"]}
  ],
  "proposals": [
    {"name": "fuse", "device_seconds": 100, "speedups": {"compute": 2}},
    {"name": "overlap", "device_seconds": 120, "speedups": {"comm": 2}}
  ]
}
```

Provide one complete update as a topologically sorted dependency graph. Encode
serialization, rank dependencies and waits explicitly. The model holds edges
fixed and scales fractional span reduction by the measured unprofiled step time.
Score is projected seconds saved, capped at the remaining positive target gap,
per estimated device-second. Once at target the uncapped saving is used.
The model omits contention, changing dependencies and new resource limits.
Confirm every promising result through the existing adapter.

## Evaluate a change to the planner

Compare independent acceptance roots with matched baseline digest, validator
files, workload, budget, noise and target. The control arm can ignore the
archive while keeping the same accounting. Record model and prompt revisions
externally. Only compare like-for-like device allocations. A time-to-target cost
is null when the objective was not confirmed. `compare` exposes interim status.
`review` requires finished pairs in this format, using absolute paths:

```json
[
  {"task": "held-out-layout", "reference": "/runs/a", "challenger": "/runs/b"}
]
```

The review keeps all failures. Report median challenger/reference cost only
among pairs where both pass. Any reference-only success triggers investigation.
At least three jointly successful pairs with a median ratio below one and no
lost task allow a recommendation to evaluate on a separate holdout. This is
a triage rule, not a significance test or automatic promotion. Use multiple
seeds, freeze holdout tasks, and review failure causes before changing guidance.
The planner can submit a method change through normal experience consolidation.
Never let the method under evaluation rewrite the independent acceptance rules.

## 改进路线图

[改进设计](improvement-design.md) 给出恢复与报告修复、可复用实验、均衡候选保留、
物理设备租约，以及自由规划、专家指导和 Agent 改进三组受控对照的后续方案。
这些内容是设计与验收标准，上述运行策略和命令保持不变。
