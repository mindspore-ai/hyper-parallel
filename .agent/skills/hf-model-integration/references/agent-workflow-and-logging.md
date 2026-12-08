# Agent Workflow, Logging, and Summary Standard

This document combines the supplied workflow/logging specification and final-summary instructions. Use English JSON keys; descriptions and reports may follow the user's language.

During execution, maintain the records below. During retrospective analysis, inspect the existing experiment read-only; do not modify its logs or rerun experiments to generate a report. This standard governs records and reporting, not technical acceptance thresholds.

## 0. Stage admission before task registration

The S0–S6 table in [SKILL.md](../SKILL.md#bring-up-stage-machine) owns the
technical stage order and exit gates. This document makes their admission
checks explicit; logging does not replace those gates. Apply user decisions
at their stated scope. A request to maximize performance, collect a profile,
or use a short trial window is not a decision to waive a correctness stage.

### 0.1 Separate stage, experiment window, and comparison target

- **Stage:** what has been proved and which work is admissible next.
- **Window:** how many steps an admitted execution uses and which are timed or
  profiled. A three-step precision/metrics/profile screen does not prove S2 or
  S3 by itself, and does not admit S4.
- **Comparison target:** the independent implementation and accepted evidence
  against which a result is judged. A migration compared only with itself or
  its earlier configuration is not independently validated.

Use these baseline roles explicitly in `baseline.json` and task comparisons:
`runnable_reference` (execution only), `precision_accepted_reference` (named
correctness gates passed), and `performance_reference` (admitted, frozen workload
and timed instrumentation). Record the evidence and validity scope of each role.
Do not promote a runnable reference because loss is finite or falling, inputs
match, layout checks pass, three steps finish, or a candidate is within tolerance.
A candidate close to an unvalidated migration can share the same defect.

### 0.2 Decide admission from evidence before every launch

In each task proposal, record `stage`, `execution_kind` (survey, repair,
correctness, diagnostic_profile, optimization, or acceptance), and
`stage_admission`: prerequisite criteria, producing task IDs, exact artifact
paths, source/config/input identities, inspected verdicts and limitations, and
`verdict` (`pass` or `hold`) with a reason. Record actual checks and their results
in `task.json`. A verdict alone is not evidence: open and inspect the referenced
artifacts. Recheck admission on resume and after a source, data, precision,
layout, or construction-path change that invalidates a prerequisite.

| Proposed work | Admission evidence | Insufficient substitute |
|---|---|---|
| S2 correctness | S0/S1 applicable gates, released-layout evidence, executable canonical model without optional replacements | Successful import or config loading |
| S3 distributed equivalence | Accepted S2 report through the actual training builder vs independent native HF/authoritative implementation, including parameters, buffers and outputs; applicable forward/backward correctness | `force_hf`/alternate loader parity or a loss smoke on the migration alone |
| S4 optimization or replacement speedup selection | Accepted applicable S2 and S3 evidence for the reference and declared production scope; precision-accepted reference and frozen comparison plan | A runnable three-step reference, candidate-to-migration scalar deltas, or a profile |
| S5 final acceptance | Applicable prior gates and selected candidate evidence; final independent precision and performance windows | One passing screening step or a selected best timing |

These are evidence checks, not extra numerical tolerances. Keep the technical
criteria from SKILL.md and the user's scoped criteria. Record an inapplicable
matrix cell with its justification; missing or failed evidence is not
inapplicability. If no authoritative reference is available, report the specific
gap and continue independent admissible work; do not silently substitute the
migration as its own oracle. Only an explicit user decision can waive or change
a required stage, and that decision must be recorded with its limitations.

### 0.3 Keep repairs and capability discovery in their proper scope

S0/S1 may inventory reusable optimized capabilities and design experiments.
Discovery is not permission to launch replacements or select them by speed.
Environment, loading, OOM, data-layout and validation-recorder repairs may be
needed before correctness can run. Classify them as repairs in the current
stage, preserve the failing case, prove the changed contract, and rerun the
current stage's gate. Do not advance directly from a repaired smoke to S4.
A shape-reduced diagnostic cannot prove the original workload repaired.

A diagnostic profile before correctness admission is allowed only to explain a
specific failure or make the reference executable. Record that purpose; do not
rank speedup candidates, claim optimization acceptance, or establish the formal
performance baseline from it. If a data representation changes, verify token,
label, position and attention-boundary equivalence before relying on its scalars.

Put tasks in the phase whose gate they serve. Do not place S4 optimization under
S0 survey to bypass prerequisites. Independent work may overlap only when its
own prerequisites pass; a spare device is not stage admission. If an execution
was launched prematurely, stop dependent optimization, preserve the records,
label its results exploratory/inadmissible, and return to the first unpassed
gate. Do not relabel earlier results as accepted correctness evidence.

### 0.4 Preserve meaning across short screens and final validation

Freeze reference implementation/path, weights, all input microbatches and
attention semantics, optimizer/scheduler, initialization and reduction policy,
seed, workload and comparison rules before measuring. Compare pre-clip gradient
norms; a clipped norm near one is not a precision oracle. Report each required
step separately, with identity checks and relative-error denominator. A short
screen cannot replace the requested final multi-step window or stricter skill
gates. Keep unchanged training schedules across compared windows; changing the
step count must not silently change the learning-rate trajectory.

Before launching, state the current stage, the evidence admitting this task,
and the next unresolved gate. Progress messages and final summaries must name
what was proved and what remains unproved. This section is a manual protocol
unless a runner has actually implemented and tested it; do not claim automatic
launch prevention from documentation alone.

## 1. Experiment → Phase → Task

```text
experiment/
├── env.json
├── baseline.json
├── goal.json
├── tracking.json
├── artifacts/                              # whole-run products
│   ├── run-report.md                       # workflow, gates, decisions and links
│   ├── run-ledger.jsonl                    # one row per lesson / operational episode
│   ├── run-metrics.md                      # filled native run-metrics template
│   └── artifact-index.json
└── phases/
    ├── 00_survey_and_planning/              # S0; same structure for S1–S5
    │   ├── goal.json
    │   ├── tracking.json
    │   ├── artifacts/                      # stage products and handoffs
    │   │   ├── stage-report.md
    │   │   ├── acceptance.json
    │   │   └── artifact-index.json
    │   └── tasks/
    │       └── 001_environment_and_model_survey/
    │           ├── proposal.json
    │           ├── task.json
    │           ├── learnings.json
    │           └── artifacts/                  # configs, raw logs, metrics, profiles
│               └── ...
    └── ...                                 # S6 only when in scope
```

Keep the four experiment record JSON files, `artifacts/`, and `phases/` at the
experiment root. Each phase contains `goal.json`, `tracking.json`, `artifacts/`,
and `tasks/`. Each task contains `proposal.json`, `task.json`, `learnings.json`,
and `artifacts/`; execution payloads belong under that task's `artifacts/`.
`artifacts/` is an output location at its existing scope, not a
fourth execution level or another source of task status. Do not add an
independent iteration layer or duplicate status files.

Assign an artifact by what it describes, not by which task wrote it:

| Scope | Authoritative location | Typical native products |
|---|---|---|
| Whole run / experiment | `experiment/artifacts/` | Workflow report, lesson ledger, filled `templates/run-metrics.md`, overall migration report and cross-stage delivery index |
| Stage / phase | `experiment/phases/<phase>/artifacts/` | Stage analysis, acceptance summary, supported/excluded case matrix, handoff and stage-wide optimization results |
| Single execution / task | `experiment/phases/<phase>/tasks/<task>/artifacts/` | Frozen config, command, stdout/stderr, per-step `cases/<case>/metrics.jsonl`, comparison, raw profile, patch and checkpoint |

A task generating a stage handoff or whole-run report records that scoped output
in its own `task.json.artifacts`, with `scope`, `owner`, `producer_task`, and
`source_evidence`. It writes the output to the appropriate stage/run `artifacts/`
directory. A raw task metric remains task-owned even when a stage summarizes it. Its path
is `<task>/artifacts/<tool-native-subtree>` (for example,
`<task>/artifacts/evidence/cases/runtime/metrics.jsonl`); the three task record
JSON files remain at `<task>/`. Never create a nested `artifacts/artifacts/`.
Preserve tool-native subtree and filename contracts inside the declared output
directory; changing ownership must not silently change a tool's schema or claim
that a manually authored summary is a CLI-generated artifact.

The scope index lists each artifact's authoritative path, owner, producer and
source evidence. Parent reports link to child evidence instead of copying it as
a second authoritative result. Record product availability and missing required
native products explicitly. `proposal.json`, `task.json`, `learnings.json`, and
the nine-field retrospective supplement native skill outputs; they do not
replace a run ledger, filled run-metrics table, stage handoff or native report.

For an existing experiment, preserve raw logs and historical links. When moving
legacy payloads into a task's `artifacts/`, preserve bytes, verify the move, and
record old-to-canonical path mappings. Temporary relative symlinks may preserve
old references; label them compatibility aliases, not additional authoritative
artifacts. New tasks use only the canonical layout. Do not move or rewrite the
three task record JSON files merely to reorganize payloads. An authorized
reorganization may add scoped summaries/indexes and reference legacy locations;
record the mapping and report snapshot date/task count. Do not fabricate missing
native handoffs, PASS reports, timestamps or metrics. A read-only retrospective
only identifies required changes unless the user authorizes rectification.

The example follows the S0–S6 stage machine in
[hf-model-integration](../SKILL.md).
Every phase uses the same `goal.json`, `tracking.json`, and `tasks/` structure
expanded under S0. Task names are illustrative; adapter implementation may be
recipe-only when no custom provider is needed. Create S6 only when formal
verification is in scope. This directory layout does not change any stage's
technical exit gate.

For new experiments, use these stage-aligned phase names by default. For existing
experiments, record the phase-to-stage mapping in tracking and keep existing IDs stable. Append new phases to experiment tracking with their rationale and actual execution order. Phases may overlap; numbering does not establish execution order or waive technical prerequisites.

### Experiment records

| File | Contents |
|---|---|
| `env.json` | Model, inputs, parallel configuration, hardware, software, repository, and working directory |
| `baseline.json` | Baseline commit, configuration, metrics, measurement conventions, and evidence; invalidation reasons and replacement references |
| `goal.json` | Overall objective, constraints, acceptance criteria; source, time, and scope of criteria revisions |
| `tracking.json` | Overall progress and achievement; phase IDs, actual order, start/end times, status, and record paths |

### Phase records

| File | Contents |
|---|---|
| `goal.json` | Phase purpose, constraints, acceptance criteria, known hypotheses, and expected benefits |
| `tracking.json` | Progress and achievement; task IDs, actual order, start/end times, status, decisions, and record paths |

Both tracking levels contain summaries and indexes only. Scoped reports and native products live in the corresponding `artifacts/` directory and are referenced from tracking. Maintain detailed execution facts in task records to avoid competing status sources. Derive phase-level changes, benefits, and lessons from task evidence.

### Task records

| File | Contents and suggested fields |
|---|---|
| `proposal.json` | `purpose`, `hypothesis`, `evidence`, `planned_changes`, `expected_benefit`, `estimate_basis`, `risks`, `related_tasks`, `acceptance_plan`: purpose, reasoning, proposal, expectations, and the validation procedure defined before execution |
| `task.json` | `actual_changes`, `start_commit`, `end_commit`, `actual_run_commit`, `actual_run_patch`, `config_path`, `execution_command`, `started_at`, `ended_at`, `elapsed_seconds`, `status`, `results`, `metrics`, `acceptance`, `artifacts`: actual execution, measured acceptance results, and the explicit produced-file inventory |
| `learnings.json` | `conclusions`, `decision`, `decision_reason`, `recommendations`, `reuse`, `reusable_knowledge`, `consolidation`: conclusions, decisions, experience sources, and consolidation |

Explicitly map equivalent legacy fields; do not overwrite history to normalize names. Prefer these names for new records. Use `null` or "not recorded" for missing information. Do not infer a pre-execution hypothesis or expected gain from the result.

### Acceptance plan in `proposal.json`

Define `acceptance_plan` before running the task. It describes how to start the
validation workflow and how its outputs will be judged; it is not a claim that
validation has already passed. Include:

| Field | Contents |
|---|---|
| `criteria_ref` | Applicable experiment/phase criteria and their version or revision |
| `steps` | Ordered validation steps, each with an ID, exact `command`, `working_directory`, required environment, and expected output paths |
| `metrics` | Expected metric names, units, source files/fields or extraction commands, and measurement conventions |
| `pass_conditions` | Expected exit codes, required outputs, coverage, and metric thresholds/comparison rules derived from the applicable criteria |

Use reproducible commands, preferably argv lists, and identify their interpreter,
configuration, and input dependencies. Reference a script when it owns the
workflow. For tasks without numerical outputs, define observable checks and
required evidence instead; do not invent performance metrics. Unresolved
thresholds must be explicit and resolved before accepting results, not selected
after seeing a candidate's measurements.

Record commands actually executed, exit codes, produced metrics, evidence, and
per-condition verdicts in `task.json`, referencing the planned step IDs. Every
new execution, including a repair or rerun, belongs to a new linked task. Record deviations and their reasons. Preserve revisions to the plan;
do not rewrite the original proposal to match what happened.

### 1.1 Artifact lifecycle: when to write, not only where

Use the following lifecycle alongside the scope table above. Generate each
product from available evidence; an empty directory or placeholder is not an
updated product. Do not create a PASS, numerical result or final report early
merely to populate a directory.

| Trigger | Required update before advancing |
|---|---|
| Experiment initialization, before the first execution | Create the four experiment records and a run-wide `artifacts/artifact-index.json`. List required run/stage products, canonical paths, owners and producing tasks where known, and availability (`planned`, `available`, or `missing`) with reasons. Initialize `artifacts/run-report.md` with the constraints, current stage and first unresolved gate; label it in progress. |
| Phase initialization, before its first execution | Create phase goal/tracking and `artifacts/artifact-index.json`; declare the phase's native outputs and exit evidence. Register the phase in experiment tracking. |
| Every task completion or failure | Close task evidence and update both indexes, phase `artifacts/stage-report.md`, and experiment `artifacts/run-report.md` with the outcome, evidence links and next unresolved gate. Append operational incidents or reusable lessons to `artifacts/run-ledger.jsonl` when they occur; do not defer an observed repair until final delivery. |
| Stage exit, before a dependent stage starts | Persist the stage's native products and handoff; inspect their contents and dependencies. Write phase `artifacts/acceptance.json` from those checks. A status change in tracking cannot precede its required evidence. |
| Post-run review and delivery | Fill the native run-metrics template from records (unknown values stay labelled unknown), produce the required final reports and verify all indexes and links. Final conclusions are not required during initialization. |

Keep reports concise and incremental: link raw task evidence instead of copying
logs. A report can state a failed gate or missing product; its existence alone
never establishes acceptance. An index must distinguish a future product from an
overdue missing product. Mark each required product's due trigger, current
availability, latest check time and source evidence. Do not require every
`artifacts/` directory to be nonempty before its products are due.

### 1.2 Late records and provenance

If an update was missed, preserve the original execution evidence and disclose
the gap. Record `recorded_at` (actual write time), `event_time` (when supported by
evidence, otherwise `null` with a reason), `backfilled: true`, source evidence,
and the affected scope in the added record or a linked provenance entry. Keep
original proposals and historical acceptance decisions; append a correction
rather than silently rewriting them to match later findings.

A late summary may report facts supported by existing evidence. It cannot prove
that a plan, threshold, hypothesis, admission check or approval existed before
execution. Mark those facts `not recorded before execution` when unsupported.
A newly written plan governs subsequent tasks only. Recheck stage admission
using the actual evidence and record any invalidated claim before dependent work
continues; filling the missing file does not retrospectively pass the gate.

## 2. Execution Protocol: One Execution, One Task

Use only experiment → phase → task. Do not add an attempt entity, retry array,
or iteration layer. Every new execution gets a new task directory, including a
configuration fix, a rerun after failure, a noise replication, a diagnostic run,
a matrix case, or a new optimization hypothesis. Link predecessor and reference
tasks through `related_tasks`, with the relationship and reason. A task may be
read-only or produce no process; record its observable checks instead.

An execution can invoke a declared multi-command workflow, such as preflight,
training, profile analysis and comparison. Its raw outputs belong to that task;
products describing an entire phase or run follow the ownership table in §1.
Repeating training or changing its inputs/configuration after a failure starts a
new task; do not append another run to the old task. Parallel cases and repeated
measurements that are separately launched also receive separate tasks.

This protocol applies at every S0–S5 stage. Directory creation and terminal logs
alone do not satisfy it. Technical stage gates still apply. Read-only audits
remain read-only; they identify gaps without repairing records or launching work.
User scope and explicit isolation instructions take precedence.

### 2.1 Prepare and register before launch

1. Create the phase's goal and tracking records; register the phase in experiment
   tracking before its first task starts.
2. Create a new task directory with `proposal.json`, `task.json`, and
   `learnings.json`; register it in phase tracking before execution.
3. Freeze the purpose, hypothesis, planned changes, risks, expected benefit and
   executable acceptance plan. For a repair or rerun, explain what changes or
   stays fixed and link the earlier task. Do not rewrite its evidence.
4. Record the actual commit, uncommitted patch, resolved configuration and input
   identity, with digests where applicable. Preserve the exact command argv,
   interpreter, working directory, relevant non-secret environment and outputs.
5. Set `status: planned`, `decision: pending`. Set `queued` only on actual
   submission, and `running` only after obtaining a live process/job/session
   handle. Record process start identity as well as PID when available.

Each task owns immutable run configuration, launch scripts, stdout/stderr, exit
result, metrics, comparisons and profiles under `<task>/artifacts/`. Do not reuse a task ID or overwrite a
previous task's files. Reference shared inputs read-only. Repository source edits
may remain in the repository, but their version and patch evidence belong to the
owning task.

### 2.2 Launch gate

Do not start until all applicable conditions pass:

- Experiment → phase → task indexes resolve in both directions, without missing
  or duplicate tasks.
- Proposal, command, inputs, configuration, outputs, comparison target, metrics
  and acceptance criteria are resolved before execution.
- Shape, topology, precision and measurement windows satisfy current user
  constraints and the stage's technical prerequisites.
- Raw output paths belong to the new task; stage/run products have a declared scoped owner and producer. No output overwrites historical evidence.
- The stage-admission check in §0 passes from inspected technical evidence;
  task registration and screening acceptance do not grant stage admission.
- Required predecessor results are accepted for the stated scope. Screening
  acceptance does not imply final acceptance.
- The preceding execution on this lineage has a recorded outcome and decision.
  Independent parallel tasks may proceed with declared dependencies, distinct
  workspaces and non-conflicting resources.
- Required resource admission and technical preflight checks pass.

Gate failure leaves the task unstarted with a reason; do not invent execution
timestamps, exit codes or metrics. If configuration changes after a failed launch,
close that task and create a linked replacement task before launching again.

### 2.3 Execute, collect, judge, close

1. Execute the recorded workflow and retain its authoritative handle.
2. On completion or failure, record exit code, timestamps, duration, resource
   release and produced files. Missing facts are `null` with a reason.
3. Compare observed metrics against predeclared conditions; record each verdict,
   input/state identity, evidence and limitations. Exit zero or finite loss does
   not substitute for numerical or performance acceptance.
4. Complete `actual_changes`, `results`, `metrics`, `acceptance`, `artifacts` and
   learning/decision records, preserving failures and rejection reasons.
5. Apply §1.1's task-completion updates at phase and experiment scope. Inspect
   every product whose due trigger has occurred: the file must exist, contain
   the expected evidence (not a placeholder), be indexed at the correct scope,
   and identify its producing task and sources. Record missing products and
   their acceptance consequence. Task JSON and stdout alone do not pass this
   product check.
6. Refresh phase and experiment tracking and validate consistency before starting
   the next dependent task. If a required product is overdue, hold advancement
   until it is produced and inspected or an explicit scope decision changes the
   requirement. Record late repairs under §1.2; do not backdate them.

Use execution `status`: `planned`, `queued`, `running`, `completed`, `failed`,
`cancelled`. Use separate `decision`: `pending`, `accepted`, `rejected`, with
`acceptance_scope` such as `screening`, `phase`, or `final`. A completed execution
may be rejected. A queued task has no invented start time. Preserve verdict
history; an externally changed criterion is recorded in goal history before a
new task is judged, never applied retroactively to erase a failed result.

### 2.4 Tracking and a common execution entry point

`task.json` owns execution facts; `proposal.json` owns intent and criteria;
`learnings.json` owns conclusions and reuse. Phase and experiment tracking are
derived indexes and summaries. Refresh them through one common path rather than
maintaining competing status copies manually. Acceptance and learning decisions
must agree or explicitly identify different scopes.

Prefer a common runner that prepares/registers a task, validates the launch gate,
launches, collects, judges, closes and refreshes tracking. It must write records
atomically, preserve concurrent updates, capture nonzero exits and refuse output
reuse. Its existence and behavior must be verified before claiming automation.
**This document specifies the protocol; it does not implement a runner/checker.**
If helpers are absent, perform and record these checks manually. Label that
`regimen_followed`, not evidence of automated enforcement. Repeated launches
should use a tested helper within the authorized implementation scope.

### 2.5 Resume and interrupted observation

On resume, reconcile task status against the original live process/job/session
identity and available exit evidence. A stale `running` flag, lock file, missing
SSH wrapper or observation timeout does not establish remote completion. Record
`observation_state: unknown` when needed; re-observe the same execution before
starting a replacement, and do not duplicate a potentially live job.

Record recovered facts with `reconciled_at`, evidence sources and uncertainty.
Do not invent original timestamps or retrospective hypotheses. Once terminal
state is established, close that task; a restart is a new linked task. Refresh
tracking afterward. Do not resume cancelled experiments or launch training merely
to fill documentation gaps during a read-only audit.

### 2.6 Stage-exit and delivery consistency gate

In addition to technical exit gates, verify:

- Every phase/task directory is indexed exactly once, indexed paths exist, and
  counts agree with the filesystem.
- Every launched execution has its own task record, configuration, command and
  outcome; repairs and repeated launches are separate linked tasks.
- Queued/running states match authoritative handles or explicitly unresolved
  observation. Final completion has no unresolved execution state.
- Terminal tasks have exit evidence, timestamps or missing-fact reasons,
  produced-file inventory and condition-by-condition acceptance judgments.
- Claimed acceptance has comparison evidence, required outputs and correct scope.
- Output ownership and configuration/input digests match the actual run.
- Required native run/stage products exist at their scoped locations, or are explicitly missing with their acceptance consequence; task JSON and retrospective reports are not substitutes.
- Scope indexes resolve to the authoritative files and their producing tasks; raw evidence and archived report snapshots retain valid links.
- Tracking and summaries include failed, cancelled, repaired and rejected tasks.

Accept an automated runner/checker only after a valid end-to-end case and these
negative controls pass:

| Fixture | Required result |
|---|---|
| Task/phase missing from its parent index | Refuse launch |
| Existing task ID or output reused for another execution | Refuse overwrite; require a new task |
| New run disguised as an update to an earlier task | Refuse launch; require a linked task |
| Exited process still marked running | Report inconsistency and reconcile |
| SSH observation lost while remote process lives | Record unknown observation; refuse duplicate launch |
| Accepted result lacks comparison evidence or required artifact | Refuse stage exit/delivery |
| Outputs routed into another task's workspace | Refuse launch |
| Concurrent tracking updates | Preserve both updates or fail explicitly |

Record actual fixture results and helper implementation paths. Do not describe
these controls as implemented or tested merely because this table exists.

## 3. Experience Reuse and Consolidation

Before execution, inspect existing components, code and skills. Inspect prior task evidence only when the user permits it; a fresh or blind experiment must exclude prior experiment artifacts and record that exclusion. In `reuse`, record the source task or file, applicability, actual use, and validation evidence. Discovering a capability does not prove reuse. Distinguish skill usage as `invoked` (a script ran), `regimen_followed` (the procedure was applied), or `unused`.

After execution, put reusable conclusions, evidence, and applicability limits in `reusable_knowledge`. Use `consolidation` to record destination paths, commits, validation, and review state. Suggested states:

- `not_consolidated`: retained only in task records; explain why or identify follow-up work.
- `implemented_in_code`: implemented at named paths and commits; record testing and review separately.
- `documented` / `skill_updated`: written into documentation or a skill; identify the location and evidence.

Recording a conclusion, implementing code, passing tests, updating a skill, and reuse by a later task are separate facts. A report or ledger entry alone does not prove consolidation. At closeout, verify each destination exists, contains the claimed change, and has an accurate state. Reconcile records with the final commit so stale `uncommitted` or review labels do not mislead later experiments.

Keep an existing skill's lesson-ledger semantics: one entry per lesson, including the experience, generality judgment, deposit destination, and audit trail. Keep execution-local observations in task-level `learnings.json`; consolidate cross-run lessons and operational episodes into `experiment/artifacts/run-ledger.jsonl`, linking each row to its task evidence and deposit destination. A phase may keep its own scoped lesson view. A ledger is evidence, not another task-status source. Fill `experiment/artifacts/run-metrics.md` from the native template without changing its definitions; mark unknown values rather than inventing counts. Preserve native report/ledger separation: the run report describes workflow and cites the operational ledger.

The nine-field summary may be included in the same report or linked as a separate report when useful; multiple reports are not mandatory. Cover every task, including failures and rework, with detailed operational evidence linked rather than repeated.

## 4. Produced Files

A task owns its execution-local configurations, scripts, raw logs, metrics,
profiles, patches and checkpoints under `<task>/artifacts/`. Keep only its three
record JSON files and `artifacts/` at the task root for new tasks. Run-wide and stage-wide products follow §1's
scope table, even when a task produces them. Do not write raw outputs into another
task's directory or overwrite its evidence. Reuse shared inputs and earlier
results by explicit references. Repository source edits remain in the repository;
record their version/patch evidence in the producing task.

Maintain an explicit `artifacts` list in `task.json`, not only a narrative in
`learnings.json` or a report. List produced or modified files, including:

| Field | Meaning |
|---|---|
| `path` | Absolute path or path relative to the task directory; identify any other base explicitly |
| `purpose` | What the file is used for |
| `scope`, `owner`, `producer_task` | Run, phase or task ownership and the task that generated the product |
| `source_evidence` | Links to underlying execution evidence; a summary does not replace its sources |
| `change` | Actual disposition, such as `created`, `modified`, or `planned_not_generated` |
| `exists`, `checked_at` | Availability at the latest check and its timestamp; `null` when unchecked |
| `role` | Intermediate artifact, final deliverable, or invalidated historical evidence |

Reference large logs and profiles by path. Directory counts may summarize bulk outputs, but list key configurations, scripts, patches, comparison results, and reports individually. Do not substitute "logs, reports, etc." for a file inventory. After cleanup, record the reason and update availability: historical acceptance does not mean files still exist.

## 5. Final Nine-Field Summary

Read the actual experiment directory and cover every phase and task in the real workflow, including failed, cancelled, unstarted, and superseded work. Use these nine fields in this order for every phase and every task:

| Field | Question | Primary evidence |
|---|---|---|
| Purpose | What problem was being solved? | Goal and proposal `purpose`, or legacy `reason` |
| Hypothesis | Why was the approach expected to work, and on what basis? | Pre-execution `hypothesis`, `estimate_basis`, and evidence |
| Expected benefit | What improvement was expected before execution, and was it quantified? | `expected_benefit` and estimate basis |
| Actual changes | What code, configuration, or execution method actually changed? | `actual_changes`, patches, and actual configurations |
| Measured benefit | What was observed, compared with which baseline? | Results, metrics, original logs, and comparison files |
| Acceptance | Did it meet the criteria, and why was it accepted, rejected, or cancelled? | Proposal `acceptance_plan`, applicable goal, actual commands/metrics, acceptance, related tasks, and decision |
| Experience reuse | Which capabilities or prior lessons were used, and how? | Reuse records, source tasks, code, and execution evidence |
| Experience consolidation | What knowledge reached code, tests, documentation, or a skill? | Learnings, actual destinations, commits, and validation |
| Produced files | Which files were produced, what do they do, and do they still exist? | Artifacts and current filesystem checks |

Cross-check proposals, logs, configurations, patches, results, and learning records rather than merely restating tracking or a final report. Cite task IDs and evidence paths for important conclusions. Mark missing information "not recorded". Label hypotheses derived from pre-execution evidence as derived, not explicitly stated at the time.

Aggregate phase summaries from tasks. Distinguish plans from facts, screening from final acceptance, and historical from valid results. Include operational failures and rework under their owning tasks; an older report's narrative scope must not cause tasks to disappear.

End the nine-field retrospective with the workflow and dependencies, valid gains, rejected approaches, rework causes, experience reuse chains, unfinished consolidation, and delivery gaps. Keep this retrospective distinct from the native workflow report: detailed operational episodes stay in the ledger. Save a whole-run retrospective under `experiment/artifacts/`, a phase retrospective under that phase's `artifacts/`, and a task report under its task's `artifacts/`. Record the producing summary/delivery task in the scope index. Preserve an existing report as an explicitly dated historical snapshot rather than silently replacing it. Default to readable HTML and UTF-8 plain text unless the user requests another format.

Before delivery, verify phase/task counts, all nine fields, key numbers, references, and artifact availability. A read-only retrospective must not modify the original experiment or launch training to fill gaps; list required reruns as recommendations.

## 6. Short Retrospective Request

> Analyze experiment logs at `<log-directory>` under this standard. Cover every phase and task using the nine fields, in the requested report language. Cross-check evidence, mark missing information "not recorded", and verify produced files. Inspect read-only; do not modify the experiment. Save HTML and plain-text reports to `<output-directory>`.
