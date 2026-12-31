# Gate Doctor — Workflow Playbook

Per-subcommand mechanics. The loop shape, cadence, terminal states,
and triage flowchart live elsewhere:

- GitHub checks and optional Jenkins signals →
  [diagnose-signals.md](diagnose-signals.md)
- Loop discipline + cadence + terminal states →
  [closed-loop.md](closed-loop.md)
- 3-question failure triage → [flake-policy.md](flake-policy.md)
- PR-INDUCED production-fix rule + complexity split →
  [root-cause-fix.md](root-cause-fix.md)
- Final-report template → [final-report.md](final-report.md)

This file covers the cheap mechanical bits: the preconditions every
subcommand needs, the actual `gate_doctor.py` invocation per
subcommand, and how to unstick a gate that won't run.

## Common preconditions

Authenticate with `gh auth login`, `GH_TOKEN` or `GITHUB_TOKEN`. Select the PR by GitHub URL
or `owner/repo#N`. Bare numbers need `GATE_DOCTOR_REPO`. Inspection requires no checkout.
Before publishing fixes verify the fork, branch and current head with [autogithub](../../autogithub/SKILL.md).

## `retest`

```text
user: 触发门禁 #647            # requires GATE_DOCTOR_REPO
user: 触发门禁 https://github.com/<owner>/hyper-parallel/pull/647
user: 触发门禁 <owner>/hyper-parallel#647
```

Steps:

1. `python3 gate_doctor.py retest <ref>` → POSTs `/retest` as a PR comment
   on the repo resolved from `<ref>`. A bare number uses
   `GATE_DOCTOR_REPO`; full URL / `owner/repo#N` overrides.
2. Confirm the conversation contains the exact command. Report a build number only when
   a bot or a verified job associates it with this PR and current head.

## `check-pr`

Same shape as `retest`, but the comment body is `/check-pr`. Use this when
the previous failure was on description / self-checklist rather than the
build pipeline.

## `diagnose` (read-only)

```text
python3 .agent/skills/gate-doctor/scripts/gate_doctor.py diagnose mindspore-ai/hyper-parallel#647
```

Read `pr.head`, `statuses` and `check_runs`. If `incomplete` is true, inspect the remaining pages
before drawing conclusions. `autofix` returns suggested next steps for the same head.

### Optional Jenkins diagnostics

Only the explicit `--jenkins-job` mode uses the stages below. Set `JENKINS_URL` to the real base URL
and verify the job, PR number and commit before interpreting a build.

Inspect [the diagnostic fields](diagnose-signals.md). Confirm the tested commit in the bot report.
An empty response may mean there is no build for the current head. Check for a running job
before considering a rerun.

## `autofix` per-iteration mechanics

The autofix loop's shape, cadence, and terminal states are in
[closed-loop.md](closed-loop.md); the per-failure routing is in
[flake-policy.md](flake-policy.md); the PR-INDUCED production-fix
rule is in [root-cause-fix.md](root-cause-fix.md). What follows is
only the cheap mechanical bits of one iteration.

### Per-iteration steps (trivial PR-INDUCED fix)

1. **Diagnose** the current head. Read the check logs or verified Jenkins report.
2. **Recipe lookup** for each failing stage. Find
   the recipe in [common-failures.md](common-failures.md). Build an
   ordered patch list of `(file, line, action)`.
3. **Patch:** apply each edit with `Read` + `Edit`. Never rewrite
   code unrelated to the failure.
4. **Local pylint verify:** if any `.py` file changed, run

   ```bash
   pylint --rcfile=.pylintrc <changed files...>
   ```

   Resolve the reported violations. Use the pylint version declared in
   `.pre-commit-config.yaml` and the repository's `.pylintrc`.
5. Verify the PR head and the permission to update it. For a one-commit PR use
   `autogithub pr --to N --amend --no-rebase --ut changed` from the matching checkout.
   Confirm the new SHA on GitHub before requesting a rerun.
6. If authorized, request a retest and [monitor the new head](closed-loop.md).

### Anti-patterns

- ❌ Rewriting a branch after validation and reporting the old result for the new head.
- ❌ Editing files mentioned only in `raw_log_excerpt` but not in
  `failures[]`. The excerpt is for human sanity; the parsed `failures`
  list is the source of truth.
- ❌ Posting `/retest` before pushing the fix commit. The gate reruns
  with the same broken code and fails again.
- ❌ Suppressing pylint locally (`# pylint: disable=...`) when
  [common-failures.md](common-failures.md) recipe asks for a real fix.
  Disable comments are only acceptable for documented platform-specific
  reasons.

## Recovery from a stuck gate

Read [the troubleshooting guide](../../../../CONTRIBUTING.md#when-a-gate-fails).
If the request was rejected or no build appears, give a CI maintainer the
PR URL, head SHA, command and bot response.
