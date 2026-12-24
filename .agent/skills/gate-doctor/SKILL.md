---
name: gate-doctor
description: >-
  Diagnose GitHub PR checks and Jenkins failures for the current head. Use for 门禁, /check-pr
  or /retest. A status inquiry is read-only.
---

# Gate Doctor

Start with a read-only diagnosis of the current GitHub head. Use
[autogithub](../autogithub/SKILL.md) for submission or PR metadata changes.

## Tool Requirements

- Authenticate on github.com with `gh auth login`, `GH_TOKEN` or `GITHUB_TOKEN`.
  Posting commands requires permission to comment on the PR.
- Set `GATE_DOCTOR_REPO=owner/hyper-parallel` when using bare PR numbers.
- For optional Jenkins log analysis, set `JENKINS_URL` and pass the verified `--jenkins-job` name.
- Check [the submission workflow](../autogithub/SKILL.md) before publishing fixes.

## Subcommands

| Intent | Command | Purpose |
|---|---|---|
| Check status / 诊断门禁 | `diagnose <pr>` | Read-only GitHub status, check runs and labels |
| 触发门禁 / `/retest` | `retest <pr>` | Post `/retest` |
| 校验描述 / `/check-pr` | `check-pr <pr>` | Post `/check-pr` |
| 修绿 / autofix / 一直跑到通过 | `autofix <pr>` | Read-only plan for the caller |

```bash
python3 .agent/skills/gate-doctor/scripts/gate_doctor.py diagnose OWNER/REPO#N
```

Use a full GitHub PR URL or `owner/repo#N` to select a repository explicitly.
Always start with `diagnose`. Neither `diagnose` nor `autofix` edits files, posts a comment or starts a watcher.

## Load-by-phase navigation

| When | Read first |
|---|---|
| Any subcommand mechanics, stuck gate, pylint invoke | [references/workflow.md](references/workflow.md) |
| GitHub checks and optional Jenkins evidence | [references/diagnose-signals.md](references/diagnose-signals.md) |
| Monitoring a PR and stopping conditions | [references/closed-loop.md](references/closed-loop.md) |
| Triage of regressions, flaky tests and inconclusive failures | [references/flake-policy.md](references/flake-policy.md) |
| PR-INDUCED production fix vs deep→ask-human | [references/root-cause-fix.md](references/root-cause-fix.md) |
| Before editing for a `Check_*` / `/check-pr` failure | [references/common-failures.md](references/common-failures.md) |
| Every terminal exit (success or escalate) | [references/final-report.md](references/final-report.md) |

## GitHub review and CI

Follow the [current CI and review rules](../../../CONTRIBUTING.md#ci-review-and-merge).
Check the PR head SHA again before reporting success. Review approval, CLA and CI are distinct.
A label or an older successful build alone cannot establish the current head's result.
Report missing or incomplete checks explicitly. Post a single command only for an authorized request.

The Jenkins-specific procedures in the references apply only with a verified job and build
for this PR and head. Use the GitHub rules above for PR status and merge eligibility.

**Edits**

- No file edits before `diagnose`.
- Never `git push --force`.
- After `.py` edits, run pylint with the repository's `.pylintrc` and resolve reported violations.
- Out-of-diff failures need 3-question triage — not auto-UNRELATED.
- PR-INDUCED → root-cause fix in **production** code (no skip/xfail/
  soften asserts / drop params / change `arg_mark` level) — see
  root-cause-fix.
- Trivial `Check_*` (recipe, ≤5 LoC, one file) → patch; deep Smoke/UT/ST/
  ops → `needs-human-guidance` + final report.
- Every terminal exit emits the final-report template.

## Safety & restrictions

- `diagnose` read-only; `retest`/`check-pr` only post one comment.
- `autofix` stays inside the PR diff; never edit `upstream/master`;
  touch PR template only if that is the failing check.
- No AI attribution trailers in commits (`autogithub` hook rejects them).
- Do not touch submodules unless the
  failure is inside tracked submodule files.
- If `.agent/rules/code-style.md` exists, load it before patching
  (tie-break vs pylint).

## Error quick fix

| Error | Fix |
|---|---|
| Missing credential | Check `gh auth status --hostname github.com` or the process token |
| Missing repository or Jenkins configuration | Set `GATE_DOCTOR_REPO` or pass an explicit PR reference; set `JENKINS_URL` only with `--jenkins-job` |
| Cannot reach the configured Jenkins host | Verify `JENKINS_URL` and the network path |
| No failure comments | Read checks and statuses for the current head |
| Same failure after autofix | Stop; ask user (may need manual root cause) |
| autogithub refuses (submodule dirty) | Inspect `git -C <submodule> status --short` and preserve unrelated changes |
