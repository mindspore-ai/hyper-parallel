---
name: autogithub
description: >-
  Check local changes, run UT, or publish a commit or PR through a GitHub fork. Use for
  /commit, /test, /create-pr and PR metadata. For CI failures use gate-doctor.
---

# AutoGitHub

Run from the repository root with Git, Python and PyYAML. Use
[code style](../../rules/code-style.md) for edits and
[contribution rules](../../../CONTRIBUTING.md) for publication.

```bash
autogithub() { python3 .agent/skills/autogithub/scripts/autogithub.py "$@"; }
autogithub --help
```

## Language and templates

Write PR titles, PR descriptions, issue titles and issue bodies in English.
Follow the [upstream template and issue forms](references/orchestration.md#language-and-templates)
when creating or editing GitHub content. Review generated drafts before publishing.

## Select the operation

| Request | Command | Effect |
|---|---|---|
| Lint tracked changes | `autogithub check` | Local checks and mechanical fixes. Inspect the resulting diff. |
| Run CPU unit tests | `autogithub test` | Runs `pytest tests/ut -v`. |
| Inspect a PR | `autogithub status OWNER/REPO#N` | Reads PR metadata. Use [gate-doctor](../gate-doctor/SKILL.md) for checks. |
| Analyze a committed branch | `autogithub pr --analyze-only` | Fetches the target and prints JSON. No publication or test run. |
| Commit and push | `autogithub commit -m "…"` | Commits tracked changes and staged additions, then pushes to the fork. |
| Open a PR | `autogithub pr` | Tests the selected scope, pushes the source branch and creates a GitHub PR. |
| Apply review fixes | `autogithub pr --to N --amend` | Rewrites the checked-out PR commit and rebases by default. |
| Edit title or description | `autogithub update N --title "…" --body "…"` | Updates GitHub metadata only. |
| Consolidate a PR | `autogithub squash N` | Rewrites the verified fork branch. |

## Publication boundaries

- For local-only commits use Git. The `commit` command includes a push. A request
  to inspect, review or draft content does not authorize publication.
- Review `git diff` and `git diff --cached`. With no staged changes the
  command prepares all tracked edits. When staging files explicitly, include
  the full intended change and isolate other tracked edits before committing.
- Inspect [the fork and upstream](references/commands.md#github-fork-workflow).
  Set `AUTOGITHUB_FORK_REMOTE` and `AUTOGITHUB_UPSTREAM_REMOTE` to the actual names
  if they differ from `origin` and `upstream`. For API access use the active
  `gh auth login --hostname github.com` account or `GH_TOKEN` / `GITHUB_TOKEN`.
- Before writing, verify the intended files and show the commit message or PR
  content. Use the [test and preview rules](references/pipelines.md) for the
  selected mode. Check [submission steps](references/orchestration.md) for a
  new PR, a history rewrite or a metadata-only change.
- Keep one commit per HyperParallel PR. Check the author's fork, branch and exact
  head before a rewrite. Preserve a backup and use an exact SHA lease. If the
  tip changes, inspect the new commits before proceeding. Verify the result on GitHub.

See [worked examples](references/examples.md) and [flags](references/commands.md).
