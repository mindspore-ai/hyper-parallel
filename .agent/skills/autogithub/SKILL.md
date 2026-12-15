---
name: autogithub
description: >
  GitHub fork workflow: commit, push, create or amend a PR, status, squash,
  lint/test. Triggers: 帮我提交, create PR, PR 状态, /commit, /create-pr, etc.
  Use for GitHub PR updates and local checks.
---

# AutoGitHub

Load `.agent/rules/code-style.md` before generate/modify/commit.
Verify the source and target before publishing.

## When to Activate

| Intent | Command |
|---|---|
| 提交 / push | `commit` |
| 创建 PR | `pr` |
| 修改 PR 代码 | `pr --to N --amend` |
| 修改标题或描述 | `update` |
| PR 状态 | `status` |
| squash | `squash` |
| lint only | `check` |
| slash | `/commit`, `/create-pr`, `/test`, `/gen-commit-msg` |

## Tool Requirements

- `git` and Python. Local `check` and `test` need no GitHub authentication.
- For publishing, sign in to github.com with `gh auth login` or provide `GH_TOKEN` or `GITHUB_TOKEN`.
  Verify the API account and Git push access separately.
- Check both fetch and push URLs. Defaults are `origin` for your fork and `upstream` for the target.
  For other names set `AUTOGITHUB_FORK_REMOTE` and `AUTOGITHUB_UPSTREAM_REMOTE`.

## Execution

```bash
python3 .agent/skills/autogithub/scripts/autogithub.py --help
```

Quick command table + full flags: [references/commands.md](references/commands.md).

## Core flow (standard)

```text
feature branch → one commit → autogithub pr → review → autogithub pr --to N --amend --no-rebase
```

Pipelines (commit vs PR gates), lint hook ownership, interactive UT/ST and
content-preview rules: **read [references/pipelines.md](references/pipelines.md)
before running `pr` or non-tty `commit`.**

AI orchestration + anti-patterns: [references/orchestration.md](references/orchestration.md).

## Hard rules

- Show user commit msg / PR title / body before re-invoke with `-m`/`--title`/`--body`
- Ask UT/ST one at a time; never `--ut skip --st skip` unless user chose skip
- Back up before rewriting. Pin the lease to the verified fork head.
- No AI attribution trailers in commits
- STOP and ask before: force-push shared branches, delete others' remote branches, squash/amend others' PRs

## Error quick fix

| Error | Fix |
|-------|-----|
| Missing credentials | Verify `gh auth status --hostname github.com` or the process token |
| Missing or reversed remotes | Inspect `git remote -v` and configure the names above |
| Push rejected | Fetch and compare the current fork head before deciding how to integrate it |

## References

- [references/commands.md](references/commands.md)
- [references/pipelines.md](references/pipelines.md)
- [references/orchestration.md](references/orchestration.md)
- [references/examples.md](references/examples.md)
