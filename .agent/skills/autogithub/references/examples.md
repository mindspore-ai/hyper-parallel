# AutoGitHub examples for GitHub

## Create a pull request

Check the [remote configuration](commands.md#github-fork-workflow). In this example
`origin` is a writable fork and `upstream` is the target. Inspect both before submitting.

```bash
autogithub() { python3 .agent/skills/autogithub/scripts/autogithub.py "$@"; }
git remote -v
git remote get-url --push --all origin
git switch -c feat/operator upstream/master
# Make the intended edits and explicitly stage any new files.
git status --short
autogithub check
autogithub commit -m "feat(shard): support the new layout"
autogithub pr --analyze-only
```

Write the description using [the GitHub template](../../../../.github/PULL_REQUEST_TEMPLATE.zh-CN.md).
Include actual test results and check the staged scope. For a change with both UT and ST launchers,
use the reviewed title and body with the intended scopes.

```bash
autogithub pr --ut changed --st changed --title "$PR_TITLE" --body "$PR_BODY"
```

## Update an existing pull request

```bash
autogithub status https://github.com/mindspore-ai/hyper-parallel/pull/160
# Verify the PR author, head branch and SHA, then edit that checkout.
autogithub pr --to 160 --amend --no-rebase --ut changed
autogithub status 160
```

Use `autogithub update 160 --title "$PR_TITLE" --body "$PR_BODY"` for a description-only change.
This sends a GitHub API update without rewriting the branch.

## Check before committing

> Goal: Run lint checks without committing, to preview issues first.

```bash
# Make changes, then check only
/autogithub check

# Output (example — some checks fail):
#   🔍 运行代码检查...
#   [pylint]
#   my_module.py:42:0: E0602: Undefined variable 'foo'
#   ❌ 检查未通过

# Fix the issue, then commit
/autogithub commit -m "fix: remove undefined variable reference"
#   🔍 运行代码检查...
#   ✅ 所有检查通过
#   ✅ 已创建 commit: a1b2c3d4
```

---

## Read a GitHub PR by URL

> Goal: Check a colleague's PR status using URL or number.

```bash
# By number (uses upstream from git remotes)
/autogithub status 160

# By full URL
/autogithub status https://github.com/org/repo/pull/160

# Output:
#   ╔══════════════════════════════════════════════════════════════════╗
#   ║  PR #160: feat: add new distributed operator
#   ╚══════════════════════════════════════════════════════════════════╝
#   状态: 🟢 开放中
#   作者: zhangsan
#   分支: feat/new-op → master
#   创建: 2026-01-15  更新: 2026-02-01
#   统计: +120 -30 | 5 文件 | 3 commits
#   审核人: lisi, wangwu
#   🔗 https://github.com/org/repo/pull/160
```

---

## Example of an interactive submission

> Goal: Show the full chat-driven flow when an AI agent
> drives `autogithub` from "implement a feature" to "PR open and described".
> Demonstrates: per-step UT/ST prompts, content previews, non-tty errors as
> teaching messages.

```text
USER: 我新加了 core/foo.py + tests/ut/core/foo/test_foo.py，帮我提交并开 PR

AGENT: I'll commit then open the PR. First the commit.
       Generating commit message from `git diff --cached` …

       ┌────────────────── Proposed commit message ──────────────────┐
       │ feat(core): add foo distributed op                          │
       │                                                              │
       │ Adds Foo op covering case X; UT in tests/ut/core/foo/test_foo │
       └──────────────────────────────────────────────────────────────┘
       OK / edit / cancel?

USER: OK

AGENT: $ autogithub commit -m "feat(core): add foo distributed op …"
       [WARN] pre-commit hook not installed — this commit will skip lint.
              Install: bash scripts/pre-commit/install.sh
       Created commit a1b2c3d4
       Pushed to origin/feat/foo

       Now opening PR. Running gates one at a time.

       UT? c=changed (本 PR 涉及的 UT 测试) / f=full (全量 tests/ut) / n=skip
           default c

USER: c

AGENT: ST? c=changed / f=full / n=skip — default n (需多卡环境)

USER: n

AGENT: $ autogithub pr --analyze-only --ut skip --st skip   # for content gen
       [analysis JSON returned]

       Generating PR title + body from diff + .github template …

       ┌─────────────────────── PR title ────────────────────────────┐
       │ feat(core): 新增 Foo 分布式算子（覆盖场景 X）               │
       └──────────────────────────────────────────────────────────────┘

       ┌─────────────────────── PR body (excerpt) ───────────────────┐
       │ /kind feature                                                │
       │                                                              │
       │ **What does this PR do**                                     │
       │ 新增 Foo 算子 …                                              │
       │ ...                                                          │
       └──────────────────────────────────────────────────────────────┘
       OK / edit / cancel?

USER: OK

AGENT: $ autogithub pr --ut changed --st skip \
            --title "..." --body "..."
       Updating remote info...
       UT gate (changed, 1 files):
         tests/ut/core/foo/test_foo.py
       ........  [100%]
       1 passed in 4.12s
       UT gate passed.
       Submitting 1 commits to org/hyper-parallel
       Creating PR...
       PR created successfully!
          https://github.com/org/hyper-parallel/pull/567
```

**Key things this scenario shows:**

- AI **never** passes `-m / --title / --body` without first showing the user.
- AI asks **one gate at a time** (UT then ST), not a single bundled menu.
- `--ut changed` runs only the test files in the PR diff (here 1 file),
  not the whole `tests/ut` suite.
- ST default is `skip` because most envs are single-card; user can opt up to
  `c` or `f` when running on 8-card.
- The pre-commit hook warning is non-blocking — the commit still goes
  through, the user is told how to install the hook.

**What the AI must NOT do:**

- Self-generate a commit message and pass `-m "..."` without preview.
- Catch the non-tty `AutoGitHubError` listing UT/ST flags and silently retry
  with `--ut skip --st skip`.
- Chain `commit` → `pr` in one turn without surfacing both the commit
  message and the PR title/body in chat.
