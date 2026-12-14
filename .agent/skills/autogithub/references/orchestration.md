# AI Orchestration (autogithub)

How an AI agent should drive `autogithub` end-to-end. Companion to
`SKILL.md`, which only sketches the high-level pipelines.

The user types **one** intent. The agent calls **one** autogithub subcommand,
then handles per-step gate questions in chat. The script enforces interaction
at every choice and content point — AI cannot silently bypass.

---

## "给我创建 commit" (or `/autogithub commit`)

1. Generate a Conventional Commits message from `git diff --cached`.
2. **Show the message to the user in chat.** Wait for OK / edit / cancel.
3. Run `autogithub commit -m "<approved msg>"`.
4. Script stages, prints a non-blocking warning if the pre-commit hook is
   missing, runs `git commit` (the hook auto-runs lint), then pushes.
5. **No UT/ST gate at commit time** — heavy regression checks belong to PR
   time, commits should stay cheap.

## "给我提交 PR" (or `/autogithub pr`)

1. Confirm the checked-out feature branch, GitHub fork and target branch.
2. Choose the UT and ST scopes from `skip`, `changed` and `full` based on the diff and agreed validation.
3. Check the commit count. Use the merge base to inspect exactly what the PR will change.
4. Generate PR title+body from
   `autogithub pr --analyze-only --ut skip --st skip` + raw diff +
   `.github/PULL_REQUEST_TEMPLATE.zh-CN.md`.
   **Show to user**, get OK / edit / cancel.
5. Run `autogithub pr --ut <decision> --st <decision> --title "..." --body "..."`.
6. Script runs gates (skip / scoped pytest / full pytest), then creates PR.

If the working tree is dirty when AI runs `autogithub pr`, the script errors
"Uncommitted changes detected, please commit first" — AI then runs the
**commit** subflow above, then re-runs `autogithub pr`.

## "更新现有 PR" (or `/autogithub pr --to N --amend --no-rebase`)

Use `pr --to N --amend` on the exact fork head. Specify `--ut` off-tty.
ST defaults to `skip` for updates. Pass `--st changed` or `--st full` to run it.
The `changed` scope reads tracked, staged and unstaged changes against HEAD.
Stage new tests explicitly before using it. A failed catalog check blocks the amendment.

---

## Failure self-loop

Each stage failure returns non-zero with clear text. AI:

1. Read the error.
2. If fixable in code (lint warning, test assertion, type error) — apply the
   fix and re-run the same stage.
3. If the same root cause repeats across attempts — stop, surface the
   failing output to the user, ask for direction.

No hard retry cap, but **never silently move past a failure**. Repeated
same-root-cause failures mean the AI's mental model is wrong — consult.

---

## PR description content (fill the template)

**When adding a description to an existing PR, first fetch the PR's current
description and use it as the template — strictly do NOT modify the template
content; only fill in the blanks.**

Read JSON analysis + raw diff, fill each section of
`.github/PULL_REQUEST_TEMPLATE.zh-CN.md`:

- **What type of PR is this?** → `/kind` label inferred from commit types
  (feat→feature, fix→bug, refactor→refactor, chore/docs/test→task,
  style/cleanup→clean_code)
- **What does this PR do / why** → reason, architecture, API changes,
  file stats, affected functionality
- **Which issue(s) this PR fixes** → extracted from commit messages (`#NNN`)
- **Test Plan and Test result** → test file coverage from diff analysis
- **Self-checklist** → kept from template (user fills)

If the template file is missing, the script falls back to a minimal inline
template.

### Writing rules

1. **Chinese** for all content, English only for code identifiers
   (`` `func_name` ``)
2. **Explain the "why"** — what problem existed, how the change addresses it
3. **Be specific** — reference function names, class names, file paths with
   inline code
4. **Group by module/file** when showing changes
5. **Include statistics** from the analysis (file counts, line counts)
6. **Do NOT include** `test_*` method names, `Test*` class names, or
   `_private()` references
7. Keep total body **30-50 lines**

---

## ANTI-PATTERNS (NEVER do these)

The script-level enforcement exists because of these exact past failures:

1. **Generating a commit message and passing `-m "..."` without showing the
   user first.** Every commit message must be user-approved.
2. **Generating PR title/body and passing `--title/--body` without showing
   the user first.** Same rule.
3. **Adding `--ut skip --st skip` because "the script asks too much".** Only
   skip if the user explicitly chose to skip.
4. **Catching a non-tty `AutoGitHubError` and retrying with skip flags.** The
   error is asking you to ask the user — read it, then ask.
5. **Self-looping past three failures of the same kind without checking in.**
   Repeated failures mean wrong mental model — stop.
6. **Chaining `autogithub commit` → `autogithub pr` in one turn without surfacing
   both the commit message and the PR description in chat.** Even with
   script enforcement, the chat must show what is about to happen.

### Rationalizations to reject

- "It will be fine, I'll just force-push quickly" — NO. Confirm with user.
- "Nobody else is using this branch" — You don't know that. Ask first.
- "Tests are too slow, I'll just `--ut skip`" — Only skip if user says so.
