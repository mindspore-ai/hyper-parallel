# AutoGitHub examples for GitHub

## Create a pull request

Check the [remote configuration](commands.md#github-fork-workflow). In this example
`origin` is a writable fork and `upstream` is the target. Inspect both before submitting.

```bash
autogithub() { python3 .agent/skills/autogithub/scripts/autogithub.py "$@"; }
git remote -v
git remote get-url --push --all origin
git switch -c feat/operator upstream/master
# Make the edits, then stage the intended paths including additions.
git status --short
autogithub check
autogithub commit -m "feat(shard): support the new layout"
autogithub pr --analyze-only
```

Write the title and description in English using [the upstream template](orchestration.md#language-and-templates).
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

## Inspect a PR without writing

```bash
autogithub status mindspore-ai/hyper-parallel#160
python3 .agent/skills/gate-doctor/scripts/gate_doctor.py diagnose mindspore-ai/hyper-parallel#160
```

Compare the PR head with the SHA in the check report. Follow the
[diagnosis guide](../../gate-doctor/references/diagnose-signals.md)
if the report is incomplete or points to an earlier revision.
