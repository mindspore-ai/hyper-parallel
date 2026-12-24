# GitHub submission steps

Start with [the command reference](commands.md#github-fork-workflow).
Check the fetch and push URLs, the active account and the upstream base.
Keep unrelated work separate. Review `git diff`, `git diff --cached` and
`git status --short` before committing. Stage new files explicitly.

## Language and templates

Use English for every GitHub pull request title and description and every
issue title and body. Translate the author's explanation when needed. Keep
literal error messages, code, identifiers and links intact.

- **Pull requests.** Read [the default PR template](../../../../.github/PULL_REQUEST_TEMPLATE.md)
  from the fetched upstream target branch. If absent, use the target's
  [English variant](../../../../.github/PULL_REQUEST_TEMPLATE.en.md).
  A template edited on the feature branch does not govern its own PR.
  Keep the exact headings, checklist wording and order. Change only the
  checkbox states supported by evidence.
- **Issues.** Select the upstream repository's
  [bug report](../../../../.github/ISSUE_TEMPLATE/001-bug-report.yml),
  [feature request](../../../../.github/ISSUE_TEMPLATE/002-feature-request.yml)
  or [RFC](../../../../.github/ISSUE_TEMPLATE/003-RFC.yml) on its default branch.
  Keep the title prefix and fill the required fields in English. The CLI below
  handles pull requests. Use the GitHub issue form or API for issue submission.

## New pull request

1. Inspect the merge-base diff and the commits on the feature branch.
   `autogithub pr --analyze-only` fetches the target and analyzes a clean,
   committed branch. For a working-tree draft use `git diff` and `git diff --cached`.
2. Fill the target template in English. Describe the problem, behavior,
   affected interfaces and validation limitations.
   Include observed test results even when the template has no separate test section.
3. Keep issue mentions distinct from closing directives. Use `Fixes #N` only
   for a verified issue in the target repository that this change should close.
   With no applicable issue, say so. Mark checklist items only when supported.
4. Show the proposed title and description before publication. Choose the
   [test scopes](pipelines.md) appropriate to the requested validation. A
   `changed` scope with no matching tests gives no coverage of unchanged callers.
5. For an authorized submission, pass the reviewed content and scopes to
   `autogithub pr`. Verify the returned URL, base, fork, branch, head SHA
   and commit count. Check for an existing PR before retrying an uncertain create.

## Existing pull request

- **Description only.** Read the current body first. Preserve reviewer context,
  pairing metadata and checklist wording. Pass both reviewed fields to
  `autogithub update N --title "$PR_TITLE" --body "$PR_BODY"`. Verify the
  returned content and unchanged head.
- **Code changes.** Check out the source branch at the current GitHub SHA.
  Resolve the intended changes there. `autogithub pr --to N --amend` updates
  a single-commit PR. Specify `--ut` off-tty. Specify `--st changed` or
  `--st full` for system tests. New tests must be staged before test selection.
  Use `--no-rebase` only when intentionally keeping the previous base.
- **After a rewrite.** Verify the current SHA and one-commit diff again.
  [Inspect checks](../../gate-doctor/SKILL.md) for that revision. A successful
  push alone gives no CI result.

If a step fails, inspect its output and remedy the cause before retrying.
Preserve local changes and the saved backup on a rebase or lease failure.
