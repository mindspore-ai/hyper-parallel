# AutoGitHub — Pipelines & Interactive Enforcement

Moved from SKILL.md entry. Command flags: [commands.md](commands.md).
AI step playbook: [orchestration.md](orchestration.md).

## Lint ownership: pre-commit git hook

Lint (pylint + markdownlint) runs via the project's **pre-commit git hook**
(`bash scripts/pre-commit/install.sh`). AutoGitHub does not duplicate it. Missing
hook → non-blocking reminder on `autogithub commit`.

For manual commits, compare or install the optional hook. Refresh the script path in any
copy installed before the rename and preserve local checks.

```bash
hook=$(git rev-parse --git-path hooks/commit-msg)
if [ -e "$hook" ]; then
    diff -u "$hook" .agent/hooks/commit-msg
else
    install -m 755 .agent/hooks/commit-msg "$hook"
fi
```

## Pipeline A — `autogithub commit` (per-commit, fast)

```text
AGENTS catalog check → preview commit-msg → git commit (pre-commit hook lint) → push
```

No UT/ST gates here — keep commits cheap; regression at PR time.

## Pipeline B — `autogithub pr` (PR-time, regression)

```text
UT(scope?) → ST(scope?) → PR title+body preview → create PR
```

- **UT / ST gates:** `skip` / `changed` / `full`. Defaults when user hits Enter: UT=`changed`, ST=`skip`.
- `changed` = test files in this PR's diff; `full` = whole suite (`tests/ut` or torch ST).
- If the requested ST cannot run, report the missing launcher, device or dependency. Keep the requested scope.
- `pr --to N --amend` uses the same gates. ST defaults to `skip` on updates. `changed` reads tracked changes against HEAD.
- Content preview last — written content must match what passed gates.

## Interactive enforcement (script-level)

Both classes use `sys.stdin.isatty()`.

### Class 1 — Gate choices

- **tty:** ask UT then ST one-at-a-time (`c`/`f`/`n`/Enter).
- **non-tty (agent):** `AutoGitHubError` listing undecided gates + exact flags. Agent asks user in chat, re-invokes once with all flags.

Flags: `--ut {skip,changed,full}`, `--st {skip,changed,full}`.

### Class 2 — Content previews

`commit` / `pr` / `update` refuse content the user has not seen.

- **tty:** bordered preview; Enter/`y` accept, `e` abort to edit, `c` cancel.
- **non-tty:** error naming the flag (`-m` / `--title` / `--body`) after user approval.

**Never** pass `-m`/`--title`/`--body` the user has not explicitly approved.
