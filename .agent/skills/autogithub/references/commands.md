# AutoGitHub Command Reference

Complete parameter docs, execution flows, and setup instructions.

---

## 1. commit — Stage, Preview Message, Commit, Push

```bash
autogithub commit                      # generate + preview commit message, then commit
autogithub commit -m "feat: new thing" # specify commit message (skips preview)
```

### Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `-m`, `--message` | Commit message | Auto-generated; previewed on tty, required on non-tty |

### Execution Flow

```text
Check the staged scope → prepare tracked edits if needed → warn if pre-commit
  hook missing → AGENTS catalog check → preview commit message (tty) /
  require -m (non-tty) → git commit (pre-commit hook auto-runs lint) →
  git push <fork> <branch>
```

For `commit` and `pr --to N --amend`, review both `git diff` and
`git diff --cached`. An explicit index is used as staged. If tracked edits
also remain unstaged, the command stops to avoid mixing changes. With an
empty index, the command stages tracked changes, updates copyright years
and excludes cosmetic-only edits. Stage intended additions explicitly.

### Lint Ownership

- Lint (pylint + markdownlint) is owned by the project's **pre-commit git hook**, installed via `bash scripts/pre-commit/install.sh`. The hook fires on every `git commit` automatically — autogithub does not duplicate it.
- If the hook is not installed, `autogithub commit` prints a one-line install reminder and continues (non-blocking).
- **AGENTS catalog** (`check_agents_catalog.py`) runs in `autogithub commit` and `autogithub check` (blocking). Checks the Skills and Agents tables in `.agent/AGENTS.md` against the files on disk.
- For an explicit no-commit precheck, use `autogithub check` (see §2).

### Commit Message Convention

| Prefix | Purpose |
|--------|---------|
| `feat:` | New feature |
| `fix:` | Bug fix |
| `refactor:` | Refactoring |
| `docs:` | Documentation |
| `test:` | Tests |
| `chore:` | Build/tooling |

**No AI-assistant/IDE attribution or third-party references** — Commit messages should only describe business-side changes. Must not contain attribution trailers (`Made-with: <tool>`, `Co-authored-by: <AI assistant>`) or third-party AI tool/service names.
See [hook installation](pipelines.md#lint-ownership-pre-commit-git-hook) for manual commits.

---

## 2. check — Run Lint Checks Only

```bash
autogithub check    # check tracked changes without committing
```

Stage intended new files first. The check compares tracked changes with `HEAD` and preserves the index.
The first step is always `.agent/rules/code-style.md` validation plus auto-fix for mechanical issues.

### Check Tools & Thresholds

| Tool | Threshold | Target Files |
|------|-----------|-------------|
| pylint | max-line-length=120, design/similarities disabled | `*.py` |
| lizard | CCN≤15, NLOC≤100 | `*.py`, `*.c/cpp/h` |
| cpplint | Google C++ style | `*.c`, `*.cc`, `*.cpp`, `*.h`, `*.hpp` |
| clang-format | Formatting (dry-run, no modify) | `*.c`, `*.cc`, `*.cpp`, `*.h`, `*.hpp` |
| cmakelint | CMake style | `CMakeLists.txt`, `*.cmake` |
| shellcheck | Shell script analysis | `*.sh`, `*.bash` |
| codespell | Spelling check | All text files |
| markdownlint-cli2 | Standard rules | `*.md` |
| agents-catalog | [Skill and agent catalogs](../../../AGENTS.md) | Always (full tree) |

AutoGitHub installs required `pylint`, `lizard` and `markdownlint-cli2` tools using `.pre-commit-config.yaml`.

---

## 3. test — Run pytest Only

```bash
autogithub test
```

Runs `pytest tests/ut -v` only. Lint checks are intentionally excluded from the test stage.

---

## 4. pr — Create Pull Request

```bash
autogithub pr                        # create a PR from one commit
autogithub pr --analyze-only         # read the diff without committing, pushing or creating a PR
autogithub pr --squash               # create PR (squash into 1 commit)
autogithub pr --base develop         # target branch
autogithub pr --reviewer zhangsan    # assign reviewer
autogithub pr --ut skip --st skip    # skip both gates (only if user opted in)
autogithub pr --ut full              # run full UT suite instead of changed-scope
```

### Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--base <branch>` | PR target branch | upstream default branch (master) |
| `--reviewer <users>` | Reviewers (comma-separated) | None |
| `--squash` | Squash all commits into one | Off |
| `--ut {skip,changed,full}` | UT gate: skip / changed (PR-diff scope) / full | Ask on tty (Enter→`changed`); error on non-tty |
| `--st {skip,changed,full}` | ST gate: skip / changed (PR-diff scope) / full | Ask on tty (Enter→`skip`); error on non-tty |

### Smart Branch Strategy

| Current Branch | Behavior | Reason |
|----------------|----------|--------|
| Feature branch | Use current branch directly | Recommended, simple |
| master/main | Auto-create `pr/<timestamp>` branch | Protect main branch |

### Execution Flow

```text
1. Check env (token, remotes, uncommitted changes)
   ⚠ Refuse if uncommitted changes exist — commit first
2. Resolve UT/ST gates (ask one-at-a-time on tty; error on non-tty if undecided)
3. Run UT gate (changed: only PR-diff test files; full: tests/ut)
4. Run ST gate when scope != skip (changed launchers under `tests/torch` or the full `tests/torch` tree)
5. Preview or provide the title and body from the GitHub template
6. Determine branch type
   • feature branch → use directly
   • master/main → create new branch + cherry-pick
7. Push the branch. An explicit squash may replace the exact pre-squash fork tip with a lease.
8. Call API to create PR, output URL
```

### Auto-generated PR Description

The draft reads the [upstream target's template](orchestration.md#language-and-templates).
Review the inferred type and explicit closing references. Write the title and description
in English and include the rationale and actual test results. Off-tty, use `--title` and `--body`.
Use `--analyze-only` to inspect the committed diff without publishing.

---

## 5. pr --to — Amend an Existing PR

```bash
autogithub pr --to 160 --amend --no-rebase --ut changed
```

### Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--to N` | Checked-out PR number | Required |
| `--amend` | Update the single existing commit | Required |
| `--no-rebase` | Keep the current base | Off (rebase on) |
| `--ut {skip,changed,full}` | Run UT on tracked local changes for `changed` | Ask on tty (Enter→`changed`); error on non-tty |
| `--st {skip,changed,full}` | Run ST with the selected scope | `skip` |
| `-m`, `--message` | Replacement commit message | Keep current message |

### Safety

- Start from the checked-out source branch at the exact GitHub PR head.
- Keep one commit per HyperParallel PR. Use `--amend` for review fixes and `--no-rebase` to keep the base.
- A failed rebase is aborted. The local amendment remains, and the remote is unchanged.
- History rewrites save a backup and use a lease tied to the observed SHA. Check the new head after pushing.

---

## 6. status — View PR Status

```bash
autogithub status 160
autogithub status https://github.com/org/repo/pull/160
```

Read-only. Displays: state (open/merged/closed/draft), author, branches, timestamps, stats (+/-/files/commits), reviewers, and URL.

---

## 7. update — Regenerate PR Description

```bash
autogithub update 160
```

Re-analyzes PR diff and regenerates description via API. No code or commit changes. Preserves original title if it looks better than auto-generated one.
Off-tty, supply `--title` and `--body`. Preserve existing reviewer context.

---

## 8. squash — Squash PR Commits

```bash
autogithub squash 160              # squash all commits
autogithub squash 160 -m "message" # specify squash commit message
```

### Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `pr_ref` | PR number or URL | Required |
| `-m`, `--message` | Squashed commit message | First commit's message |

### Safety

- Only executes if PR has > 1 commit.
- Uses the merge base and verifies the resulting tree against the backup.
- Requires a clean checkout at the PR head. Pushes the source ref with an explicit SHA lease.
- Uses first commit's message as default.

---

## Setup & Prerequisites

### GitHub fork workflow

Run from the repository root. Verify Git push access separately.

```bash
autogithub() { python3 .agent/skills/autogithub/scripts/autogithub.py "$@"; }
git remote -v
gh auth status --hostname github.com
# Defaults are origin for the fork and upstream for the target.
# Example for a checkout with origin pointing to the main project
export AUTOGITHUB_FORK_REMOTE=github-fork
export AUTOGITHUB_UPSTREAM_REMOTE=origin
git remote get-url --push --all "$AUTOGITHUB_FORK_REMOTE"
```

Update commands reject a PR link outside the configured upstream.
