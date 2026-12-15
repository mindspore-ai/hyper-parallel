# /commit — Stage, Check, Commit, Push

Use [autogithub](../skills/autogithub/SKILL.md) for a GitHub fork. Verify the fetch and push URLs first.
The workflow must load `.agent/rules/code-style.md` first and must not commit code that still violates it.

## Usage

```bash
/commit                     # interactive preview
/commit -m "feat: add X"    # required without a TTY
```

## What It Does

Review all tracked changes and stage intended new files. `autogithub commit` stages tracked edits, checks the catalog,
commits and pushes to the configured fork. Lint depends on the installed pre-commit hook. Run `autogithub check` for a separate preflight.
