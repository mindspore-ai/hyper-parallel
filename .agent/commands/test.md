# /test — Run Test Stage (pytest)

Delegates to the `autogithub` skill's `test` command.
The workflow should be used for repository test execution after lint checks are already handled separately.

## Usage

```bash
/test
```

## What It Does

Runs the **test stage**:

1. **pytest** on `tests/ut`

Lint checks are handled separately through `autogithub check`, `pre-commit`, or other repository workflows.

## See Also

- `.agent/skills/autogithub/SKILL.md` — full autogithub workflow
- `autogithub check` — lint only, includes pylint and markdownlint
- `autogithub commit` — stage, commit-stage lints, commit, push
