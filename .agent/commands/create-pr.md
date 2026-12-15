# /create-pr — Create Pull Request to Upstream

Use [autogithub](../skills/autogithub/references/commands.md) for GitHub. Verify the fork and upstream remotes first.

## Usage

```bash
/create-pr                          # choose test scopes interactively
/create-pr --ut changed --st skip   # explicit scopes for a non-interactive run
/create-pr --to 123 --amend --no-rebase --ut changed  # amend a checked-out PR
/create-pr --reviewer zhangsan      # request review
```

## What It Does

Pass the arguments to `autogithub pr`. Without a TTY, specify `--ut` and `--st` for a new PR.
Each accepts `skip`, `changed` or `full`. An update requires `--to N --amend`. ST defaults to `skip` on updates.
Run the owning launcher explicitly for worker-only edits.
Review the commits and test results before publishing the branch and PR.
