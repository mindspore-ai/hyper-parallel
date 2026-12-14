# Gate report

Use the observed results from [diagnose](diagnose-signals.md). Omit empty sections.

- **PR** — Link, author, current head SHA and the commit actually tested.
- **CI** — State of `label-check`, the latest verified build link and whether the result was
  passed, passed with overtime, failed, pending or unverified. Report review and CLA separately.
- **Evidence** — Failing stage and test, first relevant error, log link, baseline comparison
  and the evidence connecting the failure to the change. Redact private data.
- **Actions** — Changes made, checks run, commands posted and outcomes by commit.
- **Remaining work** — Unverified items, blockers, retry limit reached or maintainer input needed.

If the head changed while gathering the report, refresh the checks before claiming success.
