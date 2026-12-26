# Monitoring an authorized GitHub PR

`diagnose` and `autofix` return once. Only monitor when requested. Use the host's available
waiting mechanism and disclose if continued monitoring is unavailable.

1. Verify the repository, author, source branch and current head. Read [the signals](diagnose-signals.md)
   and existing command comments before acting, including on resume.
2. Keep the tested SHA, build URL, failed stages, test identifiers, requested reruns and outcomes.
   Respect the requested retry limit and server backoff. Avoid duplicate requests while a build runs.
3. For a failure, [check the evidence](flake-policy.md) before proposing edits or a retry.
   Use the [submission workflow](../../autogithub/SKILL.md) for authorized amendments.
   Read the new head after a push and refresh the checks.
4. After a build succeeds, confirm the current head and `label-check` on GitHub.
   Preserve the difference between a regular pass and a pass with overtime.
5. If the PR closes, the user stops monitoring, the retry budget is exhausted, or progress
   requires maintainer input, report the last verified state and blocker.

Use the [final report](final-report.md) to separate observed results from pending work.
