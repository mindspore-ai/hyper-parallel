# Reading PR checks

Run `diagnose` with the full PR URL or `owner/repo#N`. Use the
[repository CI rules](../../../../CONTRIBUTING.md#ci-review-and-merge) for the current requirements.

## GitHub (default)

1. Record `pr.head` and `pr.author`. Inspect the commit statuses in `statuses` and checks in `check_runs`.
   If `incomplete` is true, inspect the remaining results on GitHub.
2. Match the tested commit in the bot's report to `pr.head`. Check the GitHub `label-check` details.
   Either `ci-pipeline-passed` or `ci-pipeline-passed-but-overtime` can satisfy the label requirement
   within 24 hours of its latest addition. Preserve the overtime indication in the report.
3. A label name alone gives neither its age nor the tested SHA. Recheck the head after any push.
   Treat missing or pending evidence as unverified. Report CLA, description checks and approvals separately.

## Optional Jenkins diagnostics

With `--jenkins-job` and a configured `JENKINS_URL`, the script searches the specified job for
the newest non-aborted build matching the exact PR number. Check that the job belongs to this
repository and the build tested this SHA before using `failed_stages`, `failures` or `test_failures`.

- `BUILDING` means wait for this build. `previous_pipeline_number` may refer to an older failure.
- `check_pr_failure` and `gate_trigger_blocked` come from comments and can be stale.
- `is_bypass_build` flags a short success with no parsed failures. Duration alone proves nothing.
- `gate_ok` is `null` in this mode. Use the GitHub checks above for the current result.

For a failure, follow [triage](flake-policy.md). For an authorized monitoring task, follow
[the monitoring procedure](closed-loop.md).
