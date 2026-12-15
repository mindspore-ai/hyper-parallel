# Failure triage

For each failure, record the tested commit, stage, test identifier, first relevant error and log link.
Check indirect dependencies even when the failing test is outside the PR diff.

## The 3-question triage (PR-INDUCED vs UNRELATED)

### Q1 — Did the PR change anything that the failing test transitively depends on at build / load time?

Check the PR diff for:

- `.gitmodules`, any submodule pin bump, third-party version change.
- Build files: `build.sh`, `CMakeLists.txt`, top-level `setup.py`, any
  `*.cmake` under the touched directory tree.
- Environment / runtime config: `ASCEND_*`, `TORCH_*`, `HCCL_*`, `NCCL_*`,
  conda or pip pinning, container image references.
- Test scaffolding the failing test loads transitively:
  `tests/common/mark_utils.py`, fixtures under the test's `conftest.py` chain.

If yes → likely PR-INDUCED even when the failing test file isn't
touched.

### Q2 — Does the failing test reach the PR's edited code?

Trace the failing test through imports and registration. For example, YAML changes under
`hyper_parallel/core/shard/ops/yaml/` can affect a test through dispatch.

When the test reaches PR code via an indirect import path (codegen,
plugin registration), trust the import chain over the test name.

### Q3 — Does the same failure reproduce on the base?

Compare the same test, input, dependencies, device configuration and launcher on the PR head
and its base. Match the failure signature. A pass on another PR or a missing baseline is
insufficient to attribute the failure.

## Per-failure decision tree

| Evidence | Action |
|---|---|
| Regression linked to the PR | Follow [root-cause-fix.md](root-cause-fix.md), run the affected test and check the patch. |
| Transient runner or service failure | Record the log evidence. Request a rerun only when authorized and no build is running. |
| Same failure on a comparable base or repeated upstream failure | Summarize the two results for a maintainer. Use the PR conversation only when authorized. |
| Unclear or conflicting evidence | Report the uncertainty and the smallest comparison that would resolve it. |

Review every failure in a mixed build. Keep the test suite intact. Do not comment out a test,
relax assertions, introduce skips or manually set labels to obtain a passing result.
See [when a gate fails](../../../../CONTRIBUTING.md#when-a-gate-fails).
