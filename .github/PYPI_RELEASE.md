# Publish HyperParallel wheels to PyPI

Use **Actions → Publish selected wheels to PyPI → Run workflow** on `master` in the
official repository. A merge, a push or a tag does not start this workflow.
Choose the exact batch for a **new** version. Leave `dry_run` checked to inspect
it without staging files or requesting PyPI credentials.

| Input | Value |
| --- | --- |
| `source_commit` | Full 40-character lowercase Git commit used for the build. The workflow runs from `master`. |
| `version` | Public version from the wheel metadata, without a `v` prefix. |
| `build_url` | The specific `https://repo.mindspore.cn/mindspore/hyper-parallel/version/YYYYMM/YYYYMMDD/<build>_<commit>_newest/unified/` directory. The `_newest` suffix is optional. |
| `wheels` | One or more exact filenames separated by commas or spaces. Omit directories. Each file and its `.sha256` must exist in `aarch64/` or `x86_64/` under that directory. |

For example, to select only CPython 3.11, paste the corresponding names from
the build. Replace `VERSION` and the platform tags with the actual values.

```text
hyper_parallel-VERSION-cp311-cp311-manylinux_2_34_aarch64.whl, hyper_parallel-VERSION-cp311-cp311-manylinux_2_34_x86_64.whl
```

## One-time setup

1. Protect the workflow and helper on `master`. Create the [GitHub environment](https://docs.github.com/en/actions/how-tos/deploy/configure-and-manage-deployments/manage-environments) `pypi`, allow deployments only from the `master` branch, require a release reviewer and disable administrator bypass.
2. In the project's [PyPI publishing settings](https://pypi.org/manage/project/hyper-parallel/settings/publishing/), add the GitHub Trusted Publisher for owner `mindspore-ai`, repository `hyper-parallel`, workflow `publish-pypi.yml` and environment `pypi`. No long-lived PyPI token is needed.

## Approve a release

1. Review the preview summary. The workflow checks the project, version, the abbreviated commit in `hyper_parallel/.commit_id`, file digests and wheel tags. Only matching CPython manylinux wheels are eligible. Check platform compatibility separately. The workflow never rebuilds, renames or retags a wheel.
2. Start a **new** run with the chosen inputs and clear `dry_run`. Before approving the `pypi` deployment, compare the commit, filenames and SHA-256 values **in that run** with the trusted build record. Reject unexpected changes. Approval allows public uploads that cannot be overwritten.
3. Check the **verify** job. It compares the exact published set, verifies publisher identity and signatures, and installs each wheel into a temporary target without running the package. A [publish attestation](https://docs.pypi.org/using-pypi/package-security/provenance/) identifies the publishing workflow. Retain the build record to trace the source commit.

Reruns cannot publish. If an upload fails partway, inspect PyPI before taking
further action. Existing versions are blocked and a failed verification does
not roll back an upload.
