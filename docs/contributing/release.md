# Release Process

**English** | [简体中文](release.zh.md)

## Version Naming

Follow semantic versioning (SemVer): `vMAJOR.MINOR.PATCH`.

- **MAJOR**: Incompatible API changes.
- **MINOR**: Backward-compatible new features.
- **PATCH**: Backward-compatible bug fixes.

## Maintenance and PyTorch compatibility

The maintainers commit to supporting and maintaining HyperParallel for at least 12 months from the date of its
PyTorch Ecosystem application. As new stable PyTorch versions are released, the maintainers will update HyperParallel
to support the two most recent stable releases.

In each HyperParallel release's notes, list the exact PyTorch versions and hardware tested and link to the passing
CI runs. Mark combinations that still need testing as pending validation and link to their tracking issues.

## Release Workflow

### 1. Prepare the Version

```bash
# Confirm all features for this release have been merged into master.
git checkout master
git pull upstream master

# Check the version number defined in setup.py or __init__.py.
```

### 2. Generate Release Notes

```bash
# Review changes from the previous tag to HEAD.
git log vPREV_TAG..HEAD --oneline
git diff vPREV_TAG..HEAD --stat
```

Release notes must include:

- **Complete feature list**: List all implemented features for the first official release.
- **Incremental changes**: Identify changes since the previous release.
- **Contributors**
- **Merged PRs**
- **Known limitations**
- **Upgrade guide**

### 3. Update Documentation

Update the following before every release:

| Documentation | Required updates |
|---------------|------------------|
| README.md / README.zh.md | Feature checkboxes and new feature sections |
| docs/guide/ | New feature guides and updates to existing guides |
| docs/api/ | New interfaces and updated parameters |
| docs/faq.md | New frequently asked questions |
| Release Notes | Version history |

English is the default language for documents without a language suffix. Keep Chinese translations in sibling `.zh.md` files and update both versions together.

### 4. Create a Tag

```bash
git tag -a vX.Y.Z -m "HyperParallel vX.Y.Z release"
git push upstream vX.Y.Z
```

### 5. Build the Wheel

Start from a clean checkout of the selected commit or release tag. Use a separate
[build environment](dev_environment.md) for each supported Python and Linux architecture combination.
Current targets cover CPython 3.10, 3.11 and 3.12 on aarch64 and x86_64.

```bash
source /usr/local/Ascend/cann/set_env.sh
bash build.sh
```

On these architectures the script uses uv to run auditwheel and patchelf in an isolated environment.
It compiles the native extension once and places only the resulting `manylinux_2_34` wheel in `dist/`.
If the binaries require newer symbols, rebuild on the target baseline. Each build clears previous
HyperParallel wheels and their checksums from this directory.

Archive each wheel with a matching `.sha256` file. For manual archives, run this in each build environment.

```bash
(cd dist && for whl in hyper_parallel-*.whl; do sha256sum "$whl" > "$whl.sha256"; done)
```

The build does not upload files. Release acceptance includes testing on the target glibc baseline,
the full test suite and human review.

### 6. Select and approve PyPI wheels

A clean build records the full
commit in `hyper_parallel/.commit_id` and pins the description's repository links to it.
Archive each wheel and its matching checksum together under `unified/aarch64/` or
`unified/x86_64/` in the same commit-specific build. The build does not transfer files.

#### One-time configuration

1. Protect the workflow and helper on `master`. Set up the [GitHub environment](https://docs.github.com/en/actions/how-tos/deploy/configure-and-manage-deployments/manage-environments) `pypi` with a required release reviewer, deployments from `master` only and administrator bypass disabled.
2. In the [PyPI publishing settings](https://pypi.org/manage/project/hyper-parallel/settings/publishing/), register the GitHub Trusted Publisher for `mindspore-ai/hyper-parallel`, workflow `publish-pypi.yml`, environment `pypi`. No PyPI token is needed.

#### Manual release

In the official repository, select **Actions → Publish selected wheels to PyPI → Run workflow** on
`master`. Pushes, tags and merges do not start this workflow. Leave `dry_run` checked for a preview.

| Input | Value |
| --- | --- |
| `source_ref` | Full 40-character commit or tag `vVERSION`. The resolved commit must match the build directory and packaged revision. |
| `version` | New public version from the wheels, without the `v` prefix. |
| `build_url` | Copy the full URL of the selected build’s `unified/` directory from the [build archive](https://repo.mindspore.cn/mindspore/hyper-parallel/version/). Its relative path is `YYYYMM/YYYYMMDD/<build>_<commit>_newest/unified/`. The `_newest` suffix is optional. |
| `wheels` | Exact filenames separated by spaces or commas, without directories or wildcards. Include every wheel intended for this version. |

For example, replace `VERSION` in the following pair with the actual version.

```text
hyper_parallel-VERSION-cp311-cp311-manylinux_2_34_aarch64.whl, hyper_parallel-VERSION-cp311-cp311-manylinux_2_34_x86_64.whl
```

1. Check the preview and platform test results. The workflow checks each selected wheel and its `.sha256` without rebuilding or modifying it.
2. Start a new run, clear `dry_run` and compare **that run's** commit, filenames and SHA-256 values with the trusted build record before approving the `pypi` deployment. A preview cannot publish. Reruns cannot publish either.
3. Check the **verify** job for the exact published file set, digests, publisher, signatures and offline target installs. A [publish attestation](https://docs.pypi.org/attestations/producing-attestations/) identifies the publishing workflow. Keep the build record to trace the source commit.

Existing versions are blocked. If an upload is interrupted, inspect PyPI before taking further action.
A failed verification does not roll back published files.

### 7. Validate After Release

Run each component's declared artifact, import, and system-test checks. Activate required SDK and artifact environments before starting tests.

- [ ] English and Chinese README sections match, and code examples run.
- [ ] Installation instructions reproduce in a clean environment, and feature examples match examples/.
- [ ] API signatures match source code, and parameter descriptions match types.
- [ ] Release note categories are accurate and the contributor list is complete.
- [ ] All documentation passes Markdown lint.
- [ ] Cross-references work and terminology is consistent.
- [ ] Component validation through wheel/PYTHONPATH and clean-venv smoke tests pass.
- [ ] Missing dependency, inactive environment, and ABI error diagnostics satisfy each selected component's contract.
- [ ] The target glibc baseline check passes.

## Version History

| Version | Date | Description |
|---------|------|-------------|
| v0.2.0 | — | Previous release |
| v1.0.0 | 2026-06-30 | First official release with full feature coverage |
