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

```bash
# Select the CANN environment.
source /usr/local/Ascend/cann/set_env.sh
# The default Linux build writes a linux_<arch> wheel to dist/.
bash build.sh
```

For PyPI, check out the selected release commit and use a separate build environment for each
CPython version (3.10, 3.11, 3.12) and Linux architecture (x86_64, aarch64). Build against the
glibc 2.34 baseline with the [usual build prerequisites](dev_environment.md) and the extra tools below.

```bash
python -m pip install auditwheel patchelf twine
bash build.sh --pypi
(cd build/pypi && sha256sum -c *.whl.sha256)
```

This mode runs the same native and wheel builds, then uses `auditwheel repair` to produce
the `manylinux_2_34` wheel. If the binaries require newer symbols, rebuild on the target baseline.
After `auditwheel show` and `twine check --strict` pass, collect the wheel and its matching
`.sha256` file from `build/pypi/` before the next `--pypi` build clears them. This mode leaves `dist/` untouched
and does not upload files.

Official release acceptance combines builds against the version's specified glibc baseline, the full test suite, and human review.

### 6. Validate After Release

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
