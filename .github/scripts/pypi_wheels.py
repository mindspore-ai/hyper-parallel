# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""Inspect selected build artifacts and verify the published PyPI release."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from email.parser import BytesParser
from pathlib import Path
from urllib.parse import urlsplit
from zipfile import ZipFile

import requests
from packaging.specifiers import SpecifierSet
from packaging.tags import Tag, parse_tag
from packaging.utils import canonicalize_name, parse_wheel_filename
from packaging.version import Version

PROJECT = "hyper-parallel"
REPOSITORY = f"mindspore-ai/{PROJECT}"
BUILD_ROOT = f"https://repo.mindspore.cn/mindspore/{PROJECT}/version/"
PYPI_ORIGIN = "https://pypi.org"
DIST = Path("dist")


def _get(url: str, *, headers: dict | None = None, stream: bool = False) -> requests.Response:
    # Never forward requests to a different origin or silently follow a moving alias.
    response = requests.get(url, headers=headers, timeout=60, allow_redirects=False, stream=stream)
    response.raise_for_status()
    if response.status_code != 200:
        raise ValueError(f"Unexpected HTTP {response.status_code} from {url}")
    return response


def _download(url: str, destination: Path, expected: str) -> None:
    digest = hashlib.sha256()
    with _get(url, stream=True) as response, destination.open("xb") as output:
        for chunk in response.iter_content(1024 * 1024):
            digest.update(chunk)
            output.write(chunk)
    if digest.hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch for {destination.name}")


def _check_build(source: str, version: str, directory: str) -> str:
    """Resolve a lightweight or annotated release tag without checking out its code."""
    if source == f"v{version}":
        ref = f"refs/tags/{source}"
    elif re.fullmatch(r"[0-9a-f]{40}", source):
        ref = source
    else:
        raise ValueError(f"Select a full 40-character commit or the tag v{version}")
    build = r"\d{6}/\d{8}/[a-zA-Z0-9._-]+_([0-9a-f]{40})(?:_newest)?/unified"
    match = re.fullmatch(re.escape(BUILD_ROOT) + build, directory)
    if not match:
        raise ValueError(f"Expected a commit-specific {BUILD_ROOT} build ending in /unified/")
    url = f"https://api.github.com/repos/{REPOSITORY}/commits/{ref}"
    headers = {"Authorization": f"Bearer {os.environ['GH_TOKEN']}"}
    commit = _get(url, headers=headers).json()["sha"]
    if commit != match[1] or (source == ref and commit != source):
        raise ValueError("Build directory does not match the selected commit or release tag")
    return commit


def _check_abis(archive: ZipFile, tags: frozenset[Tag], supported: SpecifierSet, arch: str) -> None:
    """Check CPython compatibility before approving a binary wheel."""
    for tag in tags:
        python = re.fullmatch(r"cp3(\d+)", tag.interpreter)
        if not python or tag.abi != tag.interpreter or f"3.{python[1]}" not in supported:
            raise ValueError(f"Unsupported interpreter or ABI in {archive.filename}")
        suffix = f".cpython-{tag.interpreter[2:]}-{arch}-linux-gnu.so"
        if f"hyper_parallel/data/offline/_indexed_helpers_cpp{suffix}" not in archive.namelist():
            raise ValueError(f"Missing matching indexed dataset extension in {archive.filename}")


def _inspect(wheel: Path, version: str, commit: str) -> bool:
    """Validate the wheel and report whether its platform tags are PyPI candidates."""
    project, release, _, tags = parse_wheel_filename(wheel.name)
    if project != PROJECT or str(release) != version:
        raise ValueError(f"Unexpected project or version in {wheel.name}")
    info = f"{PROJECT.replace('-', '_')}-{version}.dist-info"
    with ZipFile(wheel) as archive:
        metadata = BytesParser().parsebytes(archive.read(f"{info}/METADATA"), headersonly=True)
        if canonicalize_name(metadata["Name"]) != PROJECT or metadata["Version"] != version:
            raise ValueError(f"Incorrect METADATA in {wheel.name}")
        if not metadata["Requires-Python"]:
            raise ValueError(f"Missing Requires-Python in {wheel.name}")
        supported = SpecifierSet(metadata["Requires-Python"])
        headers = BytesParser().parsebytes(archive.read(f"{info}/WHEEL"))
        declared = {tag for value in headers.get_all("Tag", []) for tag in parse_tag(value)}
        if not tags or declared != tags:
            raise ValueError(f"Filename and WHEEL tags disagree in {wheel.name}")
        revision = archive.read("hyper_parallel/.commit_id").decode().splitlines()[-1]
        if not re.fullmatch(r"[0-9a-f]{7,40}", revision) or not commit.startswith(revision):
            raise ValueError(f"Source commit mismatch in {wheel.name}")
        arch = "aarch64" if wheel.name.endswith("_aarch64.whl") else "x86_64"
        _check_abis(archive, tags, supported, arch)
    # Historical builds with short revisions can be inspected, but cannot be approved.
    return revision == commit and all(
        re.fullmatch(rf"manylinux(?:1|2010|2014|_\d+_\d+)_{arch}", tag.platform) for tag in tags
    )


def _select(directory: str, name: str, version: str, commit: str) -> tuple[str, bool]:
    """Fetch one named wheel and its build checksum without listing the directory."""
    match = re.fullmatch(r"[A-Za-z0-9_.+-]+_(aarch64|x86_64)\.whl", name)
    if not match or not name.startswith(PROJECT.replace("-", "_") + "-"):
        raise ValueError("Select exact wheel filenames from this project, without paths or wildcards")
    url = f"{directory}/{match[1]}/{name}"
    checksum, recorded = _get(url + ".sha256").text.split()
    if not re.fullmatch(r"[0-9a-f]{64}", checksum) or recorded != name:
        raise ValueError(f"Invalid build checksum for {name}")
    wheel = DIST / name
    _download(url, wheel, checksum)
    return checksum, _inspect(wheel, version, commit)


def _summary(manifest: dict, blocked: list, issues: list, commit: str) -> None:
    """Show every approved name and digest on the run page before the environment gate."""
    mode = "Publication request" if os.environ["DRY_RUN"] == "false" else "Preview only"
    version = os.environ["VERSION"]
    directory = os.environ["BUILD_URL"].rstrip("/")
    with Path(os.environ["GITHUB_STEP_SUMMARY"]).open("a", encoding="utf-8") as summary:
        print(f"## {PROJECT} {version} · {mode}", file=summary)
        source = f"https://github.com/{REPOSITORY}/commit/{commit}"
        print(f"\n[Source {commit}]({source}) · [Build]({directory}/)", file=summary)
        print(f"\n{len(manifest)} selected wheels\n\nWheel | SHA-256 | Platform\n---|---|---", file=summary)
        for name, digest in manifest.items():
            print(f"`{name}` | `{digest}` | {'Blocked' if name in blocked else 'OK'}", file=summary)
        for issue in issues:
            print(f"\n**Blocked** — {issue}", file=summary)


def _prepare() -> None:
    """Preview the explicit selection. Only an eligible publish request can stage it."""
    version = os.environ["VERSION"]
    source = os.environ["SOURCE_REF"]
    directory = os.environ["BUILD_URL"].rstrip("/")
    names = os.environ["WHEELS"].replace(",", " ").split()
    if not names or len(set(names)) != len(names):
        raise ValueError("Select one or more distinct wheel filenames")
    release = Version(version)
    if str(release) != version or release.local:
        raise ValueError("Use a canonical public version")
    commit = _check_build(source, version, directory)
    DIST.mkdir()
    manifest = {}
    blocked = []
    for name in sorted(names):
        manifest[name], supported = _select(directory, name, version, commit)
        if not supported:
            blocked.append(name)
    subprocess.run([sys.executable, "-m", "twine", "check", "--strict", *map(str, sorted(DIST.iterdir()))], check=True)

    index = requests.get(f"{PYPI_ORIGIN}/pypi/{PROJECT}/{version}/json", timeout=30, allow_redirects=False)
    if index.status_code not in (200, 404):
        raise ValueError(f"Unexpected PyPI response {index.status_code}")
    issues = []
    if index.status_code == 200:
        issues.append("This version already exists on PyPI. Inspect the release before proceeding.")
    if blocked:
        issues.append("Publication requires CPython manylinux wheels with the full source commit.")
    _summary(manifest, blocked, issues, commit)
    if os.environ["DRY_RUN"] == "false":
        if issues:
            raise ValueError(" ".join(issues))
        with Path(os.environ["GITHUB_OUTPUT"]).open("a", encoding="utf-8") as output:
            print(f"manifest={json.dumps(manifest)}", file=output)


def _published_json(url: str, file_count: int = 0) -> dict:
    """Wait for PyPI's read endpoints to reflect a new upload and its attestations."""
    for _ in range(5):
        try:
            record = _get(url).json()
            if not file_count or len(record["urls"]) >= file_count:
                return record
        except requests.HTTPError as error:
            if error.response.status_code != 404:
                raise
        time.sleep(10)
    return _get(url).json()


def _verify_signature(wheel: Path, version: str) -> None:
    provenance = _published_json(f"{PYPI_ORIGIN}/integrity/{PROJECT}/{version}/{wheel.name}/provenance")
    expected = {"kind": "GitHub", "repository": REPOSITORY, "workflow": "publish-pypi.yml", "environment": "pypi"}
    bundles = provenance["attestation_bundles"]
    if not bundles or any(not b["attestations"] or not expected.items() <= b["publisher"].items() for b in bundles):
        raise ValueError(f"Missing proof or unexpected publisher for {wheel.name}")
    proof = wheel.with_suffix(".provenance.json")
    proof.write_text(json.dumps(provenance), encoding="utf-8")
    subprocess.run([
        sys.executable, "-m", "pypi_attestations", "verify", "pypi",
        "--repository", f"https://github.com/{REPOSITORY}", "--provenance-file", str(proof), str(wheel),
    ], check=True)


def _verify() -> None:
    """Compare the public release to the approved bytes and check each wheel without importing it."""
    version = os.environ["VERSION"]
    expected = json.loads(os.environ["MANIFEST"])
    release = _published_json(f"{PYPI_ORIGIN}/pypi/{PROJECT}/{version}/json", len(expected))
    files = {entry["filename"]: entry for entry in release["urls"]}
    if not expected or files.keys() != expected.keys():
        raise ValueError("PyPI file list differs from the approved list")
    DIST.mkdir()
    for name, digest in expected.items():
        entry = files[name]
        if entry["yanked"] or entry["digests"]["sha256"] != digest:
            raise ValueError(f"Unexpected PyPI record for {name}")
        url = urlsplit(entry["url"])
        if url.scheme != "https" or url.netloc != "files.pythonhosted.org" or not url.path:
            raise ValueError(f"Unexpected download location for {name}")
        wheel = DIST / name
        _download(entry["url"], wheel, digest)
        _verify_signature(wheel, version)
        tag = min(parse_wheel_filename(name)[3], key=str)
        with tempfile.TemporaryDirectory() as target:
            subprocess.run([
                sys.executable, "-m", "pip", "install", "--no-deps", "--no-index", "--no-compile",
                "--target", target, "--platform", tag.platform, "--abi", tag.abi,
                "--implementation", "cp", "--python-version", tag.interpreter[2:], str(wheel),
            ], check=True)
    print(f"Verified all {len(files)} files, signatures and offline target installs")


if __name__ == "__main__":
    {"prepare": _prepare, "verify": _verify}[sys.argv[1]]()
