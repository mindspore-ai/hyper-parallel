# Copyright 2026 HyperInsight contributors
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
"""Build an architecture-specific offline archive from verified release assets."""

import argparse
from hashlib import file_digest, sha256
import io
import json
from pathlib import Path, PurePosixPath
import shutil
import tarfile
from urllib.parse import urlunsplit
from urllib.request import urlopen
import zipfile


ROOT = Path(__file__).resolve().parents[1]
PYTHON_RELEASE = "20261124"
PYTHON_VERSION = "3.12.16"
PYTHON_BASE = f"https://github.com/astral-sh/python-build-standalone/releases/download/{PYTHON_RELEASE}"
ASSETS = {
    "x86_64": (
        "7e1adaea26c959d13aa1120be1ae62a1ea1bb52adcb382679fffe9217e22adff",
        "3d/43/2d8abf1ff74ed9a0372021e61e9fc660f850e0cde9aced66ca1b97da77b0",
        "c14d568d31a322e8ed7e9735f6e355608a23cc6ff4b5da843515089dae4cbf5f",
    ),
    "aarch64": (
        "518e24b37e356775d82d5609cd9d48e27e211381a39ae416381ba696bf76c25c",
        "6b/20/d0da64fe537fb1aba9c7b09381f8155ce8ddfbd30cff1a5ee47757e0217f",
        "1e592cd601f91424428e7cbce11f7ab0d5430253a81e60f8a69981fb1136c77c",
    ),
}


def digest(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def fetch(cache, name, url, expected):
    """Reuse or download a release asset after verifying its checksum."""
    path = cache / name
    if path.is_file() and digest(path) == expected:
        return path
    print(f"Download {name}", flush=True)
    partial = path.with_name(path.name + ".download")
    with urlopen(url, timeout=60) as response, partial.open("wb") as output:
        shutil.copyfileobj(response, output)
    if digest(partial) != expected:
        raise ValueError(f"SHA-256 mismatch for {name}")
    partial.replace(path)
    return path


def copy_runtime(archive, runtime_root, source):
    """Add the Python runtime to the offline archive."""
    with tarfile.open(source, "r:gz") as runtime:
        for member in runtime:
            relative = PurePosixPath(member.name).relative_to("python")
            member.name = str(runtime_root / relative)
            if member.islnk():
                member.linkname = str(runtime_root / PurePosixPath(member.linkname).relative_to("python"))
            member.pax_headers.pop("path", None)
            member.pax_headers.pop("linkpath", None)
            content = runtime.extractfile(member) if member.isreg() else None
            archive.addfile(member, content)


def copy_wheel(archive, site_packages, wheel):
    with zipfile.ZipFile(wheel) as source:
        for member in source.infolist():
            if member.is_dir():
                continue
            content = source.read(member)
            add_bytes(archive, str(site_packages / member.filename), content)


def add_bytes(archive, name, content, mode=0o644):
    info = tarfile.TarInfo(name)
    info.mode = mode
    info.size = len(content)
    archive.addfile(info, io.BytesIO(content))


def build(arch, output_dir, cache):
    """Assemble a verified archive for one architecture."""
    python_hash, wheel_location, wheel_hash = ASSETS[arch]
    python_name = (
        f"cpython-{PYTHON_VERSION}+{PYTHON_RELEASE}-{arch}-unknown-linux-gnu-install_only_stripped.tar.gz"
    )
    wheel_name = (
        f"ijson-3.6.0-cp312-cp312-manylinux2014_{arch}.manylinux_2_17_{arch}.manylinux_2_28_{arch}.whl"
    )
    cache.mkdir(parents=True, exist_ok=True)
    python = fetch(cache, python_name, f"{PYTHON_BASE}/{python_name.replace('+', '%2B')}", python_hash)
    wheel_url = urlunsplit(
        ("https", "files.pythonhosted.org", f"/packages/{wheel_location}/{wheel_name}", "", "")
    )
    wheel = fetch(cache, wheel_name, wheel_url, wheel_hash)
    manifest = ROOT / "references/source_manifest.json"
    rows = json.loads(manifest.read_text(encoding="utf-8"))["files"]
    output_dir.mkdir(parents=True, exist_ok=True)
    title = f"hyper-insight-linux-{arch}"
    archive_path = output_dir / f"{title}.tar.gz"
    temporary = archive_path.with_name(archive_path.name + ".tmp")
    with tarfile.open(temporary, "w:gz", compresslevel=6) as archive:
        for row in rows:
            relative = row["packaged"]
            path = ROOT / relative
            content = path.read_bytes()
            if sha256(content).hexdigest() != row["sha256"] and not (
                path.suffix in {".py", ".js", ".html", ".txt", ".sh"}
                and sha256(content.replace(b"\r\n", b"\n")).hexdigest() == row["sha256"]
            ):
                raise ValueError(f"Source manifest mismatch for {relative}")
            if relative == "run_linux.sh":
                content = content.replace(b"\r\n", b"\n")
            add_bytes(
                archive, f"{title}/{relative}", content, mode=0o755 if relative == "run_linux.sh" else 0o644
            )
        add_bytes(archive, f"{title}/README.md", (ROOT / "README-linux.md").read_bytes())
        add_bytes(archive, f"{title}/references/source_manifest.json", manifest.read_bytes())
        runtime = PurePosixPath(title) / "runtime"
        copy_runtime(archive, runtime, python)
        copy_wheel(archive, runtime / "lib/python3.12/site-packages", wheel)
    temporary.replace(archive_path)
    print(f"{digest(archive_path)}  {archive_path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", required=True, choices=ASSETS)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--cache-dir", required=True, type=Path)
    args = parser.parse_args()
    build(args.arch, args.output_dir, args.cache_dir)


if __name__ == "__main__":
    main()
