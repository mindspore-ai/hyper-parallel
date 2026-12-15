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
"""Check an explicitly enabled Agent and provision an approved standalone binary offline."""

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile


def private_bin():
    return Path.home() / ".hyperinsight-agent" / "codex"


def resolve_codex():
    """Locate an executable on PATH or in the private installation."""
    binary = shutil.which("codex")
    if binary and os.path.isabs(binary):
        return binary
    target = private_bin()
    if target.exists() and not target.is_symlink() and not target.parent.is_symlink():
        directory, info = target.parent.stat(), target.stat()
        if (
            directory.st_uid == info.st_uid == os.getuid()
            and not directory.st_mode & 0o077
            and target.is_file()
            and not info.st_mode & 0o077
            and os.access(target, os.X_OK)
        ):
            return str(target)
    return None


def compatible(binary):
    """Check that the client supports the restricted execution flags."""
    try:
        result = subprocess.run(
            [str(binary), "exec", "--help"],
            check=False,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            cwd="/",
            timeout=10,
            env={"PATH": os.environ.get("PATH", "")},
        )
        return not result.returncode and all(
            option in result.stdout
            for option in (
                b"--json",
                b"--sandbox",
                b"--ignore-user-config",
                b"--ignore-rules",
                b"--skip-git-repo-check",
                b"resume",
            )
        )
    except (OSError, subprocess.TimeoutExpired):
        return False


def preflight(web=True):
    """List prerequisites missing from the selected environment."""
    errors = []
    if not sys.platform.startswith("linux") or sys.version_info < (3, 10):
        return ["在线分析要求 Linux 及 Python 3.10 以上"]
    for module in ("aiohttp", "cryptography") if web else ("aiohttp",):
        if importlib.util.find_spec(module) is None:
            errors.append("缺少依赖：" + module + "，请按授权环境准备 requirements-web.txt 中的依赖")
    binary = resolve_codex()
    if not binary:
        errors.append("未找到 Codex CLI。请先取得安装许可，再用 agent_setup.py 安装获准的本地独立程序。")
    elif not compatible(binary):
        errors.append("Codex CLI 不支持所需的会话或隔离参数，请核对当前版本。")
    return errors


def install(source, expected, consent):
    """Verify and install the approved binary without overwriting an existing client."""
    if not consent or not re.fullmatch("[a-fA-F0-9]{64}", expected or ""):
        raise ValueError("需要单独确认安装及获准的 SHA-256")
    if not sys.platform.startswith("linux") or source.is_symlink() or not source.is_file():
        raise ValueError("仅支持 Linux 上获准的本地普通文件")
    if resolve_codex():
        raise ValueError("已存在 Codex CLI，不自动覆盖")
    target = private_bin()
    target.parent.mkdir(mode=0o700, exist_ok=True)
    info = target.parent.lstat()
    if target.parent.is_symlink() or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise ValueError("安装目录必须由当前账号独占")
    with tempfile.TemporaryDirectory(dir=target.parent) as directory:
        staged = Path(directory) / "codex"
        digest = hashlib.sha256()
        with source.open("rb") as stream, staged.open("xb") as output:
            while chunk := stream.read(1024 * 1024):
                digest.update(chunk)
                output.write(chunk)
        if digest.hexdigest() != expected.lower():
            raise ValueError("安装源摘要不一致，已停止")
        staged.chmod(0o700)
        if not compatible(staged):
            raise ValueError("本地程序未通过兼容性检查，未安装")
        os.link(staged, target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--install-from", type=Path)
    parser.add_argument("--sha256")
    parser.add_argument("--confirm-install", action="store_true")
    args = parser.parse_args()
    if not args.install_from and (args.sha256 or args.confirm_install):
        parser.error("请指定已授权的本地独立程序 --install-from")
    try:
        if args.install_from:
            install(args.install_from, args.sha256, args.confirm_install)
        errors = preflight()
    except ValueError as error:
        errors = [str(error)]
    except OSError:
        errors = ["请检查本地程序、私有目录和文件权限，不会覆盖已有安装"]
    print(json.dumps({"ready": not errors, "errors": errors}, ensure_ascii=False))
    return 2 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
