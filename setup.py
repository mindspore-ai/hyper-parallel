# Copyright 2025-2026 Huawei Technologies Co., Ltd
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
"""setup package."""
import sys
import logging
import os
import shutil
import stat
import platform
import re
import subprocess
from importlib import import_module
from pathlib import Path
from urllib.parse import urlsplit

from setuptools import setup, find_packages, find_namespace_packages, Distribution
from setuptools.command.egg_info import egg_info
from setuptools.command.build_py import build_py
from setuptools.command.install import install

ROOT_DIR = os.path.dirname(__file__)
PYPI_COMMIT = os.environ.get("HYPER_PARALLEL_PYPI_COMMIT")
logger = logging.getLogger(__name__)


def _read_requirements(requirements_path: str) -> list[str]:
    """Read Python requirement lines from a repository-local file."""
    with open(os.path.join(ROOT_DIR, requirements_path), encoding='utf-8') as file:
        return [
            line.strip()
            for line in file
            if line.strip() and not line.strip().startswith("#")
        ]


def get_readme_content(root: Path = Path(ROOT_DIR), revision: str = "master") -> str:
    """Resolve README links for PyPI without modifying the source document.

    Args:
        root: Source tree or unpacked source distribution containing README.md.
        revision: Source commit for PyPI builds, or the default branch for ordinary builds.

    Returns:
        Markdown with repository links and direct image URLs.
    """
    repo = "mindspore-ai/hyper-parallel"
    readme = (root / "README.md").read_text(encoding="utf-8")
    # A reference definition can point to either a document or a raw image.
    image_labels = {
        (label or alt).casefold()
        for alt, label in re.findall(r"!\[([^\]\n]*)\](?!\()(?:\[([^\]\n]*)\])?", readme)
    }

    def absolute_url(target: str, *, image: bool) -> str:
        parsed = urlsplit(target)
        if parsed.scheme or not parsed.path or target.startswith("/"):
            return target
        relative = target.removeprefix("./")
        if image:
            return f"https://raw.githubusercontent.com/{repo}/{revision}/{relative}"
        view = "tree" if (root / parsed.path).is_dir() else "blob"
        return f"https://github.com/{repo}/{view}/{revision}/{relative}"

    def resolve(match: re.Match[str]) -> str:
        if match["srcset"]:
            # Preserve the descriptors and spacing between image candidates.
            return match["srcset"] + re.sub(
                r"(^\s*|,\s*)(\S+?)(?=,\s|\s|$)",
                lambda item: item[1] + absolute_url(item[2], image=True),
                match["candidates"],
            )
        if not match["target"]:
            return match.group()
        prefix = match["prefix"]
        label = match["label"]
        image = label.casefold() in image_labels if label else prefix.startswith(("!", "src"))
        return prefix + absolute_url(match["target"], image=image)

    # Match code first so examples are copied verbatim.
    links = (
        r"^ {0,3}(?P<fence>```|~~~)[\s\S]*?^ {0,3}(?P=fence)[ \t]*$|`[^`\n]*`"
        r"""|(?P<srcset>\bsrcset\s*=\s*["'])(?P<candidates>[^"']*)"""
        r"""|(?P<prefix>!\[[^\]\n]*\]\(|\]\(|\b(?:href|src)\s*=\s*["']"""
        r"|^ {0,3}\[(?P<label>[^\]\n]+)\]:[ \t]+)"
        r"""(?P<target>[^"'\s)]+)"""
    )
    return re.sub(links, resolve, readme, flags=re.MULTILINE)


def get_platform() -> str:
    """
    Get platform name.

    Returns:
        str, platform name in lowercase.
    """
    return f"{platform.system().strip().lower()}_{platform.machine().strip().lower()}"


def get_install_requires() -> list[str]:
    """
    Get install requirements.

    Returns:
        list, list of dependent packages.
    """
    return _read_requirements('requirements.txt')


def update_permissions(path: str) -> None:
    """
    Update permissions.

    Args:
        path (str): Target directory path.
    """
    for dirpath, dirnames, filenames in os.walk(path):
        for dirname in dirnames:
            dir_fullpath = os.path.join(dirpath, dirname)
            os.chmod(dir_fullpath, stat.S_IREAD | stat.S_IEXEC | stat.S_IWRITE)
        for filename in filenames:
            file_fullpath = os.path.join(dirpath, filename)
            os.chmod(file_fullpath, stat.S_IREAD | stat.S_IWRITE)


def write_commit_id(target_lib_dir: str) -> None:
    """Write repository revision information into the wheel build tree.

    Args:
        target_lib_dir: Built ``hyper_parallel`` package directory.
    """
    commit_id_path = os.path.join(target_lib_dir, '.commit_id')
    try:
        branch = subprocess.run(
            ['git', 'rev-parse', '--abbrev-ref', 'HEAD'],
            cwd=ROOT_DIR,
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        commit = PYPI_COMMIT or subprocess.run(
            ['git', 'rev-parse', '--short', 'HEAD'],
            cwd=ROOT_DIR,
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        content = branch + commit.strip() + "\n"
    except (FileNotFoundError, subprocess.CalledProcessError) as exc:
        logger.warning('Cannot get Git revision information: %s', exc)
        content = 'git is not available while building.\n'
    with open(commit_id_path, 'w', encoding='utf-8') as commit_id_file:
        commit_id_file.write(content)


class EggInfo(egg_info):
    """Egg info."""

    def run(self) -> None:
        """Regenerate package metadata and normalize its permissions."""
        # Isolated metadata builds can run while pip still reads the checkout's metadata.
        super().run()
        update_permissions(self.egg_info)


class BuildPy(build_py):
    """Build py files."""

    def run(self) -> None:
        """Build Python sources and copy explicitly staged native components."""
        if self.editable_mode:
            return
        shutil.rmtree(self.build_lib, ignore_errors=True)
        super().run()
        target_lib_dir = os.path.join(self.build_lib, 'hyper_parallel')
        native_payload = os.environ.get("HYPER_PARALLEL_NATIVE_OUTPUT_ROOT", "").strip()
        if native_payload:
            if not os.path.isdir(native_payload):
                logger.warning(
                    "[HP-NATIVE-PAYLOAD-MISSING] wheel will contain only successfully built Python sources: %s",
                    native_payload,
                )
            else:
                shutil.copytree(
                    os.path.join(native_payload, "data", "offline"),
                    os.path.join(target_lib_dir, "data", "offline"),
                    dirs_exist_ok=True,
                )
                ascendc = os.path.join(native_payload, "ops", "ascendc")
                if os.path.isdir(ascendc):
                    shutil.copytree(ascendc, os.path.join(target_lib_dir, "ops", "ascendc"), dirs_exist_ok=True)
                logger.info("Copied optional native payload from %s", native_payload)
        else:
            logger.info("No native payload selected; assembling a core-only wheel.")
        write_commit_id(target_lib_dir)
        update_permissions(target_lib_dir)


class Install(install):
    """Install."""

    def run(self) -> None:
        """Install the package and normalize installed-file permissions."""
        super().run()
        if sys.argv[-1] == 'install':
            pip = import_module('pip')
            hyper_parallel_dir = os.path.join(
                os.path.dirname(pip.__path__[0]), 'hyper_parallel')
            update_permissions(hyper_parallel_dir)


class BinaryDistribution(Distribution):
    """Force wheel to be tagged as a binary distribution.

    The package ships pre-compiled .so files prepared by component build entries
    and merged from their payloads. Without this hint setuptools/wheel would label
    the wheel as pure-python (py3-none-any), which lets pip install it under
    incompatible Python versions or CPU architectures and triggers
    'Python version mismatch' at import time.
    """

    def has_ext_modules(self) -> bool:
        """Return True so wheel is tagged for a specific cpython + platform."""
        return True


if __name__ == '__main__':
    _cmdclass = {
        'egg_info': EggInfo,
        'build_py': BuildPy,
        'install': Install,
    }
    setup(
        name='hyper-parallel',
        version='1.2.0',
        author=(
            'The HyperParallel team with the help of all our contributors '
            '(https://github.com/mindspore-ai/hyper-parallel/graphs/contributors)'
        ),
        url='https://github.com/mindspore-ai/hyper-parallel',
        download_url='https://github.com/mindspore-ai/hyper-parallel/releases',
        project_urls={
            'Sources': 'https://github.com/mindspore-ai/hyper-parallel',
            'Issue Tracker': 'https://github.com/mindspore-ai/hyper-parallel/issues',
        },
        description='A SuperPod-Affinity Training Acceleration Framework.',
        long_description=get_readme_content(revision=PYPI_COMMIT or "master"),
        long_description_content_type="text/markdown",
        test_suite="tests",
        packages=find_packages(exclude=["*tests*"]) + find_namespace_packages(
            include=["examples.torch.module_family", "examples.torch.module_family.*", "examples.predict"],
        ),
        platforms=[get_platform()],
        include_package_data=True,
        package_data={
            'hyper_parallel.components.ops': ['py.typed'],
            'hyper_parallel.ops.ascendc': [
                '*/op_host/*.cpp', '*/op_kernel/*.asc', '*/*.h', '*/patches/*.patch', '*/cann.lock.json',
            ],
            'hyper_parallel.core.shard.ops': ['yaml/*.yaml'],
            'hyper_parallel.components.functional._triton.gated_delta_net': ['GDN_LICENSE'],
            'hyper_parallel.components.functional._triton.kimi_delta_attention': ['KDA_README.md'],
            # Model adapter recipes + committed codegen reference bundles.
            'hyper_parallel.models.qwen3_moe': [
                'recipes/*.yaml', 'generated/*.json', 'generated/*.diff',
            ],
            'hyper_parallel.tools.dryrun': ['README.md'],
            'hyper_parallel.tools.dryrun.examples': ['*.yaml'],
            'hyper_parallel.auto_parallel': ['op_profiles/*.yaml', 'op_records.yaml'],
            'hyper_parallel.models.deepseek_v3': ['recipe/*.yaml', 'recipe/*.sh'],
            'hyper_parallel.auto_parallel.sapp_nd.memory_estimation': [
                'configs_eval/default.yaml',
            ],
            'hyper_parallel.auto_parallel.sapp_nd.nd.common.framework_parsers': [
                'mapping.yaml',
            ],
        },
        cmdclass=_cmdclass,
        distclass=BinaryDistribution,
        python_requires='>=3.10,<3.13',
        install_requires=get_install_requires(),
        classifiers=[
            'Development Status :: 4 - Beta',
            'Environment :: Console',
            'Environment :: Web Environment',
            'Intended Audience :: Science/Research',
            'Intended Audience :: Developers',
            'License :: OSI Approved :: Apache Software License',
            'Programming Language :: Python :: 3 :: Only',
            'Programming Language :: Python :: 3.10',
            'Programming Language :: Python :: 3.11',
            'Programming Language :: Python :: 3.12',
            'Topic :: Scientific/Engineering',
            'Topic :: Scientific/Engineering :: Artificial Intelligence',
            'Topic :: Software Development',
            'Topic :: Software Development :: Libraries',
            'Topic :: Software Development :: Libraries :: Python Modules',
        ],
        license='Apache 2.0',
        keywords='hyper_parallel',
    )
