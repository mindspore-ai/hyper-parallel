#!/usr/bin/env python3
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
"""Command implementations and argparse CLI for AutoGitHub."""

import argparse
import re
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))  # pylint: disable=C9004

from models import AutoGitHubError, EnvConfig  # pylint: disable=wrong-import-position
from git_utils import (  # pylint: disable=wrong-import-position
    FORK_REMOTE, UPSTREAM_REMOTE, run_git, get_remote_url, parse_github_url,
    get_upstream_default_branch, get_current_branch,
    has_uncommitted_changes, has_staged_changes, stage_all_changes,
    is_protected_branch, parse_pr_ref,
    update_copyright_years, detect_base_ref, filter_cosmetic_changes,
    get_unpushed_commits,
)
from api import (  # pylint: disable=wrong-import-position
    api_request, get_token, get_pr_info,
    get_pr_status_display, create_pr, add_reviewers,
    update_pr_description,
)
from pr_content import generate_pr_content, prepare_pr_analysis  # pylint: disable=wrong-import-position
from lint_check import (  # pylint: disable=wrong-import-position
    classify_test_file,
    run_agents_catalog_check,
    run_checks,
    run_pylint_review,
)
from commit_msg_check import validate_commit_message  # pylint: disable=wrong-import-position


# ============================================================================
# Environment check
# ============================================================================

def _require_token() -> str:
    """Use the active github.com credential for GitHub API operations."""
    token = get_token()
    if not token:
        raise AutoGitHubError("Run gh auth login --hostname github.com or set GH_TOKEN or GITHUB_TOKEN.")
    return token


def _verify_fork(token: str, fork: Tuple[str, str], upstream: Tuple[str, str]) -> None:
    """Confirm that GitHub sees the configured repositories as a writable fork pair."""
    status, data = api_request("GET", f"/repos/{fork[0]}/{fork[1]}", token)
    if status != 200:
        raise AutoGitHubError(f"Cannot verify GitHub fork (HTTP {status}): {data}")
    parents = {(data.get(key) or {}).get("full_name", "").casefold() for key in ("parent", "source")}
    if "/".join(upstream).casefold() not in parents or not data.get("permissions", {}).get("push"):
        raise AutoGitHubError(f"Expected {FORK_REMOTE} to be a writable fork of {UPSTREAM_REMOTE}.")


def check_env(require_token: bool = True) -> EnvConfig:
    """Verify the remote pair and, before publication, its GitHub fork relationship.

    Args:
        require_token: Verify GitHub push access for publication.
    """
    if any(name.startswith("-") for name in (FORK_REMOTE, UPSTREAM_REMOTE)):
        raise AutoGitHubError("Invalid Git remote name.")
    fork = parse_github_url(get_remote_url(FORK_REMOTE) or "")
    upstream = parse_github_url(get_remote_url(UPSTREAM_REMOTE) or "")
    if not fork or not upstream or fork == upstream:
        raise AutoGitHubError("Set AUTOGITHUB_FORK_REMOTE and AUTOGITHUB_UPSTREAM_REMOTE to distinct GitHub remotes.")
    urls = run_git("remote", "get-url", "--push", "--all", FORK_REMOTE).stdout.splitlines()
    if len(urls) != 1 or parse_github_url(urls[0]) != fork:
        raise AutoGitHubError("The fork must have one push URL matching its fetch repository.")

    token = _require_token() if require_token else None
    if token:
        _verify_fork(token, fork, upstream)
    default_branch = get_upstream_default_branch()
    if not default_branch:
        raise AutoGitHubError("Cannot determine upstream default branch")
    return EnvConfig(token, *fork, *upstream, default_branch)


def _upstream_pr_number(ref: str) -> int:
    """Reject a link to a different repository before mutating any PR."""
    parsed = parse_pr_ref(ref)
    upstream = parse_github_url(get_remote_url(UPSTREAM_REMOTE) or "")
    if not parsed or not upstream or "/".join(parsed[:2]).casefold() != "/".join(upstream).casefold():
        raise AutoGitHubError(f"Expected a GitHub pull request in {UPSTREAM_REMOTE}.")
    return parsed[2]


# ============================================================================
# Shared helpers
# ============================================================================

REPO_ROOT = Path(__file__).resolve().parents[4]
PRE_COMMIT_CONFIG = REPO_ROOT / ".pre-commit-config.yaml"

def _stage_and_filter_cosmetic(base_ref: Optional[str] = None) -> None:
    """Respect an explicit index or prepare tracked changes when the index is empty.

    Args:
        base_ref: Optional git ref for branch scope filtering.
    """
    if has_staged_changes():
        if run_git("diff", "--quiet", check=False).returncode:
            raise AutoGitHubError(
                "Both staged and unstaged tracked changes exist. Review git diff and "
                "git diff --cached, then stage the intended changes or isolate the other edits."
            )
        return

    stage_all_changes()

    staged_output = run_git("diff", "--cached", "--name-only").stdout.strip()
    if staged_output:
        copyright_updated = update_copyright_years(staged_output.split("\n"))
        if copyright_updated:
            for f in copyright_updated:
                run_git("add", f)
            print(f"Updated copyright years in {len(copyright_updated)} files")

    cosmetic = filter_cosmetic_changes(base_ref)
    if cosmetic:
        print(f"Detected {len(cosmetic)} files with cosmetic-only changes, excluded:")
        for filepath, reason in cosmetic:
            print(f"   - {filepath} ({reason})")
            run_git("reset", "HEAD", "--", filepath, check=False)


def _load_pre_commit_dependency_map() -> Dict[str, str]:
    """Parse .pre-commit-config.yaml and return hook id to dependency mapping."""
    if not PRE_COMMIT_CONFIG.is_file():
        return {}

    dependency_map: Dict[str, str] = {}
    current_hook_id: Optional[str] = None
    in_additional_dependencies = False

    for raw_line in PRE_COMMIT_CONFIG.read_text(encoding="utf-8").splitlines():
        line = raw_line.rstrip()
        hook_match = re.match(r"^\s*-\s+id:\s+(.+?)\s*$", line)
        if hook_match:
            current_hook_id = hook_match.group(1).strip()
            in_additional_dependencies = False
            continue

        if re.match(r"^\s*additional_dependencies:\s*$", line):
            in_additional_dependencies = True
            continue

        if in_additional_dependencies:
            dep_match = re.match(r"^\s*-\s+(.+?)\s*$", line)
            if dep_match and current_hook_id:
                dependency_map[current_hook_id] = dep_match.group(1).strip()
                continue
            if line.strip() and not line.startswith(" " * 10):
                in_additional_dependencies = False

    return dependency_map


def _install_python_dependency(requirement: str) -> None:
    """Install a Python dependency into the current environment."""
    try:
        result = subprocess.run(
            [sys.executable, "-m", "pip", "install", requirement],
            capture_output=False,
            check=False,
        )
    except OSError as exc:
        raise AutoGitHubError(f"Failed to invoke pip for dependency installation: {requirement}") from exc
    if result.returncode != 0:
        raise AutoGitHubError(f"Failed to install Python dependency: {requirement}")


def _install_node_dependency(requirement: str) -> None:
    """Install a Node dependency globally for CLI availability."""
    try:
        result = subprocess.run(
            ["npm", "install", "-g", requirement],
            capture_output=False,
            check=False,
        )
    except OSError as exc:
        raise AutoGitHubError(f"Failed to invoke npm for dependency installation: {requirement}") from exc
    if result.returncode != 0:
        raise AutoGitHubError(f"Failed to install Node dependency: {requirement}")


def _ensure_check_dependencies(files: List[str]) -> None:
    """Install required check dependencies for autogithub check when missing."""
    dependency_map = _load_pre_commit_dependency_map()
    needs_pylint = any(path.endswith(".py") for path in files)
    needs_lizard = any(
        path.endswith((".py", ".c", ".cc", ".cpp", ".h", ".hpp"))
        for path in files
    )
    needs_markdownlint = any(path.endswith(".md") for path in files)

    if needs_pylint and not shutil.which("pylint"):
        requirement = dependency_map.get("pylint", "pylint")
        print(f"Installing missing pylint dependency: {requirement}")
        _install_python_dependency(requirement)

    if needs_lizard and not shutil.which("lizard"):
        requirement = dependency_map.get("lizard", "lizard")
        print(f"Installing missing lizard dependency: {requirement}")
        _install_python_dependency(requirement)

    if needs_markdownlint and not shutil.which("markdownlint-cli2"):
        requirement = dependency_map.get("markdownlint", "markdownlint-cli2")
        print(f"Installing missing markdownlint dependency: {requirement}")
        _install_node_dependency(requirement)


def cmd_pylint_review(base_ref: Optional[str] = None) -> str:
    """Run pylint on changed Python files (for review-PR stage). Returns report.

    Args:
        base_ref: Git ref to diff against (default: detect_base_ref(), e.g. upstream/master).

    Returns:
        Pylint report string.
    """
    ref = base_ref or detect_base_ref() or f"{UPSTREAM_REMOTE}/master"
    diff_out = run_git("diff", "--name-only", f"{ref}...HEAD").stdout.strip()
    files = [f for f in diff_out.split("\n") if f.strip().endswith(".py")]
    if not files:
        return "No Python files changed (pylint-review skipped).\n"
    print(f"Running pylint on {len(files)} changed .py files (base: {ref})...")
    _, report = run_pylint_review(files)
    print(report)
    return report


def cmd_test() -> None:
    """Run test stage: pytest only."""
    print("Running pytest...")
    result = subprocess.run(
        ["pytest", "tests/ut", "-v"],
        capture_output=False,
        timeout=300,
        check=False,
    )
    if result.returncode != 0:
        raise AutoGitHubError("pytest failed")
    print("Test stage passed (pytest).")


# ============================================================================
# Command: commit
# ============================================================================

def _prepare_commit(base_ref: str) -> None:
    """Apply the same staging and catalog checks to commits and PR amendments."""
    _stage_and_filter_cosmetic(base_ref)

    if not has_staged_changes():
        raise AutoGitHubError("No changes to commit after excluding cosmetic changes")

    _warn_if_pre_commit_hook_missing()

    print("Running AGENTS catalog check...")
    catalog_ok, catalog_report = run_agents_catalog_check()
    if catalog_report.strip():
        print(catalog_report.strip())
    if not catalog_ok:
        raise AutoGitHubError("AGENTS catalog check failed")


def cmd_commit(message: Optional[str] = None) -> Dict[str, Any]:
    """Stage, preview commit message, commit, and push.

    Lint runs via the repo's pre-commit git hook (installed by
    ``scripts/pre-commit/install.sh``) — autogithub does not duplicate it.
    AGENTS.md Skills/Agents catalog sync is enforced here (and in
    ``autogithub check``) because it is cheap and catches agent-doc drift.
    UT/ST live in ``autogithub pr``, not here, because commits should be cheap.

    The only interactive step is the commit-message preview (tty) or the
    ``-m`` requirement (non-tty).

    Args:
        message: Commit message. If omitted, the script generates a default
            from the staged diff and runs the content preview gate.

    Returns:
        Dict with keys: sha, message, branch.
    """
    env = check_env()
    branch = get_current_branch()
    if branch in ("HEAD", env.default_branch) or is_protected_branch(branch):
        raise AutoGitHubError("Check out a feature branch before committing and pushing.")

    if not has_uncommitted_changes():
        raise AutoGitHubError("No changes to commit")

    _prepare_commit(f"{UPSTREAM_REMOTE}/{env.default_branch}")

    if not message:
        changed_files = run_git("diff", "--cached", "--name-only").stdout.strip().split("\n")
        if len(changed_files) == 1:
            auto_msg = f"Update {changed_files[0].split('/')[-1]}"
        else:
            auto_msg = f"Update {len(changed_files)} files"
        message = _preview_and_confirm(
            "commit message", auto_msg,
            skip_flag_hint='-m "<approved message>"',
        )

    err = validate_commit_message(message)
    if err:
        raise AutoGitHubError(err)

    run_git("commit", "-m", message)
    sha = run_git("rev-parse", "HEAD").stdout.strip()
    print(f"Created commit: {sha[:8]}")
    print(f"   {message}")

    _push_pr_branch(branch)

    return {
        "sha": sha,
        "message": message,
        "branch": branch
    }


# ============================================================================
# Command: check
# ============================================================================

def cmd_check() -> None:
    """Run lint checks independently (without committing)."""
    # Read the same on-disk content the linters see without changing the caller's index.
    paths = run_git("diff", "--name-only", "-z", "HEAD", "--").stdout
    files = [path for path in paths.split("\0") if path]
    if not files:
        raise AutoGitHubError("No tracked changes to check. Stage new files before checking.")

    _ensure_check_dependencies(files)
    print("Running lint checks...")
    passed, report = run_checks(files)
    print(report)

    if not passed:
        raise AutoGitHubError("Lint checks failed")


# ============================================================================
# Command: pr
# ============================================================================

def _prepare_pr_branch(current_branch: str, base_ref: str,
                       commits: List[str], squash: bool) -> Tuple[str, bool, int]:
    """Decide and prepare the PR branch.

    Args:
        current_branch: Current git branch.
        base_ref: Base ref to compare against.
        commits: List of commit SHAs.
        squash: Whether to squash commits.

    Returns:
        Tuple of (pr_branch, need_new_branch, final_commit_count).
    """
    if is_protected_branch(current_branch):
        print(f"Currently on protected branch '{current_branch}', creating a new PR branch")
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        pr_branch = f"pr/{timestamp}"
        final_commits = _cherry_pick_to_new_branch(
            pr_branch, base_ref, current_branch, commits, squash
        )
        return pr_branch, True, final_commits

    pr_branch = current_branch
    print(f"Using current branch '{pr_branch}' to create PR")
    final_commits = _prepare_existing_branch(base_ref, commits, squash)
    return pr_branch, False, final_commits


def _cherry_pick_to_new_branch(pr_branch: str, base_ref: str,
                               current_branch: str,
                               commits: List[str],
                               squash: bool) -> int:
    """Create a new branch and cherry-pick commits.

    Args:
        pr_branch: New branch name.
        base_ref: Base ref to branch from.
        current_branch: Original branch to return to on failure.
        commits: Commit SHAs to cherry-pick.
        squash: Whether to squash afterwards.

    Returns:
        Final commit count.
    """
    print(f"Creating new branch: {pr_branch}")
    backup = f"backup/{datetime.now():%Y%m%d_%H%M%S_%f}"
    run_git("branch", backup)
    print(f"Backup: {backup}")

    run_git("checkout", "-b", pr_branch, base_ref)

    print(f"Cherry-picking {len(commits)} commits...")
    for sha in commits:
        result = run_git("cherry-pick", sha, check=False)
        if result.returncode != 0:
            run_git("cherry-pick", "--abort", check=False)
            run_git("checkout", current_branch)
            run_git("branch", "-D", pr_branch, check=False)
            raise AutoGitHubError(
                f"Cherry-pick {sha[:8]} failed\n"
                f"Please resolve conflicts manually or develop on a feature branch"
            )
    print("Changes applied")

    return _squash_if_needed(squash, commits, base_ref)


def _prepare_existing_branch(base_ref: str, commits: List[str],
                             squash: bool) -> int:
    """Prepare PR on the existing branch.

    Args:
        base_ref: Base ref to compare against.
        commits: List of commit SHAs.
        squash: Whether to squash commits.

    Returns:
        Final commit count.
    """
    upstream_head = run_git("rev-parse", base_ref).stdout.strip()
    merge_base = run_git("merge-base", "HEAD", base_ref).stdout.strip()

    if upstream_head != merge_base:
        base_name = base_ref.split('/')[-1]
        print(f"Tip: current branch is behind {base_ref}")
        print(f"   Consider running: git rebase {UPSTREAM_REMOTE}/{base_name}")

    return _squash_if_needed(squash, commits, base_ref)


def _squash_if_needed(squash: bool, commits: List[str],
                      base_ref: str, message: Optional[str] = None) -> int:
    """Squash commits if requested.

    Args:
        squash: Whether to squash.
        commits: Commit SHAs.
        base_ref: Upstream ref for finding the merge base.
        message: Optional replacement commit subject.

    Returns:
        Final commit count.
    """
    if not squash or len(commits) <= 1:
        return len(commits)

    print("Squashing commits...")
    backup = f"backup/{datetime.now():%Y%m%d_%H%M%S_%f}"
    run_git("branch", backup)
    print(f"Backup: {backup}")

    msg = message or run_git("log", "-1", "--pretty=format:%s", commits[0]).stdout.strip()
    msg = msg or "Update code"
    err = validate_commit_message(msg)
    if err:
        raise AutoGitHubError(err)
    merge_base = run_git("merge-base", "HEAD", base_ref).stdout.strip()
    run_git("reset", "--soft", merge_base)
    run_git("commit", "-m", msg)
    if run_git("rev-parse", "HEAD^{tree}").stdout != run_git("rev-parse", backup + "^{tree}").stdout:
        raise AutoGitHubError(f"Squash changed the tree. Compare with {backup} before pushing.")
    print("Squashed into a single commit")
    return 1


def _squash_lease(branch: str, commits: List[str], squash: bool) -> Optional[str]:
    """Only replace an already-pushed branch when explicitly squashing its exact tip."""
    if not squash or len(commits) == 1 or is_protected_branch(branch):
        return None
    remote = run_git("ls-remote", "--refs", FORK_REMOTE, f"refs/heads/{branch}").stdout.split()
    if not remote:
        return None
    if remote[0] != run_git("rev-parse", "HEAD").stdout.strip():
        raise AutoGitHubError(f"Review the different remote tip on {FORK_REMOTE}/{branch} before squashing.")
    return remote[0]


def _push_pr_branch(branch: str, expected_sha: Optional[str] = None) -> None:
    """Push a single fork ref. Only explicit history rewrites accept a lease."""
    if branch == "HEAD" or is_protected_branch(branch):
        raise AutoGitHubError("Refusing to push a detached HEAD or protected branch")
    ref = f"refs/heads/{branch}"
    args = [f"--force-with-lease={ref}:{expected_sha}"] if expected_sha else ["-u"]
    run_git("push", *args, FORK_REMOTE, f"HEAD:{ref}")
    print(f"Pushed to {FORK_REMOTE}/{branch}")


_GATE_LABELS = {
    "ut": "UT (pytest, default scope=changed)",
    "st": "ST (pytest tests/torch, default scope=skip)",
}

_GATE_DEFAULTS = {"ut": "changed", "st": "skip"}
_GATE_CHOICES = ("skip", "changed", "full")


def _warn_if_pre_commit_hook_missing() -> None:
    """Print a one-line reminder if the repo's pre-commit hook is not installed.

    Lint (pylint + markdownlint) is the responsibility of the project's
    pre-commit git hook (installed via ``scripts/pre-commit/install.sh``).
    autogithub does not duplicate it — but if the hook is missing the commit
    will go through without lint, so we surface a non-blocking warning.
    """
    hook = Path(run_git("rev-parse", "--git-path", "hooks/pre-commit").stdout.strip())
    installer = REPO_ROOT / "scripts" / "pre-commit" / "install.sh"
    if hook.is_file():
        return
    print()
    print("[WARN] pre-commit hook not installed — this commit will skip lint.")
    if installer.is_file():
        print(f"       Install: bash {installer.relative_to(REPO_ROOT)}")
    print()


def _undecided_pr_gate_keys(ut: Optional[str], st: Optional[str]) -> List[str]:
    """Return gate keys that still need a tty or explicit-flag decision."""
    return [key for key, val in (("ut", ut), ("st", st)) if val is None]


def _raise_pr_gates_non_interactive_error(undecided_keys: List[str]) -> None:
    """Explain ``--ut`` / ``--st`` and raise (non-tty with undecided gates)."""
    lines = [
        "PR quality gates need an explicit choice (non-interactive context).",
        "",
        "AutoGitHub is designed to run inside an AI coding agent.",
        "Ask the user one gate at a time in chat, then re-invoke",
        "autogithub with all flags in a single call.",
        "",
        "Each gate accepts: skip | changed | full",
        "  changed  test files appearing in this PR's diff (fast default)",
        "  full     entire suite (regression coverage)",
        "  skip     do not run",
        "",
        "Undecided gates:",
    ]
    for key in undecided_keys:
        lines.append(f"  --{key} {{skip,changed,full}}    default: {_GATE_DEFAULTS[key]}")
        lines.append(f"      {_GATE_LABELS[key]}")
    lines += ["", "Re-invoke example:", "  autogithub pr --ut changed --st skip"]
    raise AutoGitHubError("\n".join(lines))


def _read_one_pr_gate_from_tty(key: str) -> str:
    """Prompt until the user enters a valid choice for one gate key."""
    default = _GATE_DEFAULTS[key]
    prompt_letters = "/".join(
        letter.upper() if letter == default[0] else letter
        for letter in ("c", "f", "n")
    )
    prompt = f"  {_GATE_LABELS[key]} ? [{prompt_letters}] "
    while True:
        try:
            raw = input(prompt).strip().lower()
        except EOFError as exc:
            raise AutoGitHubError(
                f"EOF reading {key} gate. Pass --{key} {{skip,changed,full}} explicitly."
            ) from exc
        if not raw:
            return default
        if raw in ("c", "changed"):
            return "changed"
        if raw in ("f", "full"):
            return "full"
        if raw in ("n", "no", "skip"):
            return "skip"
        print(f"    invalid '{raw}', expected c / f / n / Enter")


def _collect_pr_gate_choices(ut: Optional[str],
                             st: Optional[str]) -> Tuple[str, str]:
    """Resolve PR-time UT/ST gates to one of ``skip`` | ``changed`` | ``full``.

    Lint is owned by the project's pre-commit git hook (per-commit), not gated
    here. PR-time gates are tri-state:

    * ``skip``    — do not run.
    * ``changed`` — only run test files that appear in this PR's diff (fast
                    default; covers exactly what the PR introduces).
    * ``full``    — run the entire suite (regression coverage).

    Behaviour:
      * Any value explicitly passed (not ``None``) is honored as-is.
      * On tty + missing values: prompt **one gate at a time** (``一步一步``),
        each prompt accepts ``c`` / ``f`` / ``n`` / Enter (default).
      * On non-tty + missing values: raise once listing every undecided gate
        with the explicit flag the AI must pass, so the AI asks the user in
        chat and then re-invokes with all flags in a single call.

    Args:
        ut: Decision for the UT gate (``None`` means undecided).
        st: Decision for the ST gate (``None`` means undecided).

    Returns:
        Tuple ``(ut, st)`` where each value is one of
        ``'skip'`` | ``'changed'`` | ``'full'``.

    Raises:
        AutoGitHubError: On non-tty with undecided gates, or invalid tty input.
    """
    keys = _undecided_pr_gate_keys(ut, st)
    if not keys:
        return ut, st
    if not sys.stdin.isatty():
        _raise_pr_gates_non_interactive_error(keys)
    print()
    print("PR quality gates — answering one at a time")
    print("(Enter for default; c=changed, f=full, n=skip)")
    resolved = {key: _read_one_pr_gate_from_tty(key) for key in keys}
    if ut is None:
        ut = resolved["ut"]
    if st is None:
        st = resolved["st"]
    return ut, st


def _preview_and_confirm(label: str, content: str,
                         skip_flag_hint: str,
                         long_text: bool = False) -> str:
    """Show generated content (commit msg / PR title / PR body) and resolve final value.

    Behaviour:
      * tty: render the content in a bordered block, accept ok/edit/cancel.
      * non-tty: raise AutoGitHubError. AI must generate, get user approval, and
        re-invoke with the explicit flag.

    The script never silently accepts auto-generated content in non-tty contexts
    because the user has not seen it. This is the only way to keep AI honest
    about preview-before-write.

    Args:
        label: Human-readable label (e.g. "commit message", "PR body").
        content: Auto-generated default to preview.
        skip_flag_hint: Flag the caller should pass to bypass the prompt.
        long_text: If True, hint that this is multi-line content.

    Returns:
        The approved content string.

    Raises:
        AutoGitHubError: Non-tty without explicit flag, or user cancels/edits.
    """
    if not sys.stdin.isatty():
        body_kind = "multi-line body" if long_text else "single-line text"
        raise AutoGitHubError(
            f"{label} required (non-interactive context).\n"
            f"\n"
            f"AutoGitHub is designed to run inside an AI coding agent.\n"
            f"Generating a high-quality {label} requires reading the diff\n"
            f"and producing natural-language\n"
            f"content — that is exactly what the LLM in the agent is for.\n"
            f"\n"
            f"Recommended workflow inside an agent:\n"
            f"  1. Read the relevant diff:\n"
            f"       git diff --cached                    (for commit message)\n"
            f"       git diff {UPSTREAM_REMOTE}/master...HEAD      (for PR title/body)\n"
            f"  2. Generate the {body_kind}.\n"
            f"  3. Show it to the user in chat and wait for approval.\n"
            f"  4. Re-invoke autogithub with: {skip_flag_hint}\n"
            f"\n"
            f"Outside an agent (script / CI):\n"
            f"  Prepare the {label} yourself and pass {skip_flag_hint}\n"
            f"  directly. The script then runs without this prompt.\n"
            f"\n"
            f"Why this guard exists: an AI may generate plausible-looking\n"
            f"content and silently pass it. The user must see and approve\n"
            f"every commit message and PR description before it lands."
        )

    print()
    print("=" * 68)
    print(f"Preview {label} (auto-generated):")
    print("-" * 68)
    print(content)
    print("=" * 68)
    print("  [Enter] / y  → use as-is and continue")
    print("  e            → abort; edit in chat with user, then re-invoke")
    print("  c            → cancel")
    try:
        choice = input("> ").strip().lower()
    except EOFError as exc:
        raise AutoGitHubError(
            f"EOF while waiting for {label} confirmation. "
            f"Pass {skip_flag_hint} explicitly."
        ) from exc

    if choice in ("", "y", "yes", "ok"):
        return content
    if choice == "e":
        raise AutoGitHubError(
            f"User requested edit of {label}. "
            f"Revise it together with the user, then re-invoke with {skip_flag_hint}."
        )
    if choice == "c":
        raise AutoGitHubError(f"User cancelled at {label} preview.")
    raise AutoGitHubError(f"Unknown choice '{choice}' (expected y / e / c).")


def _diff_test_files(diff_range: Optional[str], kind: str) -> List[str]:
    """Return changed test files of given ``kind`` (``'ut'`` | ``'st'``).

    Select pytest entry points by suite. Worker modules and deleted files
    are excluded. A worker-only change needs its owning launcher run separately.

    Args:
        diff_range: Git ref range like ``upstream/master...HEAD``. If ``None``,
            scan the working tree (staged + unstaged).
        kind: ``'ut'`` or ``'st'`` — selects which test category to filter.

    Returns:
        Sorted list of repo-relative paths suitable for direct ``pytest`` use.
    """
    names = run_git("diff", "--name-only", "-z", "--diff-filter=ACMR", diff_range or "HEAD", "--").stdout
    return sorted(path for path in names.split("\0") if path.startswith("tests/") and classify_test_file(path) == kind)


def _run_pr_ut_gate(scope: str, diff_range: Optional[str]) -> None:
    """Run UT pytest at the chosen ``scope`` (``'changed'`` | ``'full'``).

    ``scope='skip'`` is handled by the caller (no-op, do not invoke).

    Args:
        scope: ``'changed'`` runs only test files appearing in the PR's diff;
            ``'full'`` runs the entire ``tests/ut`` suite.
        diff_range: Git ref range used for ``'changed'`` scope. ``None`` means
            scan working tree (used by ``pr --to N --amend``).
    """
    if scope == "full":
        targets = ["tests/ut"]
        print("Running UT gate (full): pytest tests/ut")
    else:
        targets = _diff_test_files(diff_range, "ut")
        if not targets:
            print("UT gate (changed): no UT test files in this PR's diff — skipping.")
            return
        print(f"Running UT gate (changed, {len(targets)} files):")
        for path in targets:
            print(f"  {path}")
    result = subprocess.run(
        ["pytest", *targets, "-v"],
        capture_output=False,
        timeout=600,
        check=False,
    )
    if result.returncode != 0:
        raise AutoGitHubError("UT gate failed.")
    print("UT gate passed.")


def _run_pr_st_gate(scope: str, diff_range: Optional[str]) -> None:
    """Run ST pytest at the chosen ``scope`` (``'changed'`` | ``'full'``).

    ``scope='skip'`` is handled by the caller. Failures (missing dirs,
    missing launcher, single-card env, real test failure) surface as
    ``AutoGitHubError`` so the user can re-run with ``--st skip`` instead of
    silently skipping.

    Args:
        scope: ``'changed'`` runs only ST test files in the PR's diff;
            ``'full'`` runs the whole ST suite.
        diff_range: Git ref range used for ``'changed'`` scope. ``None``
            means scan working tree.
    """
    if scope == "full":
        # Distributed ST lives in the per-suite pytest launchers under
        # tests/torch (tests/ut holds the unit tests and is gated separately).
        targets = [d for d in ("tests/torch",)
                   if (REPO_ROOT / d).is_dir()]
        if not targets:
            raise AutoGitHubError(
                "ST gate (full): no ST test directories found "
                "(looked for tests/torch).\n"
                "Re-run with --st skip if this repo has no ST suite."
            )
        print(f"Running ST gate (full) on: {', '.join(targets)}")
    else:
        targets = _diff_test_files(diff_range, "st")
        if not targets:
            print("ST gate (changed): no ST test files in this PR's diff — skipping.")
            return
        print(f"Running ST gate (changed, {len(targets)} files):")
        for path in targets:
            print(f"  {path}")
    result = subprocess.run(
        ["pytest", *targets, "-v"],
        capture_output=False,
        check=False,
    )
    if result.returncode != 0:
        raise AutoGitHubError(
            "ST gate failed. Common causes:\n"
            "  - missing torchrun launcher\n"
            "  - single-card env (ST typically needs multi-card)\n"
            "  - real test failure\n"
            "If the env cannot run ST, re-run with --st skip."
        )
    print("ST gate passed.")


def _cmd_pr_resolve_env_and_refs(
    base: Optional[str], analyze_only: bool,
) -> Tuple[EnvConfig, str, str, str]:
    """Load env config, target base name, ``upstream/<base>`` ref, and current branch."""
    env = check_env(require_token=not analyze_only)
    actual_base = base or env.default_branch
    run_git("check-ref-format", "--branch", actual_base)
    base_ref = f"{UPSTREAM_REMOTE}/{actual_base}"
    current_branch = get_current_branch()
    if not analyze_only and (current_branch == "HEAD" or
                             (current_branch == env.default_branch and not is_protected_branch(current_branch))):
        raise AutoGitHubError("Check out a feature branch before publishing.")
    return env, actual_base, base_ref, current_branch


def _cmd_pr_refresh_remotes(actual_base: str) -> None:
    """Fetch the upstream target before computing its diff."""
    run_git("fetch", UPSTREAM_REMOTE, f"refs/heads/{actual_base}:refs/remotes/{UPSTREAM_REMOTE}/{actual_base}")


def _cmd_pr_run_quality_gates(
    analyze_only: bool,
    ut: Optional[str],
    st: Optional[str],
    diff_range: Optional[str],
) -> None:
    """Run UT/ST gates according to ``analyze_only`` and user choices."""
    if analyze_only:
        return
    ut_decision, st_decision = _collect_pr_gate_choices(ut, st)
    if ut_decision != "skip":
        _run_pr_ut_gate(ut_decision, diff_range)
    if st_decision != "skip":
        _run_pr_st_gate(st_decision, diff_range)


def _cmd_pr_require_unpushed_commits(base_ref: str, actual_base: str) -> List[str]:
    """Return SHAs not yet on upstream; raise if there is nothing to open a PR for."""
    commits = get_unpushed_commits(base_ref)
    if not commits:
        raise AutoGitHubError(
            f"No new commits relative to {UPSTREAM_REMOTE}/{actual_base}\n"
            "Please develop and commit on the current branch first"
        )
    return commits


def _cmd_pr_print_submit_banner(env: EnvConfig, commits: List[str]) -> None:
    """Log how many commits will be submitted to the upstream repo."""
    print(f"Submitting {len(commits)} commits to {env.upstream_owner}/{env.upstream_repo}")
    for i, sha in enumerate(commits, 1):
        msg = run_git("log", "-1", "--pretty=format:%s", sha).stdout.strip()
        print(f"   {i}. {sha[:8]} {msg[:50]}")


def _cmd_pr_invoke_create_pr(
    env: EnvConfig,
    title: str,
    body: str,
    pr_branch: str,
    actual_base: str,
) -> Tuple[int, Any]:
    """Call GitHub API to create the pull request."""
    head = f"{env.origin_owner}:{pr_branch}"
    return create_pr(
        env.upstream_owner, env.upstream_repo, env.token,
        title, body, head, actual_base,
        env.origin_repo,
    )


def _cmd_pr_raise_on_create_failure(status: int, result: Any, env: EnvConfig) -> None:
    """Raise a clear error when PR creation does not return success."""
    if status == 201 and isinstance(result, dict) and result.get("number"):
        return
    if "already exists" in str(result).lower():
        raise AutoGitHubError(
            f"PR creation failed (may already exist): {result}\n"
            f"Please check: https://github.com/{env.upstream_owner}/{env.upstream_repo}/pulls"
        )
    raise AutoGitHubError(f"PR creation failed: {result}")


def _cmd_pr_maybe_add_reviewers(
    env: EnvConfig,
    reviewer: Optional[str],
    result: Any,
) -> None:
    """Assign reviewers when ``--reviewer`` is set and the PR number is known."""
    pr_number = result.get("number")
    if not (reviewer and pr_number):
        return
    reviewer_list = [r.strip() for r in reviewer.split(",")]
    print(f"Adding reviewers: {', '.join(reviewer_list)}")
    status, _ = add_reviewers(env.upstream_owner, env.upstream_repo, pr_number, env.token, reviewer_list)
    if status not in (200, 201):
        print(f"PR #{pr_number} exists, but requesting reviewers failed (HTTP {status}).")


def _cmd_pr_maybe_checkout_original(
    need_new_branch: bool,
    current_branch: str,
) -> None:
    """Return to the user's original branch when autogithub created a throwaway PR branch."""
    if need_new_branch:
        run_git("checkout", current_branch)
        print(f"Switched back to {current_branch}")


def _cmd_pr_success_payload(
    result: Any,
    pr_branch: str,
    final_commits: int,
    env: EnvConfig,
) -> Dict[str, Any]:
    """Build the return dict after a successful ``create_pr`` call."""
    pr_number = result.get("number")
    pr_url = (
        result.get("html_url")
        or f"https://github.com/{env.upstream_owner}/{env.upstream_repo}/pull/{pr_number}"
    )
    return {
        "url": pr_url,
        "branch": pr_branch,
        "commits": final_commits,
        "pr_number": pr_number,
    }


def _review_pr_fields(diff: str, commits: List[str], base_ref: str, title: Optional[str],
                      body: Optional[str], old_title: str = "") -> Tuple[str, str]:
    """Preview missing fields against the upstream template before any write."""
    if title and body:
        return title, body
    auto_title, auto_body = generate_pr_content(diff, commits, base_ref=f"refs/remotes/{base_ref}")
    if old_title and not old_title.startswith("Update") and len(old_title) > len(auto_title):
        auto_title = old_title
    if not title:
        title = _preview_and_confirm(
            "English PR title", auto_title, skip_flag_hint='--title "<approved English title>"',
        )
    if not body:
        body = _preview_and_confirm(
            "English PR description", auto_body,
            skip_flag_hint='--body "<approved English description>"', long_text=True,
        )
    return title, body


def cmd_pr(base: Optional[str] = None, reviewer: Optional[str] = None,
           squash: bool = False, ut: Optional[str] = None,
           st: Optional[str] = None,
           analyze_only: bool = False,
           title: Optional[str] = None,
           body: Optional[str] = None) -> Dict[str, Any]:
    """Create a PR with safe Git workflow.

    Lint is owned by the project's pre-commit git hook (per-commit), not
    re-run here. PR-time gates focus on UT (default scope=changed) and ST
    (default scope=skip). Each accepts ``'skip'`` | ``'changed'`` | ``'full'``.

    Args:
        base: Target branch (defaults to upstream default branch).
        reviewer: Comma-separated reviewer login names.
        squash: Whether to squash all commits.
        ut: UT gate decision. ``None`` = ask on tty, error on non-tty.
        st: ST gate decision. ``None`` = ask on tty, error on non-tty.
        analyze_only: Only output structured analysis data for LLM-based
            description generation.
        title: Explicit PR title (skip auto-generation).
        body: Explicit PR body (skip auto-generation).

    Returns:
        Dict with keys: url, branch, commits, pr_number.
    """
    env, actual_base, base_ref, current_branch = _cmd_pr_resolve_env_and_refs(base, analyze_only)

    if has_uncommitted_changes():
        raise AutoGitHubError(
            "Uncommitted changes detected, please commit first. "
            "Review tracked edits and stage the intended changes before running autogithub commit."
        )

    if not analyze_only:
        print("Updating remote info...")
    _cmd_pr_refresh_remotes(actual_base)

    diff_range = f"{base_ref}...HEAD"
    _cmd_pr_run_quality_gates(analyze_only, ut, st, diff_range)

    commits = _cmd_pr_require_unpushed_commits(base_ref, actual_base)
    diff = run_git("diff", f"{base_ref}...HEAD").stdout

    if analyze_only:
        analysis_json = prepare_pr_analysis(diff, commits)
        return {
            "analysis": analysis_json,
            "base_ref": base_ref,
            "branch": current_branch,
            "commits": [sha[:8] for sha in commits],
        }

    _cmd_pr_print_submit_banner(env, commits)
    if len(commits) > 1 and not squash:
        raise AutoGitHubError("Use --squash to prepare a single commit before opening the PR.")
    title, body = _review_pr_fields(diff, commits, base_ref, title, body)

    expected_sha = _squash_lease(current_branch, commits, squash)
    pr_branch, need_new_branch, final_commits = _prepare_pr_branch(
        current_branch, base_ref, commits, squash
    )
    _push_pr_branch(pr_branch, expected_sha)
    print("Creating PR...")
    status, result = _cmd_pr_invoke_create_pr(env, title, body, pr_branch, actual_base)
    _cmd_pr_raise_on_create_failure(status, result, env)
    if (result["head"]["sha"] != run_git("rev-parse", "HEAD").stdout.strip()
            or result["base"]["ref"] != actual_base):
        raise AutoGitHubError(f"PR #{result['number']} was created with an unexpected head or base. Inspect it.")
    _cmd_pr_maybe_add_reviewers(env, reviewer, result)
    _cmd_pr_maybe_checkout_original(need_new_branch, current_branch)

    return _cmd_pr_success_payload(result, pr_branch, final_commits, env)


# ============================================================================
# Command: pr --to N --amend
# ============================================================================

def _open_fork_pr(env: EnvConfig, number: int, *, require_checkout: bool = False) -> Dict[str, Any]:
    """Check exact repositories and the observed PR head before using its branch."""
    status, data = get_pr_info(env.upstream_owner, env.upstream_repo, number, env.token)
    if status != 200 or data.get("state") != "open":
        raise AutoGitHubError(f"Cannot find open PR #{number} (HTTP {status})")
    head, base = data["head"], data["base"]
    for side, expected in ((head, f"{env.origin_owner}/{env.origin_repo}"),
                           (base, f"{env.upstream_owner}/{env.upstream_repo}")):
        name = (side.get("repo") or {}).get("full_name", "")
        if name.casefold() != expected.casefold():
            raise AutoGitHubError(f"PR #{number} repository mismatch, expected {expected}")
    branch = head["ref"]
    if not branch or is_protected_branch(branch) or branch == env.default_branch:
        raise AutoGitHubError("Expected a feature branch on the fork")
    if require_checkout and (get_current_branch() != branch or
                             run_git("rev-parse", "HEAD").stdout.strip() != head["sha"]):
        raise AutoGitHubError(f"Check out {branch} at the current PR head before rewriting it.")
    _cmd_pr_refresh_remotes(base["ref"])
    run_git("fetch", FORK_REMOTE, f"refs/heads/{branch}")
    if run_git("rev-parse", "FETCH_HEAD").stdout.strip() != head["sha"]:
        raise AutoGitHubError(f"PR #{number} changed during fetch. Review its latest head.")
    return data


def _rebase_branch(target_branch: str) -> None:
    """Rebase the current branch onto upstream/target.

    Args:
        target_branch: Target branch name.
    """
    print(f"Rebasing onto {UPSTREAM_REMOTE}/{target_branch}...")
    result = run_git("rebase", f"{UPSTREAM_REMOTE}/{target_branch}", check=False)
    if result.returncode != 0:
        run_git("rebase", "--abort", check=False)
        raise AutoGitHubError(
            "Rebase failed, please resolve conflicts manually and retry.\n"
            "Or use --no-rebase to skip rebase"
        )
    print("Rebase complete")


def cmd_pr_amend(pr_number: int, no_rebase: bool = False, message: Optional[str] = None,
                 ut: Optional[str] = None, st: Optional[str] = None) -> Dict[str, Any]:
    """Amend a checked-out single-commit PR after testing the local changes.

    Args:
        pr_number: Number in the configured upstream repository.
        no_rebase: Keep the current base when true.
        message: Optional replacement for the existing commit message.
        ut: Unit test scope, prompted when omitted.
        st: System test scope, defaults to skip for updates.

    Returns:
        The updated PR URL, branch and number.
    """
    data = _open_fork_pr(check_env(), pr_number, require_checkout=True)
    if data["commits"] != 1:
        raise AutoGitHubError("Expected exactly one commit. Review and squash the PR before amending.")
    if not has_uncommitted_changes():
        raise AutoGitHubError("No changes to commit")
    if message:
        err = validate_commit_message(message)
        if err:
            raise AutoGitHubError(err)
    branch = data["head"]["ref"]
    target = data["base"]["ref"]
    _cmd_pr_run_quality_gates(False, ut, st or "skip", None)
    _prepare_commit(f"{UPSTREAM_REMOTE}/{target}")
    run_git("branch", f"backup/pr-{pr_number}-{datetime.now():%Y%m%d_%H%M%S_%f}", "HEAD")
    if message:
        run_git("commit", "--amend", "-m", message)
    else:
        run_git("commit", "--amend", "--no-edit")
    if not no_rebase:
        _rebase_branch(target)
    _push_pr_branch(branch, data["head"]["sha"])
    return {"url": data["html_url"], "branch": branch, "pr_number": pr_number}


# ============================================================================
# Command: status
# ============================================================================

def cmd_status(pr_ref: str) -> str:
    """View PR status.

    Args:
        pr_ref: PR reference string (number, URL, or owner/repo#N).

    Returns:
        Formatted status string.
    """
    parsed = parse_pr_ref(pr_ref)
    if not parsed:
        raise AutoGitHubError("Expected a GitHub PR URL, owner/repo#N or an upstream PR number.")
    return get_pr_status_display(*parsed, _require_token())


# ============================================================================
# Command: update
# ============================================================================

def cmd_update(pr_ref: str,
               title: Optional[str] = None,
               body: Optional[str] = None) -> Dict[str, Any]:
    """Regenerate and update a PR description.

    Preview gate: when ``title`` or ``body`` is omitted the auto-generated value
    is gated through :func:`_preview_and_confirm` — tty shows a bordered
    preview with ok/edit/cancel, non-tty raises ``AutoGitHubError`` demanding the
    explicit flag. Same contract as ``commit`` / ``pr``.

    Args:
        pr_ref: PR reference string.
        title: User-approved PR title; if ``None`` the auto-generated value is
            previewed / required.
        body: User-approved PR body; if ``None`` the auto-generated value is
            previewed / required.

    Returns:
        Dict with keys: pr_number, title, url.
    """
    pr_number = _upstream_pr_number(pr_ref)
    env = check_env()
    pr_data = _open_fork_pr(env, pr_number)
    base = f"{UPSTREAM_REMOTE}/{pr_data['base']['ref']}"
    head = pr_data["head"]["sha"]
    diff = run_git("diff", f"{base}...{head}").stdout
    branch_commits = run_git("rev-list", f"{base}..{head}").stdout.splitlines()

    print("Generating PR description...")
    title, body = _review_pr_fields(diff, branch_commits, base, title, body, pr_data.get("title") or "")

    # The synchronization service owns the leading link on paired pull requests.
    first_line = (pr_data.get("body") or "").partition("\n")[0].strip()
    if first_line.startswith("Paired: [") and not body.lstrip().startswith("Paired: ["):
        body = f"{first_line}\n\n{body}"
    print("Updating PR description...")
    status, result = update_pr_description(
        env.upstream_owner, env.upstream_repo, pr_number, env.token, title, body
    )

    if status not in [200, 201]:
        raise AutoGitHubError(f"PR update failed: {result}")

    return {
        "pr_number": pr_number,
        "title": title,
        "url": f"https://github.com/{env.upstream_owner}/{env.upstream_repo}/pull/{pr_number}"
    }


# ============================================================================
# Command: squash
# ============================================================================

def cmd_squash(pr_ref: str, message: Optional[str] = None) -> Dict[str, Any]:
    """Squash multiple commits in a PR into one.

    Args:
        pr_ref: PR reference string.
        message: Optional commit message after squash.

    Returns:
        Dict with keys: pr_number, branch, old_commits, new_commits, sha, url.
    """
    pr_number = _upstream_pr_number(pr_ref)
    if has_uncommitted_changes():
        raise AutoGitHubError("Squash requires a clean worktree and index.")
    env = check_env()
    pr_data = _open_fork_pr(env, pr_number, require_checkout=True)
    old_commits = pr_data["commits"]
    if old_commits <= 1:
        raise AutoGitHubError(f"PR #{pr_number} has only {old_commits} commit(s), squash not needed")

    head = pr_data["head"]
    base = f"{UPSTREAM_REMOTE}/{pr_data['base']['ref']}"
    commits = get_unpushed_commits(base)
    if len(commits) != old_commits:
        raise AutoGitHubError("Local and GitHub commit counts differ. Check the fork and base.")
    _squash_if_needed(True, commits, base, message)
    _push_pr_branch(head["ref"], head["sha"])
    return {
        "pr_number": pr_number, "branch": head["ref"], "old_commits": old_commits,
        "new_commits": 1, "sha": run_git("rev-parse", "HEAD").stdout.strip(),
        "url": pr_data["html_url"],
    }


# ============================================================================
# Help Text
# ============================================================================

HELP_TEXT = """AutoGitHub - Automated Git Workflow for GitHub

Commands:
  commit [-m MSG]                    Commit and push (lint via pre-commit hook)
  check                              Run lint checks (installs pylint/markdownlint if needed)
  test                               Run test stage (pytest tests/ut, full)
  pylint-review [--base REF]         Run pylint on changed .py (review-PR stage)
  pr [--base B] [--reviewer R] [--ut S] [--st S]  Create a PR
                                     UT/ST scope: skip | changed | full
  pr --to N --amend [--no-rebase] [--ut S] [--st S]   Update a single-commit PR
  status N                           View PR status
  update N                           Regenerate PR description
  squash N [-m MSG]                  Squash commits in a PR

Examples:
  autogithub commit -m "feat: add X"
  autogithub pr --reviewer zhangsan
  autogithub pr --to 160 --amend
  autogithub squash 160

Prerequisites:
  gh auth login --hostname github.com  (or GH_TOKEN / GITHUB_TOKEN)
  AUTOGITHUB_FORK_REMOTE=origin and AUTOGITHUB_UPSTREAM_REMOTE=upstream by default

Detailed help: autogithub <command> --help
"""


# ============================================================================
# Main Entry Point
# ============================================================================

def main() -> None:
    """Parse arguments and dispatch to the appropriate command handler."""
    parser = argparse.ArgumentParser(
        description="Automated Git workflow tool for GitHub",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    subparsers = parser.add_subparsers(dest="command", help="commands")

    commit_parser = subparsers.add_parser("commit", help="Auto commit and push")
    commit_parser.add_argument("-m", "--message", type=str, help="commit message")

    subparsers.add_parser(
        "check",
        help="Run lint checks and auto-install missing pylint/markdownlint if configured"
    )
    subparsers.add_parser(
        "test",
        help="Run test stage: pytest only"
    )
    pylint_review_parser = subparsers.add_parser(
        "pylint-review",
        help="Run pylint on changed .py files (for review-PR stage)"
    )
    pylint_review_parser.add_argument(
        "--base",
        type=str,
        default=None,
        help="Base ref to diff against (default: upstream default branch)",
    )

    pr_parser = subparsers.add_parser("pr", help="Create or amend a PR")
    pr_parser.add_argument("--to", type=str, help="Update an existing PR (requires --amend)")
    pr_parser.add_argument("--amend", action="store_true", help="Amend the last commit")
    pr_parser.add_argument("--no-rebase", action="store_true", help="Skip rebase")
    pr_parser.add_argument("--squash", action="store_true", help="Squash all commits into one")
    pr_parser.add_argument("--base", type=str, help="Target branch")
    pr_parser.add_argument("--reviewer", type=str, help="Reviewers (comma-separated)")
    pr_parser.add_argument(
        "--ut", dest="ut", choices=list(_GATE_CHOICES), default=None,
        help="UT gate scope: skip / changed (default) / full "
             "(default: ask on tty, error on non-tty)"
    )
    pr_parser.add_argument(
        "--st", dest="st", choices=list(_GATE_CHOICES), default=None,
        help="ST gate scope: skip (default) / changed / full "
             "(needs multi-card; default: ask on tty, error on non-tty)"
    )
    pr_parser.add_argument(
        "--analyze-only", action="store_true",
        help="Output structured JSON analysis for LLM-based description generation"
    )
    pr_parser.add_argument("--title", type=str, help="English PR title (skip auto-generation)")
    pr_parser.add_argument("--body", type=str, help="English PR description (skip auto-generation)")
    pr_parser.add_argument("-m", "--message", type=str, help="commit message")

    status_parser = subparsers.add_parser("status", help="View PR status")
    status_parser.add_argument("pr_ref", type=str, help="PR number or URL")

    update_parser = subparsers.add_parser("update", help="Regenerate PR description")
    update_parser.add_argument("pr_ref", type=str, help="PR number or URL")
    update_parser.add_argument("--title", type=str, help="English PR title (skip auto-generation)")
    update_parser.add_argument("--body", type=str, help="English PR description (skip auto-generation)")

    squash_parser = subparsers.add_parser("squash", help="Squash commits in a PR")
    squash_parser.add_argument("pr_ref", type=str, help="PR number or URL")
    squash_parser.add_argument("-m", "--message", type=str, help="Commit message after squash")

    args = parser.parse_args()

    if not args.command:
        print(HELP_TEXT)
        sys.exit(0)

    try:
        _dispatch(args)
    except AutoGitHubError as e:
        print(f"Error: {e}")
        sys.exit(1)
    except subprocess.CalledProcessError as e:
        print(f"Git command failed: {' '.join(e.cmd)}")
        if e.stderr:
            print(f"   {e.stderr.strip()}")
        sys.exit(1)


def _dispatch(args: argparse.Namespace) -> None:
    """Dispatch to the corresponding handler based on the command.

    Args:
        args: Parsed argparse namespace.
    """
    if args.command == "check":
        cmd_check()

    elif args.command == "test":
        cmd_test()

    elif args.command == "pylint-review":
        cmd_pylint_review(base_ref=getattr(args, "base", None))
        print()
        print("=" * 60)
        print("Pylint review report above — include in Code Quality section.")
        print("=" * 60)

    elif args.command == "commit":
        result = cmd_commit(args.message)
        print()
        print("=" * 60)
        print("Commit complete!")
        print(f"   SHA: {result['sha'][:8]}")
        print(f"   Branch: {result['branch']}")
        print("=" * 60)

    elif args.command == "pr":
        _dispatch_pr(args)

    elif args.command == "status":
        print(cmd_status(args.pr_ref))

    elif args.command == "update":
        result = cmd_update(args.pr_ref, title=args.title, body=args.body)
        print()
        print("=" * 60)
        print(f"PR #{result['pr_number']} description updated!")
        print(f"   {result['url']}")
        print(f"   Title: {result['title'][:50]}")
        print("=" * 60)

    elif args.command == "squash":
        result = cmd_squash(args.pr_ref, args.message)
        print()
        print("=" * 60)
        print(f"PR #{result['pr_number']} commits squashed!")
        print(f"   {result['url']}")
        print(f"   {result['old_commits']} commits -> 1 commit")
        print(f"   SHA: {result['sha'][:8]}")
        print("=" * 60)


def _dispatch_pr(args: argparse.Namespace) -> None:
    """Handle the pr subcommand.

    Args:
        args: Parsed argparse namespace.
    """
    if bool(args.to) != args.amend:
        raise AutoGitHubError("Use --to N and --amend together to update a single-commit PR.")
    if args.to:
        if args.analyze_only:
            raise AutoGitHubError("--analyze-only cannot be combined with --to")
        result = cmd_pr_amend(_upstream_pr_number(args.to), no_rebase=args.no_rebase,
                              message=args.message, ut=args.ut, st=args.st)
        print()
        print("=" * 60)
        print(f"Amended PR #{result['pr_number']}!")
        print(f"   {result['url']}")
        print(f"   Branch: {result['branch']}")
        print("=" * 60)
    else:
        analyze_only = getattr(args, 'analyze_only', False)
        result = cmd_pr(
            base=args.base,
            reviewer=args.reviewer,
            squash=args.squash,
            ut="skip" if analyze_only else args.ut,
            st="skip" if analyze_only else args.st,
            analyze_only=analyze_only,
            title=getattr(args, 'title', None),
            body=getattr(args, 'body', None),
        )
        if analyze_only:
            print(result["analysis"])
            return
        print()
        print("=" * 60)
        print("PR created successfully!")
        print(f"   {result['url']}")
        print(f"   Branch: {result['branch']}")
        print(f"   Commits: {result['commits']}")
        print("=" * 60)
