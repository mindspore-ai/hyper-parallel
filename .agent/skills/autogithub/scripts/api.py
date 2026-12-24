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
"""Token management and GitHub HTTP API operations for AutoGitHub."""

import json
import os
import subprocess
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

from models import AutoGitHubError, GITHUB_API_BASE


# ============================================================================
# Token Management
# ============================================================================

def get_token() -> Optional[str]:
    """Use a process token or the active github.com account in GitHub CLI."""
    token = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN")
    if token:
        return token.strip()
    try:
        proc = subprocess.run(
            ["gh", "auth", "token", "--hostname", "github.com"],
            capture_output=True, text=True, timeout=10, check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return proc.stdout.strip() if proc.returncode == 0 else None


# ============================================================================
# GitHub API
# ============================================================================

def api_request(method: str, endpoint: str, token: str,
                data: Optional[Dict] = None) -> Tuple[int, Any]:
    """Send an HTTP request to the GitHub API.

    Args:
        method: HTTP method (GET, POST, PATCH, etc.).
        endpoint: API endpoint path (appended to GITHUB_API_BASE).
        token: Bearer token for authorization.
        data: Optional JSON-serializable request body.

    Returns:
        Tuple of (HTTP status code, parsed JSON response).
    """
    url = f"{GITHUB_API_BASE}{endpoint}"
    headers = {
        "Accept": "application/vnd.github+json",
        "Content-Type": "application/json",
        "Authorization": f"Bearer {token}",
    }
    body = json.dumps(data).encode("utf-8") if data else None
    req = urllib.request.Request(url, data=body, headers=headers, method=method)

    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.loads(e.read().decode("utf-8"))
        except Exception:  # pylint: disable=broad-except
            return e.code, {"error": str(e)}
    except Exception as e:  # pylint: disable=broad-except
        return 0, {"error": str(e)}


def get_pr_info(owner: str, repo: str, pr_number: int,
                token: str) -> Tuple[int, Any]:
    """Get PR information from GitHub.

    Args:
        owner: Repository owner.
        repo: Repository name.
        pr_number: Pull request number.
        token: API token.

    Returns:
        Tuple of (status_code, response_data).
    """
    return api_request("GET", f"/repos/{owner}/{repo}/pulls/{pr_number}", token)


def add_reviewers(owner: str, repo: str, pr_number: int, token: str,
                  reviewers: List[str]) -> Tuple[int, Any]:
    """Add reviewers to a PR.

    Args:
        owner: Repository owner.
        repo: Repository name.
        pr_number: Pull request number.
        token: API token.
        reviewers: List of reviewer login names.

    Returns:
        Tuple of (status_code, response_data).
    """
    data = {"reviewers": reviewers}
    return api_request(
        "POST",
        f"/repos/{owner}/{repo}/pulls/{pr_number}/requested_reviewers",
        token, data
    )


def get_pr_status_display(owner: str, repo: str, pr_number: int,
                          token: str) -> str:
    """Get a formatted display of PR status.

    Args:
        owner: Repository owner.
        repo: Repository name.
        pr_number: Pull request number.
        token: API token.

    Returns:
        Formatted status string for display.
    """
    status_code, pr_data = get_pr_info(owner, repo, pr_number, token)
    if status_code != 200:
        raise AutoGitHubError(f"Cannot get PR #{pr_number} (HTTP {status_code}): {pr_data}")

    title = pr_data.get("title", "N/A")
    state = pr_data.get("state", "unknown")
    merged = pr_data.get("merged", False)
    draft = pr_data.get("draft", False)
    created = pr_data.get("created_at", "")[:10]
    updated = pr_data.get("updated_at", "")[:10]

    head_info = pr_data.get("head", {})
    base_info = pr_data.get("base", {})
    head_ref = head_info.get("ref", "?")
    base_ref = base_info.get("ref", "?")

    user = pr_data.get("user", {})
    author = user.get("login", "unknown")

    additions = pr_data["additions"]
    deletions = pr_data["deletions"]
    changed_files = pr_data["changed_files"]
    commits = pr_data["commits"]

    if merged:
        status_icon = "Merged"
    elif state == "closed":
        status_icon = "Closed"
    elif draft:
        status_icon = "Draft"
    else:
        status_icon = "Open"

    reviewers_data = pr_data.get("requested_reviewers", [])
    reviewer_names = [r.get("login", "?") for r in reviewers_data]

    output = f"""
PR #{pr_number}: {title[:50]}

Status: {status_icon}
Author: {author}
Branch: {head_ref} -> {base_ref} ({head_info.get("sha", "unknown")})
Created: {created}  Updated: {updated}

Stats: +{additions} -{deletions} | {changed_files} files | {commits} commits
"""
    if reviewer_names:
        output += f"Reviewers: {', '.join(reviewer_names)}\n"

    output += f"\nhttps://github.com/{owner}/{repo}/pull/{pr_number}\n"
    return output


def create_pr(owner: str, repo: str, token: str, title: str, body: str,
              head: str, base: str, fork_repo: str) -> Tuple[int, Any]:
    """Create a PR on GitHub.

    Args:
        owner: Upstream repository owner.
        repo: Upstream repository name.
        token: API token.
        title: PR title.
        body: PR description body.
        head: Head branch reference (e.g. 'fork_owner:branch').
        base: Target branch name.
        fork_repo: Fork repository name.

    Returns:
        Tuple of (status_code, response_data).
    """
    data = {
        "title": title,
        "body": body,
        "head": head,
        "base": base,
    }
    if head.partition(":")[0].casefold() == owner.casefold():
        data["head_repo"] = fork_repo
    return api_request("POST", f"/repos/{owner}/{repo}/pulls", token, data)


def update_pr_description(owner: str, repo: str, pr_number: int, token: str,
                          title: str, body: str) -> Tuple[int, Any]:
    """Update a PR title and description.

    Args:
        owner: Repository owner.
        repo: Repository name.
        pr_number: Pull request number.
        token: API token.
        title: New PR title.
        body: New PR description body.

    Returns:
        Tuple of (status_code, response_data).
    """
    data = {"title": title, "body": body}
    return api_request("PATCH", f"/repos/{owner}/{repo}/pulls/{pr_number}", token, data)
