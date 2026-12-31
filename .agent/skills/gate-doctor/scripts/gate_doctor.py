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
"""gate-doctor CLI: diagnose / autofix / retest / check-pr.

Read-only subcommands (diagnose) and write subcommands (retest, check-pr)
operate against the GitHub API; autofix is a driver that emits a JSON plan
the calling LLM consumes to edit files, then delegates the commit step to the
sibling `autogithub` skill.

Environment:
    GH_TOKEN or GITHUB_TOKEN   GitHub credential, defaults to gh auth
    GATE_DOCTOR_REPO   owner/repo used for bare PR numbers
    JENKINS_URL   Optional base URL for explicit --jenkins-job diagnostics

Subcommands:
    diagnose <pr>       Print GitHub checks for the PR head or optional Jenkins diagnostics.
    retest <pr>         Post `/retest` on the PR.
    check-pr <pr>       Post `/check-pr` on the PR.
    autofix <pr>        Drive the diagnose -> propose-plan workflow. The
                        actual file edits, PR amendments and reruns are
                        performed by the caller (the AI agent), since they require
                        code judgement; this command only emits the plan.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field, asdict
from typing import Optional

GITHUB_API = "https://api.github.com"


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------
class GateDoctorError(RuntimeError):
    """User-facing error message; printed and exits 1."""


def _jenkins_base() -> str:
    """Read the configured Jenkins URL, retaining any deployment context path."""
    base = os.environ.get("JENKINS_URL", "").strip().rstrip("/")
    try:
        parsed = urllib.parse.urlsplit(base)
    except ValueError as exc:
        raise GateDoctorError("Set JENKINS_URL to the Jenkins HTTP(S) base URL.") from exc
    if (parsed.scheme not in ("http", "https") or not parsed.hostname
            or parsed.username is not None or parsed.password is not None
            or parsed.query or parsed.fragment):
        raise GateDoctorError("Set JENKINS_URL to the Jenkins HTTP(S) base URL.")
    return base


# ---------------------------------------------------------------------------
# PR ref parsing
# ---------------------------------------------------------------------------
_PR_URL_RE = re.compile(
    r"^https://github\.com/([A-Za-z0-9-]+)/([A-Za-z0-9_.-]+)/pull/([1-9]\d*)/?$"
)


def parse_pr_ref(ref: str) -> tuple[str, str, int]:
    """Parse a PR reference and return (owner, repo, number).

    Accepted forms:
      - ``647`` or ``#647`` -> repository configured by ``GATE_DOCTOR_REPO``
      - ``owner/hyper-parallel#647`` -> explicit owner/repo
      - ``https://github.com/owner/hyper-parallel/pull/647`` -> explicit URL

    Set ``GATE_DOCTOR_REPO=owner/hyper-parallel`` to use bare PR numbers.
    Explicit repository references take precedence over that configuration.

    Args:
        ref: GitHub PR URL, qualified reference or number.
    """
    ref = ref.strip()
    m = _PR_URL_RE.fullmatch(ref) or re.fullmatch(r"([A-Za-z0-9-]+)/([A-Za-z0-9_.-]+)#([1-9]\d*)", ref)
    if m:
        return m.group(1), m.group(2), int(m.group(3))
    if re.fullmatch(r"#?[1-9]\d*", ref):
        configured_repo = os.environ.get("GATE_DOCTOR_REPO", "").strip()
        match = re.fullmatch(r"([A-Za-z0-9-]+)/([A-Za-z0-9_.-]+)", configured_repo)
        if not match:
            raise GateDoctorError("Set GATE_DOCTOR_REPO=owner/repo for bare numbers or use a GitHub PR URL.")
        return match.group(1), match.group(2), int(ref.lstrip("#"))
    raise GateDoctorError(f"Cannot parse PR reference: {ref!r}")


# ---------------------------------------------------------------------------
# GitHub API helpers (no external deps; urllib is enough)
# ---------------------------------------------------------------------------
def _request(method: str, url: str, token: str,
             body: Optional[dict] = None, timeout: int = 20) -> tuple[int, dict | list | str]:
    """Send one HTTP request to the GitHub API and decode the response."""
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
    }
    data = None
    if body is not None:
        data = json.dumps(body).encode()
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, method=method, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            status = resp.status
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", errors="replace")
    except urllib.error.URLError as e:
        raise GateDoctorError(f"Cannot reach {url}: {e.reason}") from e
    try:
        return status, json.loads(raw)
    except json.JSONDecodeError:
        return status, raw


def get_pr_comments(owner: str, repo: str, pr: int, token: str,
                    max_pages: int = 10) -> list[dict]:
    """Collect PR conversation comments up to the page limit, newest first.

    GitHub's `?per_page=100` cap means PRs with >100 comments need pagination;
    we also can't rely on the server's default ordering being chronological, so
    we re-sort by `created_at` descending after collection.

    Args:
        owner: GitHub account or organization.
        repo: Repository name.
        pr: Pull request number.
        token: GitHub credential.
        max_pages: Maximum number of comment pages to request.
    """
    collected: list[dict] = []
    for page in range(1, max_pages + 1):
        status, data = _request(
            "GET",
            f"{GITHUB_API}/repos/{owner}/{repo}/issues/{pr}/comments"
            f"?per_page=100&page={page}",
            token,
        )
        if status != 200:
            raise GateDoctorError(f"comments fetch page {page} failed (HTTP {status}): {data}")
        if not isinstance(data, list) or not data:
            break
        collected.extend(data)
        if len(data) < 100:
            break
    # Newest-first
    collected.sort(key=lambda c: c.get("created_at", ""), reverse=True)
    return collected


def get_pr_labels(owner: str, repo: str, pr: int, token: str) -> list[str]:
    """Return the list of label names currently attached to the PR.

    Used by bypass-build detection to distinguish a real lint-only green
    (label ``ci-pipeline-passed`` present, ~50-90s duration) from a true
    bypass build (no label, ~17s duration, ran nothing).

    Args:
        owner: GitHub account or organization.
        repo: Repository name.
        pr: Pull request number.
        token: GitHub credential.
    """
    status, data = _request(
        "GET",
        f"{GITHUB_API}/repos/{owner}/{repo}/pulls/{pr}",
        token,
    )
    if status != 200 or not isinstance(data, dict):
        return []
    out: list[str] = []
    for lab in (data.get("labels") or []):
        if isinstance(lab, dict):
            name = lab.get("name") or lab.get("title")
            if name:
                out.append(name)
        elif isinstance(lab, str):
            out.append(lab)
    return out


def post_pr_comment(owner: str, repo: str, pr: int, body: str, token: str) -> dict:
    """Post one command to an open pull request, never to a plain issue.

    Args:
        owner: GitHub account or organization.
        repo: Repository name.
        pr: Pull request number.
        body: Authorized conversation command.
        token: GitHub credential.
    """
    _open_pull(owner, repo, pr, token)
    status, data = _request(
        "POST",
        f"{GITHUB_API}/repos/{owner}/{repo}/issues/{pr}/comments",
        token,
        body={"body": body},
    )
    if status not in (200, 201):
        raise GateDoctorError(f"comment POST failed (HTTP {status}): {data}")
    return data if isinstance(data, dict) else {}


# ---------------------------------------------------------------------------
# Comment-stream parsing: locate latest pipeline & its Jenkins URL
# ---------------------------------------------------------------------------
_PIPE_LINK_RE = re.compile(
    r"\((https?://\S+?/job/[^/]+/(\d+)/[^)]*)\)"
)
# micro-compass build result rows look like:
#   `|  | Check_Pylint | **FAILURE** | [3903](https://ci.example.org/job/gate/3903/) |`
# The FAILURE/SUCCESS token is usually wrapped in `**`, sometimes preceded by
# `:x:` on the project summary row (which we filter out by requiring the
# stage column to match `Check_XXX`).
_BUILD_TABLE_RE = re.compile(
    r"\|\s*(Check_[A-Za-z0-9_]+)\s*\|\s*[^|]*?(FAILURE|SUCCESS)[^|]*?\|\s*\[(\d+)\]\(([^)]+)\)\s*\|"
)
_CHECK_PR_FAIL_RE = re.compile(r"当前/check-pr未通过|/check-pr.*未通过")
# Bot emits this when /retest is posted but the PR still lacks pr-check-pass.
# The Jenkins build that follows runs for ~10-20s and exits SUCCESS without
# doing any real work — that's a bypass, not a real green.
_GATE_BYPASS_RE = re.compile(r"门禁触发失败.*pr-check-pass|请通过/check-pr获取pr-check-pass")
# Threshold below which we treat a "SUCCESS" build as a bypass build.
_BYPASS_DURATION_MS = 60_000


@dataclass
class StageStatus:
    name: str
    status: str   # FAILURE / SUCCESS
    pipeline: int
    url: str


@dataclass
class PipelineFailureSummary:
    pipeline_number: Optional[int]
    pipeline_url: Optional[str]
    failed_stages: list[StageStatus] = field(default_factory=list)
    check_pr_failure: Optional[str] = None
    check_pr_failure_ts: Optional[str] = None
    gate_trigger_blocked: Optional[str] = None  # "门禁触发失败 ..." text if present
    latest_comment_id: Optional[int] = None


def _record_build_table(summary: PipelineFailureSummary, body: str,
                        comment_id: Optional[int]) -> bool:
    """Record the first build table encountered in newest-first comments."""
    stages: list[StageStatus] = []
    for match in _BUILD_TABLE_RE.finditer(body):
        name, status, pipe_num, url = match.groups()
        stages.append(StageStatus(name=name, status=status, pipeline=int(pipe_num), url=url))
    if not stages:
        return False
    summary.pipeline_number = stages[0].pipeline
    summary.pipeline_url = stages[0].url
    summary.latest_comment_id = comment_id
    summary.failed_stages = [stage for stage in stages if stage.status == "FAILURE"]
    return True


def parse_latest_failure(comments: list[dict]) -> PipelineFailureSummary:
    """Walk PR comments newest-first; collect three independent signals.

    Signals (all kept even if they co-occur — that's the bug-fix point):

      1. Newest build-result table -> ``pipeline_number`` /
         ``failed_stages``. A bypass build that finishes in ~20s still
         shows up here as SUCCESS; the caller decides what to do with
         that (see ``_BYPASS_DURATION_MS``).
      2. Newest ``/check-pr`` failure text -> ``check_pr_failure`` /
         ``check_pr_failure_ts``. Independent of the build verdict.
      3. Newest "门禁触发失败 ... pr-check-pass" notice ->
         ``gate_trigger_blocked``. Bot emits this when ``/retest`` is
         rejected because the PR still lacks the ``pr-check-pass`` label.
         Co-occurs with signal #2.

    Iteration stops once all three are filled.
    """
    summary = PipelineFailureSummary(pipeline_number=None, pipeline_url=None)
    seen_build_table = False
    seen_check_pr_fail = False
    seen_gate_block = False

    for c in comments:
        body = (c.get("body") or "").strip()
        if not body:
            continue
        ts = c.get("created_at", "")

        if not seen_build_table:
            seen_build_table = _record_build_table(summary, body, c.get("id"))

        if not seen_check_pr_fail and _CHECK_PR_FAIL_RE.search(body):
            summary.check_pr_failure = body
            summary.check_pr_failure_ts = ts
            seen_check_pr_fail = True

        if not seen_gate_block and _GATE_BYPASS_RE.search(body):
            summary.gate_trigger_blocked = body
            seen_gate_block = True

        if seen_build_table and seen_check_pr_fail and seen_gate_block:
            break

    return summary


# ---------------------------------------------------------------------------
# Jenkins console log parsing
# ---------------------------------------------------------------------------
def find_latest_pr_build(pr_number: int, job: str,
                         scan_depth: int = 60) -> Optional[dict]:
    """Find the newest non-ABORTED Jenkins build that belongs to this PR.

    Args:
        pr_number: Exact pull request number in the build description.
        job: Verified Jenkins job for the target repository.
        scan_depth: Number of recent builds to examine.

    Returns:
        A build record or None. A matching PR number alone cannot identify the tested commit.
    """
    url = (f"{_jenkins_base()}/job/{job}/api/json"
           f"?tree=builds[number,result,building,description,timestamp,duration,url]"
           f"{{0,{scan_depth}}}")
    req = urllib.request.Request(url, headers={"Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
    except urllib.error.URLError as e:
        raise GateDoctorError(f"Jenkins builds API failed: {e}") from e

    needle = re.compile(rf"\bPull Request #{pr_number}\b")
    candidates = (b for b in data.get("builds", [])
                  if b.get("result") != "ABORTED" and needle.search(b.get("description") or ""))
    return max(candidates, key=lambda b: int(b.get("number") or 0), default=None)


def fetch_jenkins_console(pipeline_url_or_num: str | int,
                          default_job: Optional[str] = None) -> str:
    """Fetch consoleText for a build.

    Accepts either a build number (preferred, requires ``default_job``) or
    any Jenkins URL containing the job name and build number. Handles both
    classic ``/job/<job>/<n>/...`` and BlueOcean
    ``/blue/organizations/jenkins/<job>/detail/<job>/<n>`` forms.
    """
    build_num: Optional[int] = None
    job = default_job
    if isinstance(pipeline_url_or_num, int):
        if not job:
            raise GateDoctorError("fetch_jenkins_console(int) requires default_job")
        build_num = pipeline_url_or_num
    else:
        s = pipeline_url_or_num
        m = (re.search(r"/job/([^/]+)/(\d+)(?:/|$)", s)
             or re.search(r"/blue/organizations/jenkins/([^/]+)/detail/[^/]+/(\d+)(?:/|$)", s))
        if not m:
            raise GateDoctorError(f"Cannot derive consoleText URL from: {pipeline_url_or_num}")
        job, build_num = m.group(1), int(m.group(2))
    url = f"{_jenkins_base()}/job/{job}/{build_num}/consoleText"
    req = urllib.request.Request(url, headers={"Accept": "text/plain"})
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            return resp.read().decode("utf-8", errors="replace")
    except urllib.error.URLError as e:
        raise GateDoctorError(f"Jenkins log fetch failed: {e}") from e


_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


def _strip_ansi(text: str) -> str:
    return _ANSI_RE.sub("", text)


_PYLINT_LINE_RE = re.compile(
    r"^(?P<file>\S+?\.py):(?P<line>\d+):\s*\[(?P<rule>[A-Z]\d{4})\(([^)]+)\),\s*([^\]]*)\]\s*(?P<msg>.+)$"
)
_DT_DESIGN_LINE_RE = re.compile(
    r"^\[PYTHON\] Function '(?P<func>[^']+)' is missing: (?P<missing>.+)$"
)


@dataclass
class FailureEntry:
    stage: str
    rule: str            # e.g. "W1510", "DT_Design"
    file: str
    line: Optional[int]
    function: Optional[str]
    message: str


def parse_console_failures(console: str) -> list[FailureEntry]:
    """Parse a Jenkins console log into structured ``FailureEntry`` records."""
    text = _strip_ansi(console)
    entries: list[FailureEntry] = []

    for raw in text.splitlines():
        line = raw.rstrip()

        # strip Jenkins timestamp prefix '[2026-05-16T02:18:23.087Z] '
        line = re.sub(r"^\[\d{4}-\d{2}-\d{2}T[\d:.]+Z\]\s*", "", line)

        if m := _DT_DESIGN_LINE_RE.match(line):
            entries.append(FailureEntry(
                stage="Check_DT_Design",
                rule="DT_Design",
                file="",  # not in the log line; caller resolves
                line=None,
                function=m.group("func"),
                message=f"missing docstring fields: {m.group('missing')}",
            ))
            continue

        if m := _PYLINT_LINE_RE.match(line):
            entries.append(FailureEntry(
                stage="Check_Pylint",
                rule=m.group("rule"),
                file=m.group("file"),
                line=int(m.group("line")),
                function=None,
                message=m.group("msg").strip(),
            ))
            continue

    return entries


# ---------------------------------------------------------------------------
# Subcommands
# ---------------------------------------------------------------------------
def _token() -> str:
    tok = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN")
    if tok:
        return tok.strip()
    try:
        proc = subprocess.run(["gh", "auth", "token", "--hostname", "github.com"],
                              text=True, capture_output=True, check=False, timeout=10)
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        pass
    raise GateDoctorError("Use gh auth login --hostname github.com, GH_TOKEN or GITHUB_TOKEN.")


def cmd_retest(args: argparse.Namespace) -> int:
    """Request a CI rerun on the selected PR.

    Args:
        args: Parsed command with a GitHub PR reference.
    """
    owner, repo, pr = parse_pr_ref(args.pr)
    post_pr_comment(owner, repo, pr, "/retest", _token())
    print(f"/retest posted on {owner}/{repo}#{pr}")
    print(f"https://github.com/{owner}/{repo}/pull/{pr}")
    return 0


def cmd_check_pr(args: argparse.Namespace) -> int:
    """Request description and checklist validation on the selected PR.

    Args:
        args: Parsed command with a GitHub PR reference.
    """
    owner, repo, pr = parse_pr_ref(args.pr)
    post_pr_comment(owner, repo, pr, "/check-pr", _token())
    print(f"/check-pr posted on {owner}/{repo}#{pr}")
    return 0


def _parse_test_failures(console: str) -> list[dict]:
    """Extract pytest failure summaries from timestamped Jenkins output."""
    test_failures: list[dict] = []
    for raw in console.splitlines():
        line = _strip_ansi(raw)
        line = re.sub(r"^\[\d{4}-\d{2}-\d{2}T[\d:.]+Z\]\s*", "", line)
        match = re.match(r"FAILED\s+(\S+?)::(\S+?)(?:\s*-\s*(.*))?$", line.strip())
        if match:
            test_failures.append({
                "file": match.group(1),
                "test": match.group(2),
                "summary": (match.group(3) or "").strip(),
            })
    return test_failures


def _failure_log_excerpt(console: str) -> str:
    """Keep the last 200 log lines matching common failure markers."""
    excerpt = []
    pattern = re.compile(r"\[(ERROR|FAILURE)\]|FAILED\s+\S+::|FAILURE\b|"
                         r"\[PYTHON\] Function|pylint.*\[[WE]\d{4}|AssertionError|"
                         r"currentBuild\.result\s*=\s*FAILURE")
    for raw in console.splitlines():
        line = _strip_ansi(raw)
        if pattern.search(line):
            excerpt.append(line)
    return "\n".join(excerpt[-200:])


def _build_report_from_jenkins(owner: str, repo: str, pr: int,
                               jenkins_build: dict, job: str,
                               labels: Optional[list[str]] = None) -> dict:
    """Extract log evidence. PR labels and build duration cannot establish the tested SHA."""
    labels = labels or []
    build_num = int(jenkins_build["number"])
    build_url = jenkins_build.get("url") or f"{_jenkins_base()}/job/{job}/{build_num}/"
    result = jenkins_build.get("result") or "BUILDING"
    console = fetch_jenkins_console(build_num, default_job=job)
    parsed = parse_console_failures(console)

    # Discover which stages failed by scanning for "Execute project of Check_X is failed"
    # or "[ERROR] ... is failed" markers. Also include any stage that produced parsed entries.
    stages_failed = set()
    stage_re = re.compile(r"Execute project of (\S+) is failed")
    for raw in console.splitlines():
        s = _strip_ansi(raw)
        m = stage_re.search(s)
        if m:
            stages_failed.add(m.group(1))
    for f in parsed:
        stages_failed.add(f.stage)

    test_failures = _parse_test_failures(console)

    duration_ms = int(jenkins_build.get("duration") or 0)
    # A short, empty run is only a hint. Check the current head separately.
    is_bypass_build = (
        result == "SUCCESS"
        and 0 < duration_ms < _BYPASS_DURATION_MS
        and not parsed and not test_failures and not stages_failed
    )
    return {
        "pr": {"owner": owner, "repo": repo, "number": pr,
               "url": f"https://github.com/{owner}/{repo}/pull/{pr}"},
        "pipeline_number": build_num,
        "pipeline_url": build_url,
        "pipeline_result": result,
        "pipeline_duration_ms": duration_ms,
        "is_bypass_build": is_bypass_build,
        "labels": labels,
        "failed_stages": sorted(stages_failed),
        "failures": [asdict(f) for f in parsed],
        "test_failures": test_failures,
        # Filled in by cmd_diagnose from comment stream (parse_latest_failure).
        "check_pr_failure": None,
        "gate_trigger_blocked": None,
        "note": "Confirm the tested SHA and GitHub checks for the current PR head.",
        "gate_ok": None,
        "raw_log_excerpt": _failure_log_excerpt(console),
    }


def _diagnose_finished_build(owner, repo, pr, build, job) -> int:
    """Report log and comment evidence without declaring the current head green."""
    labels = get_pr_labels(owner, repo, pr, _token())
    report = _build_report_from_jenkins(owner, repo, pr, build, job,
                                        labels=labels)
    comments = get_pr_comments(owner, repo, pr, _token())
    summary = parse_latest_failure(comments)
    if summary.check_pr_failure:
        report["check_pr_failure"] = summary.check_pr_failure
    if summary.gate_trigger_blocked:
        report["gate_trigger_blocked"] = summary.gate_trigger_blocked
    json.dump(report, sys.stdout, indent=2, ensure_ascii=False)
    sys.stdout.write("\n")
    # exit 0 even when pipeline failed — diagnose is informational
    return 0


def _build_pending_report(owner: str, repo: str, pr: int, build: Optional[dict],
                          summary: PipelineFailureSummary) -> dict:
    """Combine comment signals with the current in-progress build identity."""
    # When the newest Jenkins build is still in progress, the comment-derived
    # `summary.pipeline_number` is a previous (stale) build. Override the
    # reported pipeline_number with the building one so the caller doesn't
    # act on stale failure data.
    if build and build.get("building"):
        pipe_num = int(build["number"])
        pipe_url = build.get("url")
        pipe_res = "BUILDING"
        stale_pipe = summary.pipeline_number
    else:
        pipe_num = summary.pipeline_number
        pipe_url = summary.pipeline_url
        pipe_res = None
        stale_pipe = None
    report = {
        "pr": {"owner": owner, "repo": repo, "number": pr,
               "url": f"https://github.com/{owner}/{repo}/pull/{pr}"},
        "pipeline_number": pipe_num,
        "pipeline_url": pipe_url,
        "pipeline_result": pipe_res,
        "previous_pipeline_number": stale_pipe,
        "gate_ok": None,
        "failed_stages": [s.name for s in summary.failed_stages] if not pipe_res else [],
        "failures": [],
        "test_failures": [],
        "check_pr_failure": summary.check_pr_failure,
        "gate_trigger_blocked": summary.gate_trigger_blocked,
        "raw_log_excerpt": "",
    }
    if pipe_res == "BUILDING":
        report["note"] = (f"Build #{pipe_num} is currently running for "
                          f"{owner}/{repo}#{pr}. Re-run diagnose once it "
                          f"completes for failure detail.")
    return report


def _diagnose_pending(owner, repo, pr, build, job) -> int:
    """Emit the report when no build is registered yet or one is still building."""
    comments = get_pr_comments(owner, repo, pr, _token())
    summary = parse_latest_failure(comments)
    report = _build_pending_report(owner, repo, pr, build, summary)
    if not build and summary.pipeline_url:
        console = fetch_jenkins_console(
            summary.pipeline_number or summary.pipeline_url, default_job=job)
        failures = parse_console_failures(console)
        report["failures"] = [asdict(f) for f in failures]
    json.dump(report, sys.stdout, indent=2, ensure_ascii=False)
    sys.stdout.write("\n")
    return 0 if (report["pipeline_number"] or summary.failed_stages or summary.check_pr_failure
                 or summary.gate_trigger_blocked) else 1


def _open_pull(owner: str, repo: str, pr: int, token: str) -> dict:
    """Resolve a pull request before using the shared issue conversation endpoint."""
    status, data = _request("GET", f"{GITHUB_API}/repos/{owner}/{repo}/pulls/{pr}", token)
    if status != 200 or not isinstance(data, dict) or data.get("state") != "open":
        raise GateDoctorError(f"Expected an open GitHub PR at {owner}/{repo}#{pr} (HTTP {status})")
    return data


def _github_report(owner: str, repo: str, pr: int, *, plan: bool = False) -> int:
    """Report GitHub signals scoped to an observed head. Labels alone cannot prove success."""
    token = _token()
    pull = _open_pull(owner, repo, pr, token)
    sha = pull["head"]["sha"]
    base = f"{GITHUB_API}/repos/{owner}/{repo}/commits/{sha}"
    report = {
        "pr": {"url": pull["html_url"], "head": sha, "author": pull["user"]["login"]},
        "labels": [label["name"] for label in pull["labels"]],
        "diagnose_only": not plan,
    }
    for path, key in (("status", "statuses"), ("check-runs", "check_runs")):
        status, data = _request("GET", f"{base}/{path}?per_page=100", token)
        if status != 200 or not isinstance(data, dict):
            raise GateDoctorError(f"Cannot read {key} for {sha} (HTTP {status})")
        signals = data[key]
        report[key] = [{k: item.get(k) for k in ("context", "state", "target_url", "name",
                                                "status", "conclusion", "details_url") if k in item}
                       for item in signals]
        if data.get("total_count", len(signals)) > len(signals):
            report["incomplete"] = True
    if plan:
        report["actions"] = ["Inspect failing checks and the Jenkins report for this head before editing or retrying."]
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


def cmd_diagnose(args: argparse.Namespace) -> int:
    """Emit a JSON report of the PR's latest pipeline + ``/check-pr`` state.

    Args:
        args: PR reference and optional Jenkins job name.
    """
    owner, repo, pr = parse_pr_ref(args.pr)

    job = getattr(args, "jenkins_job", None)
    if not job:
        return _github_report(owner, repo, pr, plan=False)
    build = find_latest_pr_build(pr, job=job)
    if build and not build.get("building"):
        return _diagnose_finished_build(owner, repo, pr, build, job)
    # Source of truth #2: only PR comments (no build registered yet, or building).
    return _diagnose_pending(owner, repo, pr, build, job)


def cmd_autofix(args: argparse.Namespace) -> int:
    """Emit a structured plan; the LLM caller executes the patch+commit step.

    Args:
        args: PR reference and optional Jenkins job name.
    """
    owner, repo, pr = parse_pr_ref(args.pr)

    # Use the same source as diagnose.
    job = getattr(args, "jenkins_job", None)
    if not job:
        return _github_report(owner, repo, pr, plan=True)

    plan: dict = {
        "pr": {"owner": owner, "repo": repo, "number": pr,
               "url": f"https://github.com/{owner}/{repo}/pull/{pr}"},
        "diagnose_only": False,
        "actions": [],
    }

    build = find_latest_pr_build(pr, job=job)
    if build and not build.get("building"):
        labels = get_pr_labels(owner, repo, pr, _token())
        report = _build_report_from_jenkins(owner, repo, pr, build, job,
                                            labels=labels)
        plan.update(report)
        if report["pipeline_result"] == "SUCCESS":
            plan["actions"] = [report["note"]]
        else:
            plan["actions"] = [
                "Read references/common-failures.md for each stage in failed_stages.",
                ("For each entry in `failures` and `test_failures`, run the "
                 "3-question triage from references/flake-policy.md before assuming "
                 "the failure is unrelated. Out-of-diff failures CAN be "
                 "PR-induced via submodule pins, env vars, or site-packages."),
                "Edit only the files truly responsible.",
                "Run pylint --rcfile=.pylintrc on touched .py files; resolve reported violations.",
                f"Verify the tested SHA and authorization before `autogithub pr --to {pr} --amend --no-rebase`.",
                f"`gate_doctor.py retest {owner}/{repo}#{pr}`",
            ]
        json.dump(plan, sys.stdout, indent=2, ensure_ascii=False)
        sys.stdout.write("\n")
        return 0

    if build and build.get("building"):
        plan["actions"] = [f"Build #{build['number']} is running. Recheck this build before acting."]
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return 0

    comments = get_pr_comments(owner, repo, pr, _token())
    summary = parse_latest_failure(comments)
    if summary.pipeline_url:
        console = fetch_jenkins_console(
            summary.pipeline_number or summary.pipeline_url, default_job=job)
        failures = parse_console_failures(console)
        plan["pipeline_number"] = summary.pipeline_number
        plan["pipeline_url"] = summary.pipeline_url
        plan["failed_stages"] = sorted({f.stage for f in failures}
                                       or {s.name for s in summary.failed_stages})
        plan["failures"] = [asdict(f) for f in failures]
        plan["actions"] = [
            "Read references/common-failures.md for each unique stage above.",
            "Edit the offending files using the Read+Edit tools.",
            "Run pylint --rcfile=.pylintrc on touched .py files; resolve reported violations.",
            f"Verify the tested SHA and authorization before `autogithub pr --to {pr} --amend --no-rebase`.",
            f"`gate_doctor.py retest {owner}/{repo}#{pr}`",
        ]
    elif summary.check_pr_failure:
        plan["check_pr_failure"] = summary.check_pr_failure
        plan["failed_stages"] = ["/check-pr"]
        plan["actions"] = [
            "Update PR description to satisfy the failing check-list / template item.",
            "Use `autogithub update <pr> --title --body` to push the new description.",
            f"`gate_doctor.py check-pr {owner}/{repo}#{pr}`",
        ]
    else:
        plan["diagnose_only"] = True
        plan["note"] = "No failure detected. Pipeline may not have run yet."
        plan["actions"] = [f"`gate_doctor.py retest {owner}/{repo}#{pr}` if you want to trigger a fresh run."]

    json.dump(plan, sys.stdout, indent=2, ensure_ascii=False)
    sys.stdout.write("\n")
    return 0



# ---------------------------------------------------------------------------
# Argparse plumbing
# ---------------------------------------------------------------------------
def _build_parser() -> argparse.ArgumentParser:
    """Build the argparse parser with all four ``gate_doctor`` subcommands."""
    p = argparse.ArgumentParser(prog="gate_doctor",
                                description=__doc__.splitlines()[0] if __doc__ else "")
    sub = p.add_subparsers(dest="cmd", required=True)

    for name, fn in (("retest", cmd_retest),
                     ("check-pr", cmd_check_pr),
                     ("diagnose", cmd_diagnose),
                     ("autofix", cmd_autofix)):
        sp = sub.add_parser(name, help=fn.__doc__.splitlines()[0] if fn.__doc__ else "")
        sp.add_argument(
            "pr",
            help=("PR reference. A bare number / '#N' uses GATE_DOCTOR_REPO. Use full URL "
                  "'https://github.com/<owner>/<repo>/pull/<N>' or "
                  "'<owner>/<repo>#<N>' to specify the repository explicitly.")
        )
        if name in ("diagnose", "autofix"):
            sp.add_argument(
                "--jenkins-job",
                default=None,
                help="Opt into Jenkins log analysis using this job name and JENKINS_URL.",
            )
        sp.set_defaults(func=fn)
    return p


def main() -> int:
    """Dispatch the selected command and report configuration or API errors."""
    parser = _build_parser()
    args = parser.parse_args()
    try:
        return args.func(args)
    except GateDoctorError as e:
        print(f"gate-doctor: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
