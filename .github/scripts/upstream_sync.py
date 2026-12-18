#!/usr/bin/env python3
"""Analyze upstream incoai/splash changes against the fork's custom branch.

Computes:
- First-parent commits and semver release tags in upstream_ref not yet merged into custom_ref
- Clean merge vs. conflict preview via `git merge-tree --write-tree`
- Files touched by both the fork and upstream since the merge base
- A clear WorkMac update verdict (`UPDATE RECOMMENDED`, `OPTIONAL UPDATE`, or `WAIT`)
  tailored to a 24 GB M5 Pro running Qwen4-35B-A3B (Looped t2, streamed experts, vision)
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SEMVER_RE = re.compile(r"^v?(\d+)\.(\d+)(?:\.(\d+))?$")
FIX_KEYWORD_RE = re.compile(
    r"\b(fix|fixes|fixed|crash|crashes|hang|hangs|deadlock|nan|nans|oom|leak|"
    r"corrupt|corruption|security|vulnerability|recovery|mismatch|regression)\b",
    re.IGNORECASE,
)
RELEASE_HOT_RE = re.compile(
    r"\b(qwen4|loop|looped|nvfp4|dflash2?|expert\s+stream(?:ing|ed)?|"
    r"streamed\s+experts?|memory\s+pressure|vision|m5|metal)\b",
    re.IGNORECASE,
)
ISSUE_REF_RE = re.compile(r"(?<![A-Za-z0-9/`])#(\d+)\b")

FORK_INFRA_PREFIXES = (
    ".github/workflows/upstream-sync.yml",
    ".github/scripts/",
)


@dataclass(frozen=True)
class PathRule:
    label: str
    prefixes: tuple[str, ...] = ()
    exact: tuple[str, ...] = ()

    def matches(self, path: str) -> bool:
        if path in self.exact:
            return True
        return any(path.startswith(prefix) for prefix in self.prefixes)


HIGH_IMPACT_RULES: tuple[PathRule, ...] = (
    PathRule(
        label="Qwen4 / Looped / DFlash2",
        prefixes=(
            "runtime/model/Qwen4",
            "runtime/model/QwenTarget",
            "runtime/model/QwenState",
            "runtime/model/LayerLoop",
            "runtime/model/DFlashDraft",
            "runtime/ops/HyperConnection",
            "runtime/metal/kernels/shared/loop_adapter",
        ),
    ),
    PathRule(
        label="Streamed experts / memory / vision",
        prefixes=(
            "runtime/model/ExpertStore",
            "runtime/model/ExpertChunkLayout",
            "runtime/model/ElasticPool",
            "runtime/model/SlotRecycler",
            "runtime/model/SsdReaders",
            "runtime/model/ModelPools",
            "runtime/model/ModelFactory",
            "runtime/model/ModelSizing",
            "runtime/model/SparseRowStore",
            "runtime/model/WeightImages",
            "runtime/model/WeightMemory",
            "runtime/model/WeightLayout",
            "runtime/model/WeightStore",
            "runtime/model/WeightSource",
            "runtime/model/RuntimeArenas",
            "runtime/model/QwenVision",
            "runtime/model/VisionLoader",
            "runtime/model/VisionPreparation",
            "runtime/engine/StreamedMemoryPlan",
            "runtime/engine/Memory",
            "runtime/engine/RuntimeResources",
            "runtime/engine/Bootstrap",
            "runtime/engine/WeightResidency",
            "runtime/engine/ReclaimClass",
            "runtime/engine/ReleasableMemory",
        ),
        exact=(
            "runtime/model/Runtime.cpp",
            "runtime/model/Runtime.hpp",
        ),
    ),
    PathRule(
        label="Metal kernels / ops",
        prefixes=(
            "runtime/metal/",
            "runtime/ops/",
        ),
    ),
)

MEDIUM_IMPACT_RULES: tuple[PathRule, ...] = (
    PathRule(label="Server / API", prefixes=("server/",)),
    PathRule(label="Desktop app", prefixes=("app/",)),
    PathRule(label="Installer / CLI", prefixes=("install/",), exact=("splash",)),
    PathRule(label="Engine runtime", prefixes=("runtime/engine/",)),
)


@dataclass(frozen=True)
class CommitInfo:
    sha: str
    short_sha: str
    subject: str
    files: tuple[str, ...]
    high_categories: tuple[str, ...]
    medium_categories: tuple[str, ...]
    is_fix: bool


def parse_semver(tag: str) -> tuple[int, int, int] | None:
    match = SEMVER_RE.match(tag.strip())
    if not match:
        return None
    major, minor, patch = match.group(1), match.group(2), match.group(3) or "0"
    return (int(major), int(minor), int(patch))


def classify_paths(paths: list[str] | tuple[str, ...]) -> tuple[tuple[str, ...], tuple[str, ...]]:
    high = tuple(rule.label for rule in HIGH_IMPACT_RULES if any(rule.matches(p) for p in paths))
    medium = tuple(rule.label for rule in MEDIUM_IMPACT_RULES if any(rule.matches(p) for p in paths))
    return high, medium


def unique_categories(commits: list[CommitInfo]) -> list[str]:
    cats: list[str] = []
    for commit in commits:
        for cat in commit.high_categories:
            if cat not in cats:
                cats.append(cat)
    return cats


def decide_verdict(
    *,
    commits: list[CommitInfo],
    new_releases: list[dict[str, Any]],
    new_tags: list[str],
) -> tuple[str, list[str]]:
    if not commits:
        return "UP TO DATE", ["No unmerged commits on upstream/main."]

    high_commits = [c for c in commits if c.high_categories]
    high_fixes = [c for c in commits if c.high_categories and c.is_fix]
    medium_fixes = [c for c in commits if c.medium_categories and c.is_fix]
    unique_fix_shas = {c.sha for c in high_fixes} | {c.sha for c in medium_fixes}

    release_bodies = "\n".join(r.get("body") or "" for r in new_releases)
    release_hits_hot = bool(RELEASE_HOT_RE.search(release_bodies))

    reasons: list[str] = []
    if new_tags:
        tag_list = ", ".join(new_tags)
        if high_commits or unique_fix_shas or release_hits_hot:
            reasons.append(f"New upstream release ({tag_list}).")
            high_cats = unique_categories(high_commits)
            if high_cats:
                reasons.append(f"Touches WorkMac hot paths: {', '.join(high_cats)}.")
            elif release_hits_hot:
                reasons.append("Release notes mention Qwen4, looping, DFlash2, streamed experts, memory, vision, or Metal.")
            if unique_fix_shas:
                reasons.append(f"Includes {len(unique_fix_shas)} fix/stability commit(s).")
            return "UPDATE RECOMMENDED", reasons
        reasons.append(
            f"New upstream release ({tag_list}), but changes are outside Qwen4/streamed-expert/Metal hot paths."
        )
        return "OPTIONAL UPDATE", reasons

    if high_fixes:
        fix_cats = unique_categories(high_fixes)
        reasons.append(
            f"{len(high_fixes)} untagged fix/stability commit(s) touch {', '.join(fix_cats)}."
        )
        return "UPDATE RECOMMENDED", reasons

    if high_commits:
        high_cats = unique_categories(high_commits)
        reasons.append(
            f"{len(high_commits)} untagged commit(s) touch {', '.join(high_cats)}; "
            "usually fine to wait for the next release tag unless you want a specific change now."
        )
        return "OPTIONAL UPDATE", reasons

    reasons.append(
        f"{len(commits)} untagged commit(s) outside Qwen4/streamed-expert/Metal hot paths; "
        "wait for the next Splash release."
    )
    return "WAIT", reasons


def run_git(repo: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        text=True,
        capture_output=True,
        check=check,
    )


def git_commits(repo: Path, merge_base: str, upstream_ref: str) -> list[CommitInfo]:
    proc = run_git(
        repo,
        "log",
        "--first-parent",
        "--reverse",
        "--format=%H%x1f%h%x1f%s%x1f%b%x1e",
        f"{merge_base}..{upstream_ref}",
    )
    commits: list[CommitInfo] = []
    for record in proc.stdout.split("\x1e"):
        record = record.strip("\r\n")
        if not record:
            continue
        sha, short_sha, subject, body = record.split("\x1f", 3)
        # `-m --first-parent` reports files against parent 1 for both normal and merge commits.
        files_proc = run_git(repo, "show", "-m", "--first-parent", "--format=", "--name-only", sha)
        files = tuple(sorted({f.strip() for f in files_proc.stdout.splitlines() if f.strip()}))
        high, medium = classify_paths(files)
        first_body_line = next((ln.strip() for ln in body.splitlines() if ln.strip()), "")
        search_text = f"{subject}\n{first_body_line}" if subject.startswith("Merge pull request") else subject
        is_fix = bool(FIX_KEYWORD_RE.search(search_text))
        commits.append(
            CommitInfo(
                sha=sha,
                short_sha=short_sha,
                subject=subject,
                files=files,
                high_categories=high,
                medium_categories=medium,
                is_fix=is_fix,
            )
        )
    return commits


def check_merge_conflicts(repo: Path, custom_ref: str, upstream_ref: str) -> tuple[bool, list[str]]:
    proc = run_git(
        repo,
        "merge-tree",
        "--write-tree",
        "--name-only",
        "--no-messages",
        custom_ref,
        upstream_ref,
        check=False,
    )
    if proc.returncode == 0:
        return True, []
    if proc.returncode != 1:
        raise RuntimeError(f"git merge-tree failed ({proc.returncode}): {proc.stderr.strip()}")
    lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    # First line is the tree OID; remaining lines are conflicting file paths.
    conflicts = sorted(set(lines[1:])) if len(lines) > 1 else []
    return False, conflicts


def fetch_upstream_releases(upstream_repo: str, token: str | None) -> list[dict[str, Any]]:
    url = f"https://api.github.com/repos/{upstream_repo}/releases?per_page=30"
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": "splash-fork-upstream-sync",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            if isinstance(data, list):
                return data
    except (urllib.error.URLError, OSError, json.JSONDecodeError) as exc:
        print(f"Warning: failed to fetch upstream releases from {upstream_repo}: {exc}", file=sys.stderr)
        return []
    return []


def escape_issue_refs(text: str) -> str:
    """Wrap bare #123 references in backticks so GitHub does not link them to fork issues."""
    return ISSUE_REF_RE.sub(r"`#\1`", text)


def trim_release_body(body: str, max_lines: int = 18) -> str:
    lines = [line.rstrip() for line in body.strip().splitlines()]
    trimmed: list[str] = []
    for line in lines:
        if line.strip().lower().startswith("## upgrade"):
            break
        # Demote H2/H3 release headings so they nest cleanly under ### Release Name.
        if line.startswith("## "):
            line = "#### " + line[3:]
        elif line.startswith("### "):
            line = "##### " + line[4:]
        trimmed.append(line)
        if len(trimmed) >= max_lines:
            trimmed.append("…")
            break
    return "\n".join(trimmed).strip()


def render_pr(report: dict[str, Any]) -> tuple[str, str, list[str]]:
    verdict = report["verdict"]
    new_tags: list[str] = report["new_tags"]
    commits: list[dict[str, Any]] = report["commits"]
    latest_tag = new_tags[0] if new_tags else None
    base_tag = report["base_tag"] or report["merge_base"][:8]

    if latest_tag:
        title = f"Sync upstream: Splash {latest_tag} (+{len(commits)} commits) [{verdict}]"
    else:
        title = f"Sync upstream: {len(commits)} commits since {base_tag} [{verdict}]"

    labels = ["upstream-sync"]
    if new_tags:
        labels.append("upstream-release")
    if verdict == "UPDATE RECOMMENDED":
        labels.append("workmac-update-recommended")
    if not report["clean_merge"]:
        labels.append("merge-conflicts")

    badge = {
        "UPDATE RECOMMENDED": "UPDATE RECOMMENDED — rebuild for WorkMac",
        "OPTIONAL UPDATE": "OPTIONAL UPDATE — review changes below",
        "WAIT": "WAIT — safe to defer until the next Splash release",
    }.get(verdict, verdict)

    lines: list[str] = [
        "> *Generated automatically by `.github/workflows/upstream-sync.yml` on Julian's behalf.*",
        "",
        f"## WorkMac Update Verdict: **{badge}**",
        "",
    ]
    for reason in report["reasons"]:
        lines.append(f"- {reason}")

    lines.extend(
        [
            "",
            "## Sync Summary",
            f"- **Fork base:** `{base_tag}` (`{report['merge_base'][:8]}`)",
            f"- **Upstream head:** `{report['upstream_sha'][:8]}` ({len(commits)} new commit(s))",
        ]
    )

    if report["clean_merge"]:
        lines.append("- **Merge preview:** Clean merge into `custom` (no conflicts detected)")
    else:
        conflict_list = ", ".join(f"`{f}`" for f in report["conflict_files"]) or "see git merge"
        lines.append(f"- **Merge preview:** Conflicts detected in {conflict_list}")

    if report["overlap_files"]:
        overlap_preview = ", ".join(f"`{f}`" for f in report["overlap_files"][:12])
        extra = f" (+{len(report['overlap_files']) - 12} more)" if len(report["overlap_files"]) > 12 else ""
        lines.append(f"- **Files touched by both fork and upstream:** {overlap_preview}{extra}")

    if report["new_releases"]:
        lines.extend(["", "## Upstream Release Notes"])
        for rel in report["new_releases"]:
            tag = rel.get("tag_name", "")
            name = rel.get("name") or tag
            url = rel.get("html_url", "")
            published = (rel.get("published_at") or "")[:10]
            header = f"### [{name}]({url}) ({published})" if url else f"### {name} ({published})"
            lines.append(header)
            summary = trim_release_body(rel.get("body") or "")
            if summary:
                lines.append(summary)
            lines.append("")

    high_commits = [c for c in commits if c["high_categories"]]
    other_commits = [c for c in commits if not c["high_categories"]]

    if high_commits:
        lines.extend(["", "## High-Impact Commits (Qwen4 / Streamed Experts / Vision / Metal)"])
        for c in high_commits[:25]:
            cats = ", ".join(c["high_categories"])
            lines.append(f"- `{c['short_sha']}` {escape_issue_refs(c['subject'])} *({cats})*")
        if len(high_commits) > 25:
            lines.append(f"- … and {len(high_commits) - 25} more high-impact commits")

    if other_commits:
        lines.extend(["", "## Other Upstream Commits"])
        for c in other_commits[:25]:
            lines.append(f"- `{c['short_sha']}` {escape_issue_refs(c['subject'])}")
        if len(other_commits) > 25:
            lines.append(f"- … and {len(other_commits) - 25} more commits")

    lines.extend(
        [
            "",
            "## How to adopt and rebuild for WorkMac",
            "Run on `macmini` (Apple Silicon M5 Pro):",
            "```sh",
            "cd /Users/julian/projects/splash",
            ".github/scripts/fork-sync.sh build",
            "```",
            "After tests pass and `dist/Splash-*.dmg` builds, push `custom` to `origin` "
            "(this automatically closes this PR as merged) and copy the new `.dmg` to WorkMac.",
            "",
            "> **Reminder:** Do not use Splash's built-in **Check for Updates…** on WorkMac — "
            "it installs upstream `incoai/splash` and overwrites this fork's optimizations.",
        ]
    )

    return title, "\n".join(lines).strip() + "\n", labels


def analyze(
    repo: Path,
    custom_ref: str,
    upstream_ref: str,
    upstream_repo: str,
    fetch_releases: bool,
    token: str | None,
) -> dict[str, Any]:
    merge_base = run_git(repo, "merge-base", custom_ref, upstream_ref).stdout.strip()
    upstream_sha = run_git(repo, "rev-parse", upstream_ref).stdout.strip()
    custom_sha = run_git(repo, "rev-parse", custom_ref).stdout.strip()

    base_tag_proc = run_git(repo, "describe", "--tags", "--abbrev=0", merge_base, check=False)
    base_tag = base_tag_proc.stdout.strip() if base_tag_proc.returncode == 0 else None

    tags_proc = run_git(repo, "tag", "--merged", upstream_ref, "--no-merged", merge_base)
    parsed_tags: list[tuple[tuple[int, int, int], str]] = []
    for tag in tags_proc.stdout.splitlines():
        tag = tag.strip()
        parsed = parse_semver(tag)
        if parsed is not None:
            parsed_tags.append((parsed, tag))
    parsed_tags.sort(key=lambda item: item[0], reverse=True)
    new_tags = [tag for _, tag in parsed_tags]

    commits = git_commits(repo, merge_base, upstream_ref)

    if commits:
        clean_merge, conflict_files = check_merge_conflicts(repo, custom_ref, upstream_ref)
        fork_files = {
            f
            for f in run_git(repo, "diff", "--name-only", merge_base, custom_ref).stdout.splitlines()
            if f.strip() and not any(f.startswith(p) for p in FORK_INFRA_PREFIXES)
        }
        upstream_files = {
            f
            for f in run_git(repo, "diff", "--name-only", merge_base, upstream_ref).stdout.splitlines()
            if f.strip()
        }
        overlap_files = sorted(fork_files & upstream_files)
    else:
        clean_merge, conflict_files, overlap_files = True, [], []

    new_releases: list[dict[str, Any]] = []
    if fetch_releases and new_tags:
        releases = fetch_upstream_releases(upstream_repo, token)
        tag_set = set(new_tags)
        by_tag = {r.get("tag_name"): r for r in releases if r.get("tag_name") in tag_set}
        new_releases = [by_tag[t] for t in new_tags if t in by_tag]

    verdict, reasons = decide_verdict(
        commits=commits,
        new_releases=new_releases,
        new_tags=new_tags,
    )

    report: dict[str, Any] = {
        "merge_base": merge_base,
        "base_tag": base_tag,
        "custom_sha": custom_sha,
        "upstream_sha": upstream_sha,
        "commit_count": len(commits),
        "new_tags": new_tags,
        "new_releases": [
            {
                "tag_name": r.get("tag_name"),
                "name": r.get("name"),
                "html_url": r.get("html_url"),
                "published_at": r.get("published_at"),
                "body": r.get("body", ""),
            }
            for r in new_releases
        ],
        "clean_merge": clean_merge,
        "conflict_files": conflict_files,
        "overlap_files": overlap_files,
        "verdict": verdict,
        "reasons": reasons,
        "commits": [
            {
                "sha": c.sha,
                "short_sha": c.short_sha,
                "subject": c.subject,
                "files": list(c.files),
                "high_categories": list(c.high_categories),
                "medium_categories": list(c.medium_categories),
                "is_fix": c.is_fix,
            }
            for c in commits
        ],
    }

    if commits:
        title, body, labels = render_pr(report)
        report["pr_title"] = title
        report["pr_body"] = body
        report["pr_labels"] = labels
    else:
        report["pr_title"] = ""
        report["pr_body"] = ""
        report["pr_labels"] = []

    return report


def format_summary_markdown(report: dict[str, Any]) -> str:
    base_label = report["base_tag"] or report["merge_base"][:8]
    lines = [
        f"### WorkMac Update Verdict: `{report['verdict']}`",
        "",
        f"- **Base:** `{base_label}` (`{report['merge_base'][:8]}`)",
        f"- **Upstream:** `{report['upstream_sha'][:8]}` ({report['commit_count']} new commit(s))",
    ]
    if report["new_tags"]:
        lines.append(f"- **New releases:** {', '.join(f'`{t}`' for t in report['new_tags'])}")
    if report["commit_count"]:
        merge_msg = "clean" if report["clean_merge"] else "CONFLICTS: " + ", ".join(f"`{f}`" for f in report["conflict_files"])
        lines.append(f"- **Merge preview:** {merge_msg}")
        if report["overlap_files"]:
            overlap = ", ".join(f"`{f}`" for f in report["overlap_files"][:8])
            lines.append(f"- **Overlap ({len(report['overlap_files'])}):** {overlap}")
    for reason in report["reasons"]:
        lines.append(f"- {reason}")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--custom-ref", default="custom")
    parser.add_argument("--upstream-ref", default="upstream/main")
    parser.add_argument("--upstream-repo", default="incoai/splash")
    parser.add_argument("--no-fetch-releases", action="store_true")
    parser.add_argument("--format", choices=("text", "json", "markdown"), default="text")
    parser.add_argument("--summary-file", type=Path, default=None, help="Append Markdown summary to this file")
    args = parser.parse_args(argv)

    token = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN")
    report = analyze(
        repo=args.repo,
        custom_ref=args.custom_ref,
        upstream_ref=args.upstream_ref,
        upstream_repo=args.upstream_repo,
        fetch_releases=not args.no_fetch_releases,
        token=token,
    )

    if args.summary_file is not None:
        with args.summary_file.open("a", encoding="utf-8") as fh:
            fh.write(format_summary_markdown(report))

    if args.format == "json":
        print(json.dumps(report, indent=2))
    elif args.format == "markdown":
        print(report["pr_body"] if report["commit_count"] else format_summary_markdown(report))
    else:
        base_label = report["base_tag"] or report["merge_base"][:8]
        print(f"Verdict:  {report['verdict']}")
        print(f"Base:     {base_label} ({report['merge_base'][:8]})")
        print(f"Upstream: {report['upstream_sha'][:8]} ({report['commit_count']} new commit(s))")
        if report["new_tags"]:
            print(f"Releases: {', '.join(report['new_tags'])}")
        for reason in report["reasons"]:
            print(f"  - {reason}")
        if report["commit_count"]:
            merge_msg = "clean" if report["clean_merge"] else f"CONFLICTS ({', '.join(report['conflict_files'])})"
            print(f"Merge:    {merge_msg}")
            if report["overlap_files"]:
                print(f"Overlap:  {len(report['overlap_files'])} file(s): {', '.join(report['overlap_files'][:8])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
