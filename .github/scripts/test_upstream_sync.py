#!/usr/bin/env python3
"""Unit tests for upstream_sync.py."""

from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import upstream_sync as us  # noqa: E402


def make_commit(
    subject: str,
    files: tuple[str, ...],
    sha: str = "1111111111111111111111111111111111111111",
) -> us.CommitInfo:
    high, med = us.classify_paths(files)
    is_fix = bool(us.FIX_KEYWORD_RE.search(subject))
    return us.CommitInfo(
        sha=sha,
        short_sha=sha[:8],
        subject=subject,
        files=files,
        high_categories=high,
        medium_categories=med,
        is_fix=is_fix,
    )


class VerdictTests(unittest.TestCase):
    def test_up_to_date(self) -> None:
        verdict, reasons = us.decide_verdict(commits=[], new_releases=[], new_tags=[])
        self.assertEqual(verdict, "UP TO DATE")
        self.assertTrue(reasons)

    def test_release_with_qwen4_change_recommends_update(self) -> None:
        commits = [make_commit("Speed up Qwen4 prefill", ("runtime/model/Qwen4ExpTarget.cpp",))]
        verdict, reasons = us.decide_verdict(
            commits=commits,
            new_releases=[{"tag_name": "1.8.3", "body": "Qwen4 improvements"}],
            new_tags=["1.8.3"],
        )
        self.assertEqual(verdict, "UPDATE RECOMMENDED")
        self.assertTrue(any("1.8.3" in r for r in reasons))

    def test_release_outside_hot_paths_is_optional(self) -> None:
        commits = [make_commit("Add Mistral docs", ("docs/models.md",))]
        verdict, _ = us.decide_verdict(
            commits=commits,
            new_releases=[{"tag_name": "1.8.3", "body": "Fixed typo in Mistral docs"}],
            new_tags=["1.8.3"],
        )
        self.assertEqual(verdict, "OPTIONAL UPDATE")

    def test_release_notes_match_dflash2_and_expert_streaming(self) -> None:
        self.assertIsNotNone(us.RELEASE_HOT_RE.search("Run Qwen with DFlash2 and optional expert streaming from SSD."))

    def test_untagged_high_impact_fix_recommends_update(self) -> None:
        commits = [
            make_commit("Refactor Qwen4 helper", ("runtime/model/Qwen4Steps.cpp",), sha="a" * 40),
            make_commit("Fix VisionLoader crash", ("runtime/model/VisionLoader.cpp",), sha="b" * 40),
        ]
        verdict, reasons = us.decide_verdict(commits=commits, new_releases=[], new_tags=[])
        self.assertEqual(verdict, "UPDATE RECOMMENDED")
        # Should report only the category touched by the fix commit, not unrelated high commits.
        self.assertTrue(any("Streamed experts / memory / vision" in r for r in reasons))
        self.assertFalse(any("Qwen4 / Looped" in r for r in reasons))

    def test_fix_count_not_double_counted_across_high_and_medium(self) -> None:
        commits = [make_commit("Fix MemoryLedger leak", ("runtime/engine/MemoryLedger.cpp",), sha="c" * 40)]
        verdict, reasons = us.decide_verdict(
            commits=commits,
            new_releases=[{"tag_name": "1.8.3", "body": ""}],
            new_tags=["1.8.3"],
        )
        self.assertEqual(verdict, "UPDATE RECOMMENDED")
        self.assertTrue(any("Includes 1 fix/stability commit(s)." in r for r in reasons))

    def test_path_classification_vision_fork_and_exact_splash(self) -> None:
        for path in (
            "runtime/model/QwenVision.cpp",
            "runtime/model/VisionLoader.cpp",
            "runtime/model/ElasticPool.hpp",
            "runtime/model/DFlashDraft.cpp",
            "runtime/engine/WeightResidency.cpp",
        ):
            high, _ = us.classify_paths((path,))
            self.assertTrue(high, f"Expected {path} to be high-impact")

        _, med_exact = us.classify_paths(("splash",))
        self.assertIn("Installer / CLI", med_exact)
        _, med_other = us.classify_paths(("splash_notes.md",))
        self.assertEqual(med_other, ())

    def test_untagged_high_impact_feature_is_optional(self) -> None:
        commits = [make_commit("Refactor Qwen4 attention helper", ("runtime/model/Qwen4Steps.cpp",))]
        verdict, _ = us.decide_verdict(commits=commits, new_releases=[], new_tags=[])
        self.assertEqual(verdict, "OPTIONAL UPDATE")

    def test_untagged_unrelated_commit_waits(self) -> None:
        commits = [make_commit("Update Flint docs", ("docs/models.md",))]
        verdict, _ = us.decide_verdict(commits=commits, new_releases=[], new_tags=[])
        self.assertEqual(verdict, "WAIT")

    def test_parse_semver(self) -> None:
        self.assertEqual(us.parse_semver("1.8.2"), (1, 8, 2))
        self.assertEqual(us.parse_semver("1.0"), (1, 0, 0))
        self.assertEqual(us.parse_semver("v2.10.3"), (2, 10, 3))
        self.assertIsNone(us.parse_semver("nightly-2026"))

    def test_escape_issue_refs_and_demote_headings(self) -> None:
        self.assertEqual(us.escape_issue_refs("Fix crash (#1241) and #42"), "Fix crash (`#1241`) and `#42`")
        trimmed = us.trim_release_body("## Highlights\n- Item\n## Upgrade\nIgnore me")
        self.assertIn("#### Highlights", trimmed)
        self.assertNotIn("Ignore me", trimmed)


class GitAnalyzeTests(unittest.TestCase):
    def _git(self, repo: Path, *args: str) -> None:
        subprocess.run(
            ["git", "-C", str(repo), *args],
            check=True,
            capture_output=True,
            text=True,
        )

    def test_clean_conflicting_and_merge_commit_detection(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td)
            self._git(repo, "init", "-b", "main")
            self._git(repo, "config", "user.email", "test@example.com")
            self._git(repo, "config", "user.name", "Test")

            (repo / "runtime/model").mkdir(parents=True)
            (repo / "runtime/model/ExpertStore.cpp").write_text("int x = 1;\n")
            (repo / "docs").mkdir(parents=True)
            (repo / "docs/models.md").write_text("base\n")
            self._git(repo, "add", ".")
            self._git(repo, "commit", "-m", "base")
            self._git(repo, "tag", "1.8.2")

            # Fork custom branch edits ExpertStore.cpp
            self._git(repo, "checkout", "-b", "custom")
            (repo / "runtime/model/ExpertStore.cpp").write_text("int x = 2;\n")
            self._git(repo, "commit", "-am", "fork optimization")

            # Upstream adds a clean docs commit first
            self._git(repo, "checkout", "main")
            (repo / "docs/models.md").write_text("base\nupdated\n")
            self._git(repo, "commit", "-am", "Update docs (#1300)")

            report_clean = us.analyze(
                repo=repo,
                custom_ref="custom",
                upstream_ref="main",
                upstream_repo="incoai/splash",
                fetch_releases=False,
                token=None,
            )
            self.assertEqual(report_clean["commit_count"], 1)
            self.assertTrue(report_clean["clean_merge"])
            self.assertEqual(report_clean["conflict_files"], [])
            self.assertEqual(report_clean["verdict"], "WAIT")
            self.assertEqual(report_clean["base_tag"], "1.8.2")
            self.assertIn("`#1300`", report_clean["pr_body"])
            self.assertNotIn("(#1300)", report_clean["pr_body"])

            # Upstream merges a feature branch modifying ExpertStore.cpp via a real merge commit
            self._git(repo, "checkout", "-b", "feat-fix")
            (repo / "runtime/model/ExpertStore.cpp").write_text("int x = 99;\n")
            self._git(repo, "commit", "-am", "Fix ExpertStore stall")
            self._git(repo, "checkout", "main")
            self._git(
                repo,
                "merge",
                "--no-ff",
                "feat-fix",
                "-m",
                "Merge pull request #1350 from incoai/feat-fix\n\nFix ExpertStore stall",
            )
            self._git(repo, "tag", "1.8.3")

            report_conflict = us.analyze(
                repo=repo,
                custom_ref="custom",
                upstream_ref="main",
                upstream_repo="incoai/splash",
                fetch_releases=False,
                token=None,
            )
            self.assertEqual(report_conflict["commit_count"], 2)
            self.assertFalse(report_conflict["clean_merge"])
            self.assertEqual(report_conflict["conflict_files"], ["runtime/model/ExpertStore.cpp"])
            self.assertEqual(report_conflict["overlap_files"], ["runtime/model/ExpertStore.cpp"])
            self.assertEqual(report_conflict["new_tags"], ["1.8.3"])
            self.assertEqual(report_conflict["verdict"], "UPDATE RECOMMENDED")
            # Merge commit's touched file must be detected and classified!
            merge_commit = report_conflict["commits"][-1]
            self.assertIn("runtime/model/ExpertStore.cpp", merge_commit["files"])
            self.assertIn("Streamed experts / memory / vision", merge_commit["high_categories"])
            self.assertTrue(merge_commit["is_fix"])
            self.assertIn("upstream-release", report_conflict["pr_labels"])
            self.assertIn("workmac-update-recommended", report_conflict["pr_labels"])
            self.assertIn("merge-conflicts", report_conflict["pr_labels"])
            self.assertIn("Splash 1.8.3", report_conflict["pr_title"])
            self.assertIn("Check for Updates", report_conflict["pr_body"])


if __name__ == "__main__":
    unittest.main()
