"""Synthesis execution harness managing implementation, remediation, quality gating, and dry-run rollback."""

import contextlib
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import BaseModel, Field

from agent.core.config import AppConfig
from agent.git.analyzer import TargetRepoAnalyzer
from agent.git.commit_engine import SemanticCommitEngine, SemanticCommitMessage
from agent.llm.base import LLMProvider
from agent.selection.models import TaskCandidate
from agent.synthesis.generator import TaskImplementationGenerator
from agent.synthesis.models import ImplementationPlan
from agent.synthesis.remediator import FailureRemediator
from agent.utils.logger import setup_logger
from agent.utils.security import validate_file_containment
from agent.validation.linter import LinterRunner, LintRunResult
from agent.validation.quality_gate import QualityGate, QualityGateResult
from agent.validation.test_runner import TestRunner, TestRunResult

logger = setup_logger("agent.synthesis.executor")


@dataclass
class TargetRepoSnapshot:
    """Complete pre-execution snapshot of target repository tracked, untracked, and directory state."""

    tracked_files: set[str] = field(default_factory=set)
    untracked_files: set[str] = field(default_factory=set)
    file_contents: dict[str, bytes] = field(default_factory=dict)
    existing_dirs: set[str] = field(default_factory=set)


class DryRunExecutionReport(BaseModel):
    """Complete diagnostic report of a dry-run synthesis execution."""

    task_id: str
    task_title: str
    target_files: list[str]
    test_files: list[str]
    proposed_plan: ImplementationPlan
    test_result: TestRunResult
    lint_result: LintRunResult
    quality_gate_result: QualityGateResult
    remediation_attempts: list[str] = Field(default_factory=list)
    git_diff: str = ""
    decision: str = "PENDING"
    explanation: str = ""
    proposed_commit_message: SemanticCommitMessage | None = None


class SynthesisExecutionHarness:
    """Orchestrates code generation, validation, closed-loop remediation, and dry-run isolation."""

    def __init__(
        self,
        config: AppConfig,
        llm_provider: LLMProvider,
    ) -> None:
        self.config = config
        self.target_path = config.get_validated_target_path()
        self.llm = llm_provider
        self.generator = TaskImplementationGenerator(llm_provider)
        self.remediator = FailureRemediator(llm_provider)
        self.test_runner = TestRunner(self.target_path)
        self.linter_runner = LinterRunner(self.target_path)
        self.quality_gate = QualityGate(config.quality_gate)
        self.analyzer = TargetRepoAnalyzer(self.target_path)

    def execute_dry_run(self, candidate: TaskCandidate) -> DryRunExecutionReport:
        """Executes full synthesis, testing, and remediation in DRY_RUN mode, then restores the target repo."""
        logger.info(f"Starting dry-run execution harness for task '{candidate.task_id}'...")

        # Step 1: Enforce clean worktree safety
        self.analyzer.assert_safe_to_operate()
        analysis = self.analyzer.analyze()

        # Step 2: Record comprehensive initial repository state (tracked, untracked, directories)
        snapshot = self._create_repository_snapshot()
        applied_paths: set[Path] = set()

        remediation_diagnoses: list[str] = []
        git_diff_output = ""

        try:
            # Step 3: Synthesize implementation plan
            plan = self.generator.generate_plan(candidate, analysis)

            # Step 4: Apply files temporarily to disk
            applied_paths.update(self._apply_plan_files(plan))

            # Format files
            self.linter_runner.format_files([f.relative_path for f in plan.files])
            self._sync_plan_from_disk(plan)

            # Step 5: Initial validation run
            lint_res = self.linter_runner.run_linter([f.relative_path for f in plan.files])
            test_res = self.test_runner.run_tests(
                candidate.test_files if candidate.test_files else None
            )

            # Step 6: Closed-loop remediation if test or lint failed
            attempt = 0
            max_retries = self.config.operational_mode.max_retries
            while (
                (candidate.test_files and not test_res.success) or not lint_res.success
            ) and attempt < max_retries:
                attempt += 1
                failure_parts: list[str] = []
                if not test_res.success:
                    failure_parts.append(
                        f"TEST FAILURES:\n{test_res.failure_summary or test_res.stdout}"
                    )
                if not lint_res.success:
                    failure_parts.append(f"LINT FAILURES:\n{lint_res.output[:1200]}")
                failure_summary = "\n\n".join(failure_parts) + "\n"
                logger.warning(
                    f"Validation failed on attempt {attempt}. Triggering auto-remediator..."
                )

                plan, diagnosis = self.remediator.remediate(
                    candidate, plan, failure_summary, attempt
                )
                remediation_diagnoses.append(f"Attempt {attempt}: {diagnosis}")

                # Re-apply fixed files and track newly touched paths
                applied_paths.update(self._apply_plan_files(plan))
                self.linter_runner.format_files([f.relative_path for f in plan.files])
                self._sync_plan_from_disk(plan)

                # Re-run validation
                lint_res = self.linter_runner.run_linter([f.relative_path for f in plan.files])
                test_res = self.test_runner.run_tests(
                    candidate.test_files if candidate.test_files else None
                )

            # Step 7: Evaluate Quality Gate
            qg_result = self.quality_gate.evaluate(
                candidate=candidate,
                plan=plan,
                test_result=test_res,
                lint_result=lint_res,
                target_path=self.target_path,
            )

            # Step 8: Capture Git Diff
            git_diff_output = self._capture_git_diff()

            decision = "APPROVED_FOR_COMMIT" if qg_result.passed else "REJECTED_BY_QUALITY_GATE"
            explanation = (
                "Proposed work satisfied all tests, linting, and quality gate standards."
                if qg_result.passed
                else f"Quality gate rejected changes: {'; '.join(qg_result.rejection_reasons)}"
            )

            # Step 9: Generate Semantic Commit Message if approved
            proposed_commit_msg = None
            if qg_result.passed:
                commit_engine = SemanticCommitEngine(self.llm)
                proposed_commit_msg = commit_engine.generate_commit_message(
                    candidate=candidate,
                    plan=plan,
                    diff=git_diff_output,
                    test_result=test_res,
                    lint_result=lint_res,
                    quality_score=qg_result.score,
                )

            return DryRunExecutionReport(
                task_id=candidate.task_id,
                task_title=candidate.title,
                target_files=candidate.target_files,
                test_files=candidate.test_files,
                proposed_plan=plan,
                test_result=test_res,
                lint_result=lint_res,
                quality_gate_result=qg_result,
                remediation_attempts=remediation_diagnoses,
                git_diff=git_diff_output,
                decision=decision,
                explanation=explanation,
                proposed_commit_message=proposed_commit_msg,
            )

        finally:
            # Step 9: DRY_RUN Guarantees -> Always rollback target repository to initial state!
            logger.info(
                "Executing dry-run rollback to restore target repository to pristine state..."
            )
            self._rollback(snapshot, applied_paths)

    def _create_repository_snapshot(self) -> TargetRepoSnapshot:
        """Captures complete pre-execution snapshot of tracked, untracked, and directory state."""
        ignore_dirs = {".git"}
        tracked: set[str] = set()
        untracked: set[str] = set()
        file_contents: dict[str, bytes] = {}
        existing_dirs: set[str] = set()

        if not self.target_path.exists():
            return TargetRepoSnapshot()

        # 1. Query Git for tracked files if .git exists
        git_dir = self.target_path / ".git"
        if git_dir.is_dir():
            try:
                res = subprocess.run(
                    ["git", "ls-files"],
                    cwd=self.target_path,
                    capture_output=True,
                    text=True,
                    timeout=5,
                )
                if res.returncode == 0:
                    tracked = {line.strip() for line in res.stdout.splitlines() if line.strip()}
            except Exception as e:
                logger.warning(f"Error querying git ls-files for snapshot: {e}")

        # 2. Record every existing file and directory on disk (excluding .git)
        for p in self.target_path.rglob("*"):
            try:
                rel_parts = set(p.relative_to(self.target_path).parts)
            except ValueError:
                continue
            if rel_parts & ignore_dirs:
                continue

            rel_str = p.relative_to(self.target_path).as_posix()
            if p.is_dir():
                existing_dirs.add(rel_str)
            elif p.is_file():
                try:
                    file_contents[rel_str] = p.read_bytes()
                except Exception as e:
                    logger.warning(f"Failed to read file '{rel_str}' during snapshot: {e}")
                if rel_str not in tracked:
                    untracked.add(rel_str)

        return TargetRepoSnapshot(
            tracked_files=tracked,
            untracked_files=untracked,
            file_contents=file_contents,
            existing_dirs=existing_dirs,
        )

    def _snapshot_target_files(self, relative_files: list[str]) -> dict[str, str | None]:
        """Legacy helper snapshotting current content of specific files (or None if nonexistent)."""
        snapshot: dict[str, str | None] = {}
        for rel in relative_files:
            abs_p = self.target_path / rel
            if abs_p.is_file():
                try:
                    snapshot[rel] = abs_p.read_text(encoding="utf-8")
                except Exception:
                    snapshot[rel] = None
            else:
                snapshot[rel] = None
        return snapshot

    def _apply_plan_files(self, plan: ImplementationPlan) -> list[Path]:
        """Safely writes plan files to the target repository, enforcing containment boundaries."""
        created_paths: list[Path] = []
        for gen_file in plan.files:
            target_file_path = validate_file_containment(gen_file.relative_path, self.target_path)
            target_file_path.parent.mkdir(parents=True, exist_ok=True)
            target_file_path.write_text(gen_file.content, encoding="utf-8")
            created_paths.append(target_file_path)
        return created_paths

    def _sync_plan_from_disk(self, plan: ImplementationPlan) -> None:
        """Synchronizes plan.files in-memory content with formatted files on disk."""
        for gen_file in plan.files:
            p = self.target_path / gen_file.relative_path
            if p.is_file():
                try:
                    gen_file.content = p.read_text(encoding="utf-8")
                except Exception as e:
                    logger.warning(f"Failed to read formatted file '{p}': {e}")

    def _capture_git_diff(self) -> str:
        """Captures `git diff` or unstaged changes in target repository."""
        try:
            res = subprocess.run(
                ["git", "diff"],
                cwd=self.target_path,
                capture_output=True,
                text=True,
                timeout=5,
            )
            diff = res.stdout.strip()
            if not diff:
                # If newly created files are untracked, show status summary
                status_res = subprocess.run(
                    ["git", "status", "--short"],
                    cwd=self.target_path,
                    capture_output=True,
                    text=True,
                    timeout=5,
                )
                return f"[Untracked files created]:\n{status_res.stdout.strip()}"
            return diff
        except Exception as e:
            return f"[Error capturing diff: {e}]"

    def _rollback(
        self,
        snapshot: TargetRepoSnapshot | dict[str, str | None],
        applied_paths: set[Path] | list[Path] | None = None,
    ) -> None:
        """Restores target repository to exact pre-execution state, preserving pre-existing user files.

        Never invokes unrestricted `git clean -fd` or `git reset --hard`.
        Operates selectively using fine-grained filesystem comparisons against the pre-execution snapshot.
        """
        if not self.target_path.exists():
            return

        # Backward compatibility for legacy tests or calls passing dict[str, str | None]
        repo_snapshot: TargetRepoSnapshot
        if isinstance(snapshot, dict):
            contents = {
                k: (v.encode("utf-8") if isinstance(v, str) else v)
                for k, v in snapshot.items()
                if v is not None
            }
            repo_snapshot = TargetRepoSnapshot(file_contents=contents)
        else:
            repo_snapshot = snapshot

        ignore_dirs = {".git"}

        # 1. First remove any files tracked in applied_paths that were not present before execution
        if applied_paths:
            for p in applied_paths:
                if p.is_file():
                    try:
                        rel_str = p.relative_to(self.target_path).as_posix()
                        if rel_str not in repo_snapshot.file_contents:
                            p.unlink()
                            logger.debug(f"Rollback: removed applied file '{rel_str}'")
                    except Exception as e:
                        logger.warning(f"Rollback: error removing applied file '{p}': {e}")

        # 2. Comprehensively remove any file on disk that was not present before execution
        for p in list(self.target_path.rglob("*")):
            try:
                rel_parts = set(p.relative_to(self.target_path).parts)
            except ValueError:
                continue
            if rel_parts & ignore_dirs:
                continue

            if p.is_file():
                rel_str = p.relative_to(self.target_path).as_posix()
                if rel_str not in repo_snapshot.file_contents:
                    try:
                        p.unlink()
                        logger.debug(f"Rollback: removed newly created file '{rel_str}'")
                    except Exception as e:
                        logger.warning(f"Rollback: error removing file '{p}': {e}")

        # 3. Clean bytecode, test, and linter caches created during execution if not pre-existing
        for pycache_dir in self.target_path.glob("**/__pycache__"):
            rel_str = pycache_dir.relative_to(self.target_path).as_posix()
            if rel_str not in repo_snapshot.existing_dirs:
                with contextlib.suppress(Exception):
                    shutil.rmtree(pycache_dir, ignore_errors=True)

        for cache_name in (".pytest_cache", ".ruff_cache", ".mypy_cache"):
            cache_path = self.target_path / cache_name
            if cache_path.is_dir() and cache_name not in repo_snapshot.existing_dirs:
                with contextlib.suppress(Exception):
                    shutil.rmtree(cache_path, ignore_errors=True)

        for cov_file in self.target_path.glob(".coverage*"):
            rel_str = cov_file.relative_to(self.target_path).as_posix()
            if rel_str not in repo_snapshot.file_contents:
                with contextlib.suppress(Exception):
                    cov_file.unlink()

        # 4. Clean empty directories created during execution (bottom-up from deepest paths)
        current_dirs = sorted(
            [
                d
                for d in self.target_path.rglob("*")
                if d.is_dir() and ".git" not in set(d.relative_to(self.target_path).parts)
            ],
            key=lambda d: len(d.parts),
            reverse=True,
        )
        for d in current_dirs:
            rel_str = d.relative_to(self.target_path).as_posix()
            if rel_str not in repo_snapshot.existing_dirs:
                try:
                    if not any(d.iterdir()):
                        d.rmdir()
                        logger.debug(f"Rollback: removed empty created directory '{rel_str}'")
                except Exception as e:
                    logger.warning(f"Rollback: error removing directory '{d}': {e}")

        # 5. Restore pre-existing files changed or deleted during execution
        for rel_str, orig_bytes in repo_snapshot.file_contents.items():
            p = self.target_path / rel_str
            if not p.exists():
                try:
                    p.parent.mkdir(parents=True, exist_ok=True)
                    p.write_bytes(orig_bytes)
                    logger.debug(f"Rollback: restored missing pre-existing file '{rel_str}'")
                except Exception as e:
                    logger.warning(f"Rollback: error re-creating file '{p}': {e}")
            else:
                try:
                    current_bytes = p.read_bytes()
                    if current_bytes != orig_bytes:
                        p.write_bytes(orig_bytes)
                        logger.debug(f"Rollback: restored modified file '{rel_str}'")
                except Exception as e:
                    logger.warning(f"Rollback: error restoring file '{p}': {e}")
