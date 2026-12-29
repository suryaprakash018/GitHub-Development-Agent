"""Unit tests for synthesis generation, remediation, and dry-run execution harness."""

import subprocess
from unittest.mock import MagicMock, patch

import pytest

from agent.core.config import AppConfig
from agent.git.analyzer import TargetRepoAnalysis
from agent.git.commit_engine import SemanticCommitMessage
from agent.llm.base import LLMProvider
from agent.selection.models import TaskCandidate, TaskType
from agent.synthesis.executor import SynthesisExecutionHarness
from agent.synthesis.generator import TaskImplementationGenerator
from agent.synthesis.models import (
    ConciseRemediationPlan,
    FileFixDirective,
    GeneratedFile,
    ImplementationPlan,
    RemediationPlan,
)
from agent.synthesis.remediator import FailureRemediator


def test_generator_creates_plan():
    mock_llm = MagicMock(spec=LLMProvider)
    mock_plan = ImplementationPlan(
        task_id="task_01",
        summary="Test summary",
        files=[GeneratedFile(relative_path="src/a.py", content="x = 1\n", description="A")],
    )
    mock_llm.generate_structured.return_value = mock_plan

    generator = TaskImplementationGenerator(mock_llm)
    candidate = TaskCandidate(
        task_id="task_01",
        track_id="track_1",
        project_id="proj_1",
        milestone_id="ms_1",
        title="Title",
        description="Desc",
        task_type=TaskType.NEW_MODULE,
        target_files=["src/a.py"],
        rationale="Rationale",
    )

    plan = generator.generate_plan(candidate, TargetRepoAnalysis(target_path="mock"))
    assert plan.task_id == "task_01"
    assert len(plan.files) == 1
    assert plan.files[0].relative_path == "src/a.py"


def test_remediator_replaces_fixed_files():
    mock_llm = MagicMock(spec=LLMProvider)
    remediation_plan = RemediationPlan(
        attempt_number=1,
        diagnosis="Fixed variable name typo",
        fixed_files=[
            GeneratedFile(relative_path="src/a.py", content="x = 42\n", description="Fixed A")
        ],
    )
    mock_llm.generate_structured.return_value = remediation_plan

    remediator = FailureRemediator(mock_llm)
    candidate = TaskCandidate(
        task_id="task_01",
        track_id="track_1",
        project_id="proj_1",
        milestone_id="ms_1",
        title="Title",
        description="Desc",
        task_type=TaskType.NEW_MODULE,
        target_files=["src/a.py"],
        rationale="Rationale",
    )

    current_plan = ImplementationPlan(
        task_id="task_01",
        summary="Initial",
        files=[GeneratedFile(relative_path="src/a.py", content="x = 1\n", description="A")],
    )

    updated_plan, diagnosis = remediator.remediate(
        candidate, current_plan, "Error traceback", attempt_number=1
    )

    assert diagnosis == "Fixed variable name typo"
    assert updated_plan.files[0].content == "x = 42\n"


def test_synthesis_execution_harness_dry_run_rollback(monkeypatch, tmp_path):
    external_repo = tmp_path / "External-AI-Portfolio"
    external_repo.mkdir()

    # Initialize git repo in external_repo
    subprocess.run(["git", "init"], cwd=external_repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=external_repo, check=True)
    subprocess.run(["git", "config", "user.email", "test@test.com"], cwd=external_repo, check=True)

    init_file = external_repo / "init.txt"
    init_file.write_text("initial", encoding="utf-8")
    conftest = external_repo / "conftest.py"
    conftest.write_text("", encoding="utf-8")

    subprocess.run(["git", "add", "."], cwd=external_repo, check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=external_repo, check=True)

    config = AppConfig()
    config.repository.target_path = str(external_repo)
    config.operational_mode.dry_run = True

    # Mock LLM that returns a valid passing implementation plan
    mock_llm = MagicMock(spec=LLMProvider)
    mock_plan = ImplementationPlan(
        task_id="task_ds_01",
        summary="Valid module and passing test",
        files=[
            GeneratedFile(
                relative_path="src/module.py",
                content=(
                    "class Calculator:\n"
                    "    '''Production arithmetic kernel with validation.'''\n"
                    "    def add(self, a: float, b: float) -> float:\n"
                    "        '''Returns sum of numbers.'''\n"
                    "        return a + b\n\n"
                    "    def subtract(self, a: float, b: float) -> float:\n"
                    "        '''Returns difference of numbers.'''\n"
                    "        return a - b\n\n"
                    "    def multiply(self, a: float, b: float) -> float:\n"
                    "        '''Returns product of numbers.'''\n"
                    "        return a * b\n\n"
                    "    def divide(self, a: float, b: float) -> float:\n"
                    "        '''Returns quotient with zero division check.'''\n"
                    "        if b == 0:\n"
                    "            raise ValueError('Division by zero is not allowed.')\n"
                    "        return a / b\n"
                ),
                description="Calculator module",
            ),
            GeneratedFile(
                relative_path="tests/test_module.py",
                content=(
                    "import pytest\n"
                    "from src.module import Calculator\n\n"
                    "def test_calculator_operations():\n"
                    "    c = Calculator()\n"
                    "    assert c.add(10, 20) == 30\n"
                    "    assert c.subtract(20, 5) == 15\n"
                    "    assert c.multiply(3, 4) == 12\n"
                    "    assert c.divide(10, 2) == 5.0\n\n"
                    "def test_calculator_divide_by_zero():\n"
                    "    c = Calculator()\n"
                    "    with pytest.raises(ValueError, match='Division by zero'):\n"
                    "        c.divide(10, 0)\n"
                ),
                description="Calculator tests",
            ),
        ],
    )
    mock_remediation = RemediationPlan(
        attempt_number=1,
        diagnosis="Self-remediated test imports",
        fixed_files=mock_plan.files,
    )
    mock_commit = SemanticCommitMessage(
        subject="feat(data_science/proj_ds_01): implement calculator",
        body="Calculator arithmetic kernel",
        key_changes=["- Added Calculator class"],
        validation_summary="Pytest: 2 passed",
        footer="Milestone-ID: ms_01",
        formatted_message="feat(data_science/proj_ds_01): implement calculator\n\nCalculator arithmetic kernel",
    )

    def _mock_structured(prompt, schema=None, **kwargs):
        target_schema = schema or kwargs.get("schema")
        if target_schema in (RemediationPlan, ConciseRemediationPlan):
            return mock_remediation
        elif target_schema == SemanticCommitMessage:
            return mock_commit
        return mock_plan

    mock_llm.generate_structured.side_effect = _mock_structured

    harness = SynthesisExecutionHarness(config, mock_llm)

    candidate = TaskCandidate(
        task_id="task_ds_01",
        track_id="track_data_science",
        project_id="proj_ds_01",
        milestone_id="ms_01",
        title="Implement Calculator",
        description="Add calculator",
        task_type=TaskType.NEW_MODULE,
        target_files=["src/module.py"],
        test_files=["tests/test_module.py"],
        rationale="Clean math logic",
    )

    report = harness.execute_dry_run(candidate)

    assert report.decision == "APPROVED_FOR_COMMIT"
    assert report.test_result.success is True
    assert report.test_result.passed_count >= 1
    assert report.quality_gate_result.passed is True

    # CRITICAL DRY-RUN GUARANTEE: Check that created files were cleanly rolled back!
    assert not (external_repo / "src" / "module.py").exists()
    assert not (external_repo / "tests" / "test_module.py").exists()
    assert (external_repo / "init.txt").exists()


def test_concise_planning_schema_has_no_source_code_content():
    """Confirms ConciseImplementationPlan and PlannedFileSpec contain only metadata and no content field."""
    from agent.synthesis.models import ConciseImplementationPlan, PlannedFileSpec

    spec = PlannedFileSpec(
        relative_path="src/module.py",
        description="Core module architecture",
        key_symbols=["MyClass", "my_func"],
    )
    assert not hasattr(spec, "content")
    assert spec.key_symbols == ["MyClass", "my_func"]

    plan = ConciseImplementationPlan(
        task_id="task_01",
        summary="Concise architecture plan",
        files=[spec],
        expected_test_count=3,
    )
    assert not hasattr(plan, "content")
    assert len(plan.files) == 1
    # Check JSON serialization contains metadata only
    json_output = plan.model_dump_json()
    assert "src/module.py" in json_output
    assert "content" not in json_output


def test_two_stage_generator_plan_and_implement():
    """Confirms generator executes concise planning followed by single-file code synthesis."""
    from agent.synthesis.models import ConciseImplementationPlan, PlannedFileSpec

    mock_llm = MagicMock(spec=LLMProvider)
    mock_concise = ConciseImplementationPlan(
        task_id="task_ds_01",
        summary="Vectorized outlier detection architecture",
        files=[
            PlannedFileSpec(
                relative_path="src/outliers.py",
                description="Core detector module",
                key_symbols=["OutlierDetector"],
            ),
            PlannedFileSpec(
                relative_path="tests/test_outliers.py",
                description="Pytest test suite",
                key_symbols=["test_detect"],
            ),
        ],
        expected_test_count=2,
    )
    mock_llm.generate_structured.return_value = mock_concise
    mock_llm.generate_text.side_effect = [
        "```python\nclass OutlierDetector:\n    pass\n```",
        "```python\ndef test_detect():\n    assert True\n```",
    ]

    generator = TaskImplementationGenerator(mock_llm)
    candidate = TaskCandidate(
        task_id="task_ds_01",
        track_id="track_data_science",
        project_id="proj_ds_01",
        milestone_id="ms_01",
        title="Vectorized Outlier Detection",
        description="Detect outliers",
        task_type=TaskType.NEW_MODULE,
        target_files=["src/outliers.py"],
        test_files=["tests/test_outliers.py"],
        rationale="Vectorized IQR logic",
    )

    full_plan = generator.generate_plan(candidate, TargetRepoAnalysis(target_path="mock"))

    # Planning phase check
    mock_llm.generate_structured.assert_called_once()
    assert mock_llm.generate_structured.call_args[1]["schema"] == ConciseImplementationPlan

    # Implementation phase check
    assert mock_llm.generate_text.call_count == 2
    assert len(full_plan.files) == 2
    assert full_plan.files[0].relative_path == "src/outliers.py"
    assert "class OutlierDetector:" in full_plan.files[0].content
    assert full_plan.files[1].relative_path == "tests/test_outliers.py"
    assert "def test_detect():" in full_plan.files[1].content


def test_clean_code_content_strips_fences():
    """Confirms _clean_code_content correctly extracts code from markdown fences."""
    fenced_python = "```python\ndef hello() -> str:\n    return 'world'\n```"
    assert (
        TaskImplementationGenerator._clean_code_content(fenced_python)
        == "def hello() -> str:\n    return 'world'\n"
    )

    fenced_generic = "```\nx = 1\ny = 2\n```"
    assert TaskImplementationGenerator._clean_code_content(fenced_generic) == "x = 1\ny = 2\n"

    raw_code = "a = 10\nb = 20"
    assert TaskImplementationGenerator._clean_code_content(raw_code) == "a = 10\nb = 20\n"


def test_concise_remediation_schema_has_no_source_code_content():
    """Confirms ConciseRemediationPlan and FileFixDirective contain only metadata and instructions with zero code."""
    directive = FileFixDirective(
        relative_path="src/outliers.py",
        issue_summary="NameError on np.median",
        fix_instructions="Import numpy as np at top of file",
    )
    assert not hasattr(directive, "content")
    assert directive.relative_path == "src/outliers.py"
    assert directive.issue_summary == "NameError on np.median"
    assert directive.fix_instructions == "Import numpy as np at top of file"

    plan = ConciseRemediationPlan(
        attempt_number=1,
        diagnosis="Missing numpy import in outlier module",
        files_to_fix=[directive],
    )
    assert not hasattr(plan, "content")
    assert not hasattr(plan, "fixed_files")
    assert len(plan.files_to_fix) == 1

    json_str = plan.model_dump_json()
    assert "src/outliers.py" in json_str
    assert "Missing numpy import" in json_str
    # Verify no source code content field is serialized
    assert '"content"' not in json_str


def test_two_stage_remediator_flow():
    """Confirms FailureRemediator executes concise diagnosis followed by single-file code regeneration."""
    mock_llm = MagicMock(spec=LLMProvider)
    mock_concise_remediation = ConciseRemediationPlan(
        attempt_number=1,
        diagnosis="Fix ZeroDivisionError in divide function",
        files_to_fix=[
            FileFixDirective(
                relative_path="src/math.py",
                issue_summary="Unchecked division by zero",
                fix_instructions="Raise ValueError when divisor is zero",
            )
        ],
    )
    mock_llm.generate_structured.return_value = mock_concise_remediation
    mock_llm.generate_text.return_value = (
        "```python\ndef divide(a: float, b: float) -> float:\n"
        "    if b == 0:\n"
        "        raise ValueError('Division by zero')\n"
        "    return a / b\n```"
    )

    remediator = FailureRemediator(mock_llm)
    candidate = TaskCandidate(
        task_id="task_calc_01",
        track_id="track_1",
        project_id="proj_1",
        milestone_id="ms_1",
        title="Calculator Math",
        description="Math functions",
        task_type=TaskType.NEW_MODULE,
        target_files=["src/math.py"],
        rationale="Robust math",
    )
    current_plan = ImplementationPlan(
        task_id="task_calc_01",
        summary="Initial implementation",
        files=[
            GeneratedFile(
                relative_path="src/math.py",
                content="def divide(a, b):\n    return a / b\n",
                description="Math module",
            ),
            GeneratedFile(
                relative_path="tests/test_math.py",
                content="def test_divide(): assert True\n",
                description="Tests",
            ),
        ],
    )

    updated_plan, diagnosis = remediator.remediate(
        candidate=candidate,
        current_plan=current_plan,
        failure_log="ZeroDivisionError: division by zero",
        attempt_number=1,
    )

    # Stage 1 check
    mock_llm.generate_structured.assert_called_once()
    assert mock_llm.generate_structured.call_args[1]["schema"] == ConciseRemediationPlan

    # Stage 2 check
    mock_llm.generate_text.assert_called_once()
    assert diagnosis == "Fix ZeroDivisionError in divide function"
    assert len(updated_plan.files) == 2

    # Modified file was updated and fences stripped
    math_file = next(f for f in updated_plan.files if f.relative_path == "src/math.py")
    assert "raise ValueError('Division by zero')" in math_file.content
    assert "```" not in math_file.content

    # Unmodified file was preserved
    test_file = next(f for f in updated_plan.files if f.relative_path == "tests/test_math.py")
    assert test_file.content == "def test_divide(): assert True\n"


def test_two_stage_remediator_empty_files_to_fix():
    """Confirms FailureRemediator handles empty files_to_fix gracefully without error."""
    mock_llm = MagicMock(spec=LLMProvider)
    mock_concise = ConciseRemediationPlan(
        attempt_number=1,
        diagnosis="Transient environment hiccup, no file changes needed",
        files_to_fix=[],
    )
    mock_llm.generate_structured.return_value = mock_concise

    remediator = FailureRemediator(mock_llm)
    candidate = TaskCandidate(
        task_id="task_01",
        track_id="t1",
        project_id="p1",
        milestone_id="m1",
        title="Task",
        description="Desc",
        task_type=TaskType.NEW_MODULE,
        target_files=["src/a.py"],
        rationale="Rationale",
    )
    current_plan = ImplementationPlan(
        task_id="task_01",
        summary="Summary",
        files=[GeneratedFile(relative_path="src/a.py", content="x = 1\n", description="A")],
    )

    updated_plan, diagnosis = remediator.remediate(
        candidate=candidate,
        current_plan=current_plan,
        failure_log="Transient error",
        attempt_number=1,
    )

    assert diagnosis == "Transient environment hiccup, no file changes needed"
    assert len(updated_plan.files) == 1
    assert updated_plan.files[0].content == "x = 1\n"
    mock_llm.generate_text.assert_not_called()


def test_synthesis_execution_harness_dry_run_rollback_cleans_auxiliary_files(tmp_path):
    """Confirms dry-run rollback cleanly unlinks auxiliary planned files like package __init__.py not listed in candidate target_files."""
    external_repo = tmp_path / "External-AI-Portfolio"
    external_repo.mkdir()

    subprocess.run(["git", "init"], cwd=external_repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=external_repo, check=True)
    subprocess.run(["git", "config", "user.email", "test@test.com"], cwd=external_repo, check=True)

    init_file = external_repo / "init.txt"
    init_file.write_text("initial", encoding="utf-8")
    conftest = external_repo / "conftest.py"
    conftest.write_text("", encoding="utf-8")

    subprocess.run(["git", "add", "."], cwd=external_repo, check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=external_repo, check=True)

    config = AppConfig()
    config.repository.target_path = str(external_repo)
    config.operational_mode.dry_run = True

    mock_llm = MagicMock(spec=LLMProvider)
    # Plan has an auxiliary __init__.py not in candidate.target_files
    mock_plan = ImplementationPlan(
        task_id="task_aux_01",
        summary="Plan with package init",
        files=[
            GeneratedFile(
                relative_path="src/pkg/__init__.py",
                content='"""Package init."""\n',
                description="Package init",
            ),
            GeneratedFile(
                relative_path="src/pkg/mod.py",
                content=(
                    "def add(a: int, b: int) -> int:\n    '''Add numbers.'''\n    return a + b\n"
                ),
                description="Mod",
            ),
            GeneratedFile(
                relative_path="tests/test_mod.py",
                content=(
                    "from src.pkg.mod import add\n\ndef test_add():\n    assert add(1, 2) == 3\n"
                ),
                description="Tests",
            ),
        ],
    )
    mock_commit = SemanticCommitMessage(
        subject="feat(pkg): add mod",
        body="Body",
        key_changes=["- mod added"],
        validation_summary="Pytest: 1 passed",
        footer="Milestone: ms_01",
        formatted_message="feat(pkg): add mod\n\nBody",
    )

    def _mock_structured(prompt, schema=None, **kwargs):
        target_schema = schema or kwargs.get("schema")
        if target_schema == SemanticCommitMessage:
            return mock_commit
        return mock_plan

    mock_llm.generate_structured.side_effect = _mock_structured

    harness = SynthesisExecutionHarness(config, mock_llm)
    # Candidate only lists mod.py and test_mod.py, NOT pkg/__init__.py
    candidate = TaskCandidate(
        task_id="task_aux_01",
        track_id="t1",
        project_id="p1",
        milestone_id="m1",
        title="Add Mod",
        description="Add mod",
        task_type=TaskType.NEW_MODULE,
        target_files=["src/pkg/mod.py"],
        test_files=["tests/test_mod.py"],
        rationale="Rationale",
    )

    report = harness.execute_dry_run(candidate)
    assert report.decision in ("APPROVED_FOR_COMMIT", "REJECTED_BY_QUALITY_GATE")

    # CRITICAL: Verify the auxiliary __init__.py AND its directory were completely rolled back!
    assert not (external_repo / "src" / "pkg" / "__init__.py").exists()
    assert not (external_repo / "src" / "pkg" / "mod.py").exists()
    assert not (external_repo / "src" / "pkg").exists()
    assert not (external_repo / "src").exists()
    assert (external_repo / "init.txt").exists()


def test_dry_run_rollback_preserves_pre_existing_untracked_files(tmp_path):
    """Confirms dry-run rollback preserves pre-existing untracked files while removing generated files."""
    external_repo = tmp_path / "External-AI-Portfolio"
    external_repo.mkdir()

    subprocess.run(["git", "init"], cwd=external_repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=external_repo, check=True)
    subprocess.run(["git", "config", "user.email", "test@test.com"], cwd=external_repo, check=True)

    init_file = external_repo / "init.txt"
    init_file.write_text("tracked content", encoding="utf-8")
    gitignore = external_repo / ".gitignore"
    gitignore.write_text("user_notes.txt\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=external_repo, check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=external_repo, check=True)

    # Pre-existing untracked user file (ignored by Git, so worktree is safe to operate)
    untracked_user_file = external_repo / "user_notes.txt"
    untracked_user_file.write_text("my notes", encoding="utf-8")

    config = AppConfig()
    config.repository.target_path = str(external_repo)
    config.operational_mode.dry_run = True

    mock_llm = MagicMock(spec=LLMProvider)
    mock_plan = ImplementationPlan(
        task_id="task_01",
        summary="Plan",
        files=[
            GeneratedFile(
                relative_path="src/generated.py",
                content="x = 42\n",
                description="Gen",
            ),
            GeneratedFile(
                relative_path="src/__init__.py",
                content="",
                description="Init",
            ),
        ],
    )
    mock_llm.generate_structured.return_value = mock_plan

    harness = SynthesisExecutionHarness(config, mock_llm)
    candidate = TaskCandidate(
        task_id="task_01",
        track_id="t1",
        project_id="p1",
        milestone_id="m1",
        title="Task",
        description="Desc",
        task_type=TaskType.NEW_MODULE,
        target_files=["src/generated.py"],
        rationale="Rationale",
    )

    harness.execute_dry_run(candidate)

    # Generated files must be cleaned
    assert not (external_repo / "src" / "generated.py").exists()
    assert not (external_repo / "src" / "__init__.py").exists()
    assert not (external_repo / "src").exists()

    # Pre-existing untracked and tracked files must be preserved exactly
    assert untracked_user_file.exists()
    assert untracked_user_file.read_text(encoding="utf-8") == "my notes"
    assert init_file.exists()
    assert init_file.read_text(encoding="utf-8") == "tracked content"


def test_dry_run_rollback_restores_modified_tracked_files(tmp_path):
    """Confirms dry-run rollback restores tracked files modified during synthesis to their exact original bytes."""
    external_repo = tmp_path / "External-AI-Portfolio"
    external_repo.mkdir()

    subprocess.run(["git", "init"], cwd=external_repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=external_repo, check=True)
    subprocess.run(["git", "config", "user.email", "test@test.com"], cwd=external_repo, check=True)

    src_dir = external_repo / "src"
    src_dir.mkdir()
    existing_file = src_dir / "existing.py"
    original_content = "ORIGINAL_VERSION = 1\n"
    existing_file.write_text(original_content, encoding="utf-8")

    subprocess.run(["git", "add", "."], cwd=external_repo, check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=external_repo, check=True)

    config = AppConfig()
    config.repository.target_path = str(external_repo)
    config.operational_mode.dry_run = True

    mock_llm = MagicMock(spec=LLMProvider)
    # Plan overwrites existing.py and creates a new file
    mock_plan = ImplementationPlan(
        task_id="task_mod_01",
        summary="Plan modifying existing file",
        files=[
            GeneratedFile(
                relative_path="src/existing.py",
                content="MODIFIED_VERSION = 2\n",
                description="Modified existing file",
            ),
            GeneratedFile(
                relative_path="src/new_helper.py",
                content="def helper(): pass\n",
                description="New helper",
            ),
        ],
    )
    mock_llm.generate_structured.return_value = mock_plan

    harness = SynthesisExecutionHarness(config, mock_llm)
    candidate = TaskCandidate(
        task_id="task_mod_01",
        track_id="t1",
        project_id="p1",
        milestone_id="m1",
        title="Modify Existing",
        description="Desc",
        task_type=TaskType.NEW_MODULE,
        target_files=["src/existing.py"],
        rationale="Rationale",
    )

    harness.execute_dry_run(candidate)

    # Existing file must be restored to its exact original content
    assert existing_file.exists()
    assert existing_file.read_text(encoding="utf-8") == original_content

    # Newly created file must be removed
    assert not (src_dir / "new_helper.py").exists()


def test_dry_run_rollback_on_execution_exception(tmp_path):
    """Confirms rollback executes and removes newly created files even if an exception occurs during dry-run."""
    external_repo = tmp_path / "External-AI-Portfolio"
    external_repo.mkdir()

    subprocess.run(["git", "init"], cwd=external_repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=external_repo, check=True)
    subprocess.run(["git", "config", "user.email", "test@test.com"], cwd=external_repo, check=True)

    init_file = external_repo / "init.txt"
    init_file.write_text("stable", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=external_repo, check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=external_repo, check=True)

    config = AppConfig()
    config.repository.target_path = str(external_repo)
    config.operational_mode.dry_run = True

    mock_llm = MagicMock(spec=LLMProvider)
    mock_plan = ImplementationPlan(
        task_id="task_err_01",
        summary="Plan before exception",
        files=[
            GeneratedFile(
                relative_path="src/pkg/crash.py",
                content="crash_code = True\n",
                description="Crash file",
            ),
            GeneratedFile(
                relative_path="src/pkg/__init__.py",
                content="",
                description="Init",
            ),
        ],
    )
    mock_llm.generate_structured.return_value = mock_plan

    harness = SynthesisExecutionHarness(config, mock_llm)
    candidate = TaskCandidate(
        task_id="task_err_01",
        track_id="t1",
        project_id="p1",
        milestone_id="m1",
        title="Error Task",
        description="Desc",
        task_type=TaskType.NEW_MODULE,
        target_files=["src/pkg/crash.py"],
        rationale="Rationale",
    )

    # Force an exception during test running after files are written
    with (
        patch.object(
            harness.test_runner,
            "run_tests",
            side_effect=RuntimeError("Subprocess failed abnormally"),
        ),
        pytest.raises(RuntimeError, match="Subprocess failed abnormally"),
    ):
        harness.execute_dry_run(candidate)

    # Dry-run finally block must have cleaned up the generated files and directories!
    assert not (external_repo / "src" / "pkg" / "crash.py").exists()
    assert not (external_repo / "src" / "pkg" / "__init__.py").exists()
    assert not (external_repo / "src" / "pkg").exists()
    assert not (external_repo / "src").exists()
    assert init_file.exists()
    assert init_file.read_text(encoding="utf-8") == "stable"


def test_dry_run_rollback_cleans_both_init_files_and_empty_dirs(tmp_path):
    """Regression test reproducing the exact CLI scenario:
    LLM plan generates both src/data_science/ds_01_feature_eng/__init__.py and
    tests/data_science/ds_01_feature_eng/__init__.py alongside module and test files.
    Rollback must cleanly unlink both __init__.py files, remove empty directories,
    and leave git status --porcelain completely clean so no GitSafetyError occurs on subsequent runs.
    """
    from agent.git.client import GitClient

    external_repo = tmp_path / "model-forge-mock"
    external_repo.mkdir()

    subprocess.run(["git", "init"], cwd=external_repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Test Author"], cwd=external_repo, check=True)
    subprocess.run(
        ["git", "config", "user.email", "test@domain.local"], cwd=external_repo, check=True
    )
    subprocess.run(
        ["git", "checkout", "-B", "main"], cwd=external_repo, check=True, capture_output=True
    )

    # Replicate model-forge initial tracked files
    (external_repo / "README.md").write_text("# Model Forge\n", encoding="utf-8")
    (external_repo / "pyproject.toml").write_text(
        "[project]\nname = 'model-forge'\nversion = '0.1.0'\n\n[tool.pytest.ini_options]\npythonpath = ['.']\n",
        encoding="utf-8",
    )
    (external_repo / ".gitignore").write_text(".pytest_cache\n__pycache__\n", encoding="utf-8")

    subprocess.run(["git", "add", "."], cwd=external_repo, check=True)
    subprocess.run(["git", "commit", "-m", "chore: bootstrap"], cwd=external_repo, check=True)

    config = AppConfig()
    config.repository.target_path = str(external_repo)
    config.operational_mode.dry_run = True

    mock_llm = MagicMock(spec=LLMProvider)
    # Plan includes both __init__.py files, exactly matching task_ms_ds_01_01
    mock_plan = ImplementationPlan(
        task_id="task_ms_ds_01_01",
        summary="Vectorized outlier detection with package inits",
        files=[
            GeneratedFile(
                relative_path="src/data_science/ds_01_feature_eng/__init__.py",
                content='"""Package init."""\nfrom .ds_01_01 import OutlierDetector\n__all__ = ["OutlierDetector"]\n',
                description="Package init",
            ),
            GeneratedFile(
                relative_path="src/data_science/ds_01_feature_eng/ds_01_01.py",
                content=(
                    "class OutlierDetector:\n"
                    "    def detect_iqr(self, values: list[float]) -> list[bool]:\n"
                    "        return [v > 100.0 for v in values]\n"
                ),
                description="Core module",
            ),
            GeneratedFile(
                relative_path="tests/data_science/ds_01_feature_eng/__init__.py",
                content='"""Test package init."""\n__all__ = []\n',
                description="Test package init",
            ),
            GeneratedFile(
                relative_path="tests/data_science/ds_01_feature_eng/test_ds_01_01.py",
                content=(
                    "from src.data_science.ds_01_feature_eng import OutlierDetector\n\n"
                    "def test_outlier():\n"
                    "    detector = OutlierDetector()\n"
                    "    assert detector.detect_iqr([1.0, 150.0]) == [False, True]\n"
                ),
                description="Tests",
            ),
        ],
    )
    mock_commit = SemanticCommitMessage(
        subject="feat(data_science): implement outlier detection",
        body="Body",
        key_changes=["- Added OutlierDetector"],
        validation_summary="Pytest: 1 passed",
        footer="Milestone: ms_ds_01_01",
        formatted_message="feat(data_science): implement outlier detection\n\nBody",
    )

    def _mock_structured(prompt, schema=None, **kwargs):
        target_schema = schema or kwargs.get("schema")
        if target_schema == SemanticCommitMessage:
            return mock_commit
        return mock_plan

    mock_llm.generate_structured.side_effect = _mock_structured

    harness = SynthesisExecutionHarness(config, mock_llm)
    candidate = TaskCandidate(
        task_id="task_ms_ds_01_01",
        track_id="track_data_science",
        project_id="proj_ds_01",
        milestone_id="ms_01",
        title="Implement Vectorized Outlier Detection",
        description="Vectorized Outlier Detection",
        task_type=TaskType.NEW_MODULE,
        target_files=["src/data_science/ds_01_feature_eng/ds_01_01.py"],
        test_files=["tests/data_science/ds_01_feature_eng/test_ds_01_01.py"],
        rationale="Kernel",
    )

    report = harness.execute_dry_run(candidate)
    assert report.decision in ("APPROVED_FOR_COMMIT", "REJECTED_BY_QUALITY_GATE")

    # Verify BOTH __init__.py files are completely removed
    assert not (
        external_repo / "src" / "data_science" / "ds_01_feature_eng" / "__init__.py"
    ).exists()
    assert not (
        external_repo / "tests" / "data_science" / "ds_01_feature_eng" / "__init__.py"
    ).exists()
    assert not (
        external_repo / "src" / "data_science" / "ds_01_feature_eng" / "ds_01_01.py"
    ).exists()
    assert not (
        external_repo / "tests" / "data_science" / "ds_01_feature_eng" / "test_ds_01_01.py"
    ).exists()

    # Verify created directories are removed
    assert not (external_repo / "src").exists()
    assert not (external_repo / "tests").exists()

    # Verify worktree is completely clean
    status_out = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=external_repo,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    assert status_out == ""

    # Verify Git safety guard passes on subsequent run without GitSafetyError
    git_client = GitClient(external_repo, config)
    git_client.assert_clean_worktree()


def test_remediator_discards_out_of_scope_files():
    """Confirms FailureRemediator discards out-of-scope directives like pyproject.toml."""
    mock_llm = MagicMock(spec=LLMProvider)
    mock_concise = ConciseRemediationPlan(
        attempt_number=1,
        diagnosis="Misconfigured pyproject.toml coverage flag",
        files_to_fix=[
            FileFixDirective(
                relative_path="pyproject.toml",
                issue_summary="Remove coverage flag",
                fix_instructions="Delete --cov",
            ),
            FileFixDirective(
                relative_path="src/module.py",
                issue_summary="Fix assertion",
                fix_instructions="Update return value",
            ),
        ],
    )
    mock_llm.generate_structured.return_value = mock_concise
    mock_llm.generate_text.return_value = "def valid(): return 42\n"

    candidate = TaskCandidate(
        task_id="task_01",
        track_id="t1",
        project_id="p1",
        milestone_id="m1",
        title="Task",
        description="Desc",
        task_type=TaskType.NEW_MODULE,
        target_files=["src/module.py"],
        test_files=["tests/test_module.py"],
        rationale="Rationale",
    )
    current_plan = ImplementationPlan(
        task_id="task_01",
        summary="Summary",
        files=[
            GeneratedFile(relative_path="src/module.py", content="x = 1\n", description="Mod"),
            GeneratedFile(
                relative_path="tests/test_module.py", content="test = 1\n", description="Test"
            ),
        ],
    )

    remediator = FailureRemediator(mock_llm)
    updated_plan, diagnosis = remediator.remediate(
        candidate=candidate,
        current_plan=current_plan,
        failure_log="pytest error: unrecognized arguments: --cov=src",
        attempt_number=1,
    )

    # pyproject.toml was discarded; only src/module.py was remediated
    plan_paths = [f.relative_path for f in updated_plan.files]
    assert "pyproject.toml" not in plan_paths
    assert "src/module.py" in plan_paths
    # generate_text was called only once (for src/module.py, not pyproject.toml)
    assert mock_llm.generate_text.call_count == 1
