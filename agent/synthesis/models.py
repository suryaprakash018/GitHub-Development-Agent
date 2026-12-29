"""Data models for code synthesis, implementation plans, and auto-remediation."""

from pydantic import BaseModel, Field


class GeneratedFile(BaseModel):
    """A single generated or modified file specification."""

    relative_path: str = Field(
        description="Relative file path within the target repository, e.g., 'src/data_science/outliers.py'"
    )
    content: str = Field(
        description="Complete, syntactically valid source code or test content (no placeholders, no ellipses)"
    )
    description: str = Field(
        description="Explanation of what was implemented or modified in this file"
    )


class ImplementationPlan(BaseModel):
    """Comprehensive implementation plan containing code modules and test suites."""

    task_id: str = Field(description="The task ID being implemented")
    summary: str = Field(description="High-level engineering summary of the changes")
    files: list[GeneratedFile] = Field(
        description="List of files to create or modify, including functional code and tests"
    )
    expected_test_count: int = Field(
        default=3, description="Estimated number of unit tests implemented in the test files"
    )


class RemediationPlan(BaseModel):
    """Scoped remediation plan produced in response to test or linting diagnostics."""

    attempt_number: int
    diagnosis: str = Field(description="Diagnosis of why the tests or linter failed")
    fixed_files: list[GeneratedFile] = Field(
        description="Updated file contents containing targeted fixes for the reported errors"
    )


class PlannedFileSpec(BaseModel):
    """Concise metadata specification of a file to be implemented (no source code)."""

    relative_path: str = Field(
        description="Relative file path within target repository, e.g. 'src/data_science/ds_01_feature_eng/ds_01_01.py'"
    )
    description: str = Field(description="Concise description of the file's architectural purpose")
    key_symbols: list[str] = Field(
        default_factory=list,
        description="Names of key classes, functions, or test cases to define (symbols only, no source code)",
    )


class ConciseImplementationPlan(BaseModel):
    """Lightweight architectural implementation plan containing concise structured metadata (no source code)."""

    task_id: str = Field(description="The task ID being planned")
    summary: str = Field(description="High-level engineering summary of the planned implementation")
    files: list[PlannedFileSpec] = Field(
        description="List of file specifications to create or modify (metadata only, no source code)"
    )
    expected_test_count: int = Field(
        default=3, description="Estimated number of unit tests to be implemented in test files"
    )


class FileFixDirective(BaseModel):
    """Targeted fix directive for a single file needing modification during remediation."""

    relative_path: str = Field(
        description="Relative file path within target repository needing modification, e.g. 'src/module.py'"
    )
    issue_summary: str = Field(
        description="Concise description of the specific error, bug, or lint violation in this file"
    )
    fix_instructions: str = Field(
        description="Targeted, actionable instructions on what changes to make to resolve the issue"
    )


class ConciseRemediationPlan(BaseModel):
    """Concise structured remediation plan containing diagnosis and per-file fix directives (no source code)."""

    attempt_number: int = Field(description="Remediation attempt number")
    diagnosis: str = Field(
        description="Concise root-cause diagnosis of why the tests or linter failed"
    )
    files_to_fix: list[FileFixDirective] = Field(
        default_factory=list,
        description="List of files that must be modified to resolve the failure (metadata and instructions only, NO source code content)",
    )
