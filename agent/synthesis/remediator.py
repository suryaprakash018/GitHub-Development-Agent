"""Auto-remediation engine diagnosing test and lint failures to produce targeted fixes."""

from agent.llm.base import LLMProvider
from agent.selection.models import TaskCandidate
from agent.synthesis.generator import TaskImplementationGenerator
from agent.synthesis.models import (
    ConciseRemediationPlan,
    GeneratedFile,
    ImplementationPlan,
    RemediationPlan,
)
from agent.utils.logger import setup_logger

logger = setup_logger("agent.synthesis.remediator")

SYSTEM_REMEDIATION_DIAGNOSIS_PROMPT = """You are an expert software engineer and debugger analyzing test execution or linter failures.
Your mission is to perform a root-cause diagnosis and produce concise, targeted fix directives.

STRICT DIAGNOSIS RULES:
1. Output ONLY structured metadata matching ConciseRemediationPlan.
2. DO NOT include source code implementations or code blocks in this response.
3. Identify the EXACT file(s) that need modification to resolve the failure.
4. Provide concise, actionable fix instructions for each file.
5. Keep diagnosis concise and focused on the root cause.
6. NEVER propose changes to repository configuration or build files (e.g. pyproject.toml). Only propose changes to source and test files in the plan.
"""

SYSTEM_REMEDIATION_CODE_PROMPT = """You are an expert software engineer implementing a targeted fix for a single file.
Your mission is to regenerate the complete, production-grade source code for this file incorporating the required fix.

STRICT ENGINEERING STANDARDS:
1. Output the COMPLETE, functional source code for the file (not diffs, not partial snippets).
2. Fix ONLY the specific lines, imports, syntax, or assertions causing the failure while preserving all other functionality.
3. Do NOT include placeholders, TODOs, or ellipses (`...`).
4. Ensure strict type annotations (Python 3.11+) and clean docstrings.
5. If Ruff reports ARG002 (unused method argument like `y`), reference `_ = y` or use the argument.
   Follow Ruff rules (SIM108 ternary, UP007 `X | Y` unions, no unused imports).
6. For test assertion mismatches, fix the test assertion or underlying detector calculation so they match mathematically.
7. Strict Line Length (Ruff E501):
   - Every line of code, docstring, comment, and string literal MUST be at most 90 characters long (strict line length <= 100).
   - NEVER exceed 95 characters per line.
   - Break long string literals, error messages, and comments across multiple lines.
8. If markdown code blocks are used, wrap only in ```python ... ``` (or appropriate language fence).
"""


def _truncate_failure_log(log_text: str, max_chars: int = 1500) -> str:
    """Keeps failure diagnostics concise to prevent token/TPM exhaustion during LLM remediation."""
    if not log_text or len(log_text) <= max_chars:
        return log_text
    half = max_chars // 2
    return f"{log_text[:half]}\n\n... [diagnostics truncated for brevity] ...\n\n{log_text[-half:]}"


class FailureRemediator:
    """Diagnoses validation failures and produces targeted code patches using a two-stage decoupled workflow."""

    def __init__(self, llm_provider: LLMProvider) -> None:
        self.llm = llm_provider

    def remediate(
        self,
        candidate: TaskCandidate,
        current_plan: ImplementationPlan,
        failure_log: str,
        attempt_number: int,
    ) -> tuple[ImplementationPlan, str]:
        """Analyzes failure diagnostics and returns an updated ImplementationPlan with targeted fixes."""
        logger.warning(
            f"Initiating remediation attempt {attempt_number} for task '{candidate.task_id}'..."
        )

        concise_failure = _truncate_failure_log(failure_log)

        # Build concise file summary of files currently in the plan
        files_summary = "\n".join(
            f"- {f.relative_path}: {f.description}" for f in current_plan.files
        )

        diagnosis_prompt = f"""REMEDIATION REQUEST:
Task ID: {candidate.task_id}
Title: {candidate.title}
Attempt Number: {attempt_number}

FAILURE DIAGNOSTICS:
{concise_failure}

CURRENT FILES IN PLAN:
{files_summary}

INSTRUCTIONS:
1. Diagnose the exact cause of the failure shown in the diagnostics.
2. List only source or test file(s) currently in the plan that need modification. Do NOT propose changes to repository configuration, environment, or build files (e.g. pyproject.toml).
3. For each file, provide a concise issue summary and specific fix instructions.
4. DO NOT return source code in this response.
"""

        remediation_spec = self.llm.generate_structured(
            prompt=diagnosis_prompt,
            schema=ConciseRemediationPlan,
            system_prompt=SYSTEM_REMEDIATION_DIAGNOSIS_PROMPT,
        )

        # Backward compatibility for mock objects or providers returning legacy RemediationPlan directly
        if isinstance(remediation_spec, RemediationPlan):
            file_map = {f.relative_path: f for f in current_plan.files}
            for fixed_file in remediation_spec.fixed_files:
                file_map[fixed_file.relative_path] = fixed_file

            updated_plan = ImplementationPlan(
                task_id=current_plan.task_id,
                summary=f"{current_plan.summary} (Remediated: {remediation_spec.diagnosis})",
                files=list(file_map.values()),
                expected_test_count=current_plan.expected_test_count,
            )
            return updated_plan, remediation_spec.diagnosis

        # Backward compatibility for mock objects returning ImplementationPlan directly
        if isinstance(remediation_spec, ImplementationPlan):
            file_map = {f.relative_path: f for f in current_plan.files}
            for fixed_file in remediation_spec.files:
                file_map[fixed_file.relative_path] = fixed_file

            updated_plan = ImplementationPlan(
                task_id=current_plan.task_id,
                summary=f"{current_plan.summary} (Remediated: {remediation_spec.summary})",
                files=list(file_map.values()),
                expected_test_count=current_plan.expected_test_count,
            )
            return updated_plan, remediation_spec.summary

        logger.info(
            f"Remediation Diagnosis (Attempt {attempt_number}): {remediation_spec.diagnosis}"
        )

        # Stage 2: Regenerate each file identified in files_to_fix
        allowed_paths = {f.relative_path for f in current_plan.files} | set(
            candidate.target_files + candidate.test_files
        )
        existing_files_by_path = {f.relative_path: f for f in current_plan.files}
        fixed_files: list[GeneratedFile] = []

        for directive in remediation_spec.files_to_fix:
            if directive.relative_path not in allowed_paths:
                logger.warning(
                    f"Discarding out-of-scope remediation directive for file '{directive.relative_path}'. "
                    f"Remediation is strictly constrained to candidate task scope: {allowed_paths}."
                )
                continue

            logger.info(f"Remediating code for file: '{directive.relative_path}'")
            existing_file = existing_files_by_path.get(directive.relative_path)
            current_content = existing_file.content if existing_file else ""

            paired_snippets: list[str] = []
            remaining_budget = 3000
            for other in current_plan.files:
                if other.relative_path == directive.relative_path or remaining_budget <= 0:
                    continue
                excerpt = other.content[:remaining_budget]
                if len(other.content) > remaining_budget:
                    excerpt += "\n... [truncated]"
                paired_snippets.append(f"--- {other.relative_path} ---\n{excerpt}")
                remaining_budget -= len(excerpt)
            paired_context = (
                "\nCOMPANION FILE(S) IN PLAN (keep names/signatures/return keys consistent):\n"
                + "\n".join(paired_snippets)
                + "\n"
                if paired_snippets
                else ""
            )

            file_prompt = f"""Fix the following file to resolve the reported validation failure:

TARGET FILE: {directive.relative_path}
TASK: [{candidate.task_id}] {candidate.title}
DIAGNOSIS: {remediation_spec.diagnosis}
ISSUE IN THIS FILE: {directive.issue_summary}
FIX INSTRUCTIONS: {directive.fix_instructions}

FAILURE DIAGNOSTICS:
{concise_failure}
{paired_context}
CURRENT FILE CONTENT:
{current_content}

REQUIREMENT:
Generate the COMPLETE, production-grade source code for '{directive.relative_path}' with the fix applied.
Do NOT use placeholders, TODOs, or ellipses.
Ensure all imports, syntax, and assertions resolve the failure.
"""
            raw_code = self.llm.generate_text(
                prompt=file_prompt,
                system_prompt=SYSTEM_REMEDIATION_CODE_PROMPT,
            )

            cleaned_code = TaskImplementationGenerator._clean_code_content(raw_code)
            fixed_files.append(
                GeneratedFile(
                    relative_path=directive.relative_path,
                    content=cleaned_code,
                    description=directive.issue_summary
                    or f"Remediated fix for {directive.relative_path}",
                )
            )

        # Update files in current_plan
        file_map = {f.relative_path: f for f in current_plan.files}
        for fixed_file in fixed_files:
            file_map[fixed_file.relative_path] = fixed_file

        updated_plan = ImplementationPlan(
            task_id=current_plan.task_id,
            summary=f"{current_plan.summary} (Remediated: {remediation_spec.diagnosis})",
            files=list(file_map.values()),
            expected_test_count=current_plan.expected_test_count,
        )

        return updated_plan, remediation_spec.diagnosis
