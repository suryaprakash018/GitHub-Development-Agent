"""Code and test synthesizer leveraging LLM structured output schemas."""

import re
import time

from agent.git.analyzer import TargetRepoAnalysis
from agent.llm.base import LLMProvider
from agent.selection.models import TaskCandidate
from agent.synthesis.models import (
    ConciseImplementationPlan,
    GeneratedFile,
    ImplementationPlan,
    PlannedFileSpec,
)
from agent.utils.logger import setup_logger

logger = setup_logger("agent.synthesis.generator")

SYSTEM_PLANNING_PROMPT = """You are a senior software architect creating concise technical specifications.
Your mission is to produce a high-level architectural plan for a development task.

STRICT PLANNING RULES:
1. Output ONLY concise structured metadata adhering to ConciseImplementationPlan.
2. DO NOT include Python source code, function implementations, or code bodies in this plan.
3. Keep file descriptions brief and focused on architectural responsibilities.
4. List key symbol names (classes, functions, test functions) without implementations.
5. Cover all required target files and test files.
"""

SYSTEM_CODE_GEN_PROMPT = """You are a senior AI/data software engineer building clean, production-grade implementations.
Your mission is to generate clean, robust, and syntactically sound code for a single specified file.

STRICT ENGINEERING STANDARDS:
1. Production Code:
   - Provide COMPLETE, functional implementations. NO placeholders, NO `TODO`, NO ellipses (`...`), and NO stubbed `pass` functions.
   - Use strict type annotations everywhere (Python 3.11+).
   - Write clean, concise docstrings.
   - Handle numerical stability, division by zero, and invalid types cleanly.
   - Standard data science libraries (numpy, scipy, pandas, scikit-learn, pyarrow, fastapi, httpx) are installed and available. Do NOT import optional third-party packages like `skopt`/`scikit-optimize`, `shap`, `optuna`, or `torch` — implement algorithms (e.g., Bayesian search, permutation/explainability, tensor ops) directly using `numpy`/`scipy`/`scikit-learn` instead.
   - If implementing TransformerMixin/BaseEstimator methods (`fit(self, X, y=None)`), reference `_ = y` if `y` is unused to comply with Ruff ARG002.

2. Comprehensive Testing:
   - For test files, write comprehensive `pytest` unit tests validating normal behavior, boundary conditions, edge cases, and error handling.
   - Import implemented classes and functions directly from the module.
   - Ensure test assertions match the exact detector logic (e.g. outlier flags must accurately match values exceeding fences/thresholds).

3. Strict Line Length (Ruff E501):
   - Every line of code, docstring, comment, and string literal MUST be at most 90 characters long (strict line length <= 100).
   - NEVER exceed 95 characters per line.
   - Break long string literals, error messages, and comments across multiple lines.

4. File Scope:
   - Generate code ONLY for the specified file.
   - Use modern Python 3.11+ syntax (`X | Y` instead of `Union[X, Y]`, ternary expressions where Ruff SIM108 applies, no unused imports or arguments).
   - If markdown code blocks are used, wrap only in ```python ... ``` (or appropriate language fence).
"""


class TaskImplementationGenerator:
    """Synthesizes complete, tested code implementations using two-stage planning and implementation."""

    def __init__(self, llm_provider: LLMProvider) -> None:
        self.llm = llm_provider

    @staticmethod
    def _clean_code_content(raw_text: str) -> str:
        """Strips markdown code fences and cleans generated source code."""
        text = raw_text.strip()
        text = re.sub(r"<think>[\s\S]*?</think>", "", text).strip()
        if "```" in text:
            match = re.search(r"```(?:\w+)?\s*\n([\s\S]*?)\n\s*```", text)
            if match:
                text = match.group(1)
            else:
                lines = text.splitlines()
                start_idx = 0
                end_idx = len(lines)
                if lines and lines[0].strip().startswith("```"):
                    start_idx = 1
                if len(lines) > 1 and lines[-1].strip().startswith("```"):
                    end_idx = len(lines) - 1
                text = "\n".join(lines[start_idx:end_idx])
        return text.strip() + "\n"

    def generate_concise_plan(
        self,
        candidate: TaskCandidate,
        analysis: TargetRepoAnalysis,
    ) -> ConciseImplementationPlan:
        """Stage 1: Generates a lightweight architectural plan with file specifications and symbol names (no code)."""
        logger.info(
            f"Generating concise architectural plan for task: [{candidate.task_id}] '{candidate.title}'"
        )

        existing_py = analysis.python_modules[:15]
        existing_tests = analysis.test_files[:15]

        foundation_instructions = ""
        if candidate.task_type.value == "FOUNDATION_SETUP":
            foundation_instructions = """
FOUNDATION SETUP SPECIFIC RULES:
- Minimize runtime dependencies in pyproject.toml: keep runtime `dependencies = []` since no runtime Python code is introduced in this foundation commit.
- Do NOT include heavy track-specific runtime dependencies like PyTorch (torch) in dependencies.
- Place development/testing/tooling dependencies in `[project.optional-dependencies] dev` (pytest, pytest-cov, ruff, mypy).
"""

        prompt = f"""Plan the architectural implementation for the following development task:

TASK SPECIFICATION:
- Task ID: {candidate.task_id}
- Title: {candidate.title}
- Description: {candidate.description}
- Task Type: {candidate.task_type.value}
- Required Target Files: {candidate.target_files}
- Required Test Files: {candidate.test_files}
- Engineering Rationale: {candidate.rationale}
{foundation_instructions}
REPOSITORY CONTEXT:
- Existing Modules in Target Repository: {existing_py}
- Existing Test Files: {existing_tests}

REQUIREMENT:
Produce a concise implementation plan with file specifications and key symbol names.
DO NOT include source code in this plan.
"""

        raw_plan = self.llm.generate_structured(
            prompt=prompt,
            schema=ConciseImplementationPlan,
            system_prompt=SYSTEM_PLANNING_PROMPT,
        )

        # Backward compatibility for mock objects returning ImplementationPlan directly
        if isinstance(raw_plan, ImplementationPlan):
            return raw_plan  # type: ignore[return-value]

        # Ensure all required files are present in the plan
        planned_paths = {f.relative_path for f in raw_plan.files}
        all_required = candidate.target_files + candidate.test_files
        for req_path in all_required:
            if req_path not in planned_paths:
                raw_plan.files.append(
                    PlannedFileSpec(
                        relative_path=req_path,
                        description=f"Implementation for {req_path}",
                        key_symbols=[],
                    )
                )

        logger.info(
            f"Successfully generated concise plan with {len(raw_plan.files)} planned files "
            f"for task '{candidate.task_id}'"
        )
        return raw_plan

    def implement_file(
        self,
        candidate: TaskCandidate,
        plan_summary: str,
        file_spec: PlannedFileSpec,
        implemented_files: list[GeneratedFile] | None = None,
    ) -> GeneratedFile:
        """Stage 2: Generates complete, syntactically sound code for a single file."""
        logger.info(f"Synthesizing code for file: '{file_spec.relative_path}'")

        context_str = ""
        if implemented_files:
            snippets = []
            for f in implemented_files:
                body = (
                    f.content if len(f.content) <= 6000 else f"{f.content[:6000]}\n... [truncated]"
                )
                snippets.append(f"--- {f.relative_path} ---\n{body}")
            context_str = "\nALREADY IMPLEMENTED FILES IN THIS TASK:\n" + "\n".join(snippets)

        foundation_note = ""
        if candidate.task_type.value == "FOUNDATION_SETUP":
            foundation_note = """
FOUNDATION SETUP RULES:
- If implementing pyproject.toml, keep runtime dependencies = [].
- Place dev dependencies in [project.optional-dependencies] dev.
"""

        symbols_desc = (
            ", ".join(file_spec.key_symbols)
            if file_spec.key_symbols
            else "Implement all necessary classes, functions, or tests"
        )

        prompt = f"""Generate the complete source code for file '{file_spec.relative_path}'.

TASK: [{candidate.task_id}] {candidate.title}
DESCRIPTION: {candidate.description}
PLAN SUMMARY: {plan_summary}

TARGET FILE: {file_spec.relative_path}
FILE PURPOSE: {file_spec.description}
PLANNED SYMBOLS: {symbols_desc}
{foundation_note}{context_str}
REQUIREMENT:
Generate the COMPLETE, production-grade source code for '{file_spec.relative_path}'.
Provide full functional code with imports, type annotations, and docstrings.
Do NOT use placeholders, TODOs, or ellipses.
"""

        raw_code = self.llm.generate_text(
            prompt=prompt,
            system_prompt=SYSTEM_CODE_GEN_PROMPT,
        )

        cleaned_code = self._clean_code_content(raw_code)
        return GeneratedFile(
            relative_path=file_spec.relative_path,
            content=cleaned_code,
            description=file_spec.description,
        )

    def generate_plan(
        self,
        candidate: TaskCandidate,
        analysis: TargetRepoAnalysis,
    ) -> ImplementationPlan:
        """Generates an ImplementationPlan by first creating a concise plan, then synthesizing each file."""
        logger.info(
            f"Generating implementation plan for task: [{candidate.task_id}] '{candidate.title}'"
        )

        plan_spec = self.generate_concise_plan(candidate, analysis)

        # Backward compatibility for test mocks returning full ImplementationPlan directly
        if isinstance(plan_spec, ImplementationPlan) and all(
            hasattr(f, "content") and f.content is not None for f in plan_spec.files
        ):
            return plan_spec

        generated_files: list[GeneratedFile] = []
        for file_spec in plan_spec.files:
            if generated_files:
                time.sleep(1.0)
            gen_file = self.implement_file(
                candidate=candidate,
                plan_summary=plan_spec.summary,
                file_spec=file_spec,
                implemented_files=generated_files,
            )
            generated_files.append(gen_file)

        full_plan = ImplementationPlan(
            task_id=plan_spec.task_id,
            summary=plan_spec.summary,
            files=generated_files,
            expected_test_count=plan_spec.expected_test_count,
        )

        logger.info(
            f"Successfully generated full implementation plan with {len(full_plan.files)} files "
            f"for task '{candidate.task_id}'"
        )
        return full_plan
