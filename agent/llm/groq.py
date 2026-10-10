"""Groq Cloud provider implementation using the official groq SDK."""

import json
import os
import re
import time
from typing import TypeVar

from groq import Groq
from pydantic import BaseModel, ValidationError

from agent.core.exceptions import LLMProviderError
from agent.llm.base import LLMProvider
from agent.telemetry.recorder import redact_secrets
from agent.utils.logger import setup_logger

logger = setup_logger("agent.llm.groq")

T = TypeVar("T", bound=BaseModel)


class GroqProvider(LLMProvider):
    """Groq Cloud LLM provider supporting structured JSON schema generation."""

    def __init__(
        self,
        api_key: str | None = None,
        model_name: str | None = None,
        max_tokens: int | None = None,
        max_retries: int = 5,
    ) -> None:
        self.api_key = api_key or os.environ.get("GROQ_API_KEY")
        if not self.api_key or self.api_key.strip() == "":
            raise LLMProviderError(
                "GROQ_API_KEY is not configured. Please set GROQ_API_KEY in your .env file or environment."
            )

        if not model_name or model_name.strip() == "":
            raise LLMProviderError(
                "GROQ_MODEL is not configured. Please set GROQ_MODEL in your environment or config."
            )

        self.model_name = model_name
        self.max_retries = max_retries

        if max_tokens is not None:
            self.max_tokens = max_tokens
        else:
            env_tokens = os.environ.get("GROQ_MAX_TOKENS")
            self.max_tokens = int(env_tokens) if env_tokens and env_tokens.isdigit() else 1000

        try:
            self.client = Groq(api_key=self.api_key)
        except Exception as e:
            clean_err = redact_secrets(
                str(e), custom_secrets=[self.api_key] if self.api_key else None
            )
            raise LLMProviderError(f"Failed to initialize Groq client: {clean_err}") from e

    @staticmethod
    def _is_daily_quota_exhaustion(error: Exception) -> bool:
        """Detects whether an exception represents a confirmed non-transient daily quota exhaustion on Groq.

        Distinguishes daily exhaustion (e.g. Requests Per Day / RPD limit) from transient per-minute limits (RPM/TPM).
        """
        err_str = str(error).lower()

        is_quota_related = (
            "429" in err_str
            or "rate_limit_exceeded" in err_str
            or "ratelimit" in err_str
            or "rate limit" in err_str
            or "quota" in err_str
        )
        if not is_quota_related:
            return False

        daily_indicators = (
            "requests per day",
            "per day",
            "per_day",
            "rpd",
            "daily limit",
            "daily quota",
            "exceeded your daily",
        )
        return any(ind in err_str for ind in daily_indicators)

    @staticmethod
    def _is_unresolvable_token_limit(error: Exception) -> bool:
        """Detects whether an error represents a request exceeding non-transient model/quota limits.

        For example, requesting more output tokens than the entire per-minute rate limit allocation,
        or exceeding context window limits. Retrying these errors can never succeed.
        """
        err_str = str(error).lower()

        is_rate_limit = (
            "429" in err_str
            or "rate_limit" in err_str
            or "ratelimit" in err_str
            or "rate limit" in err_str
            or "tokens per minute" in err_str
            or "tpm" in err_str
        )
        if is_rate_limit:
            limit_match = re.search(r"limit[:\s]+(\d+)", err_str)
            req_match = re.search(r"requested[:\s]+(\d+)", err_str)
            if limit_match and req_match:
                limit_val = int(limit_match.group(1))
                req_val = int(req_match.group(1))
                # If requested > limit, unresolvable quota error; if <=, transient rate limit
                return req_val > limit_val

        context_indicators = (
            "context_length_exceeded",
            "maximum context length",
            "context length",
            "context window",
            "prompt is too long",
            "prompt too long",
            "reduce your message",
            "reduce your prompt",
            "reduce your max_tokens",
            "exceeds model context",
            "exceeds context limit",
            "exceeds maximum context",
        )
        return any(ind in err_str for ind in context_indicators)

    @staticmethod
    def _extract_retry_delay(error: Exception, attempt: int) -> float:
        """Extracts recommended wait time from Groq rate limit message, or falls back to exponential backoff."""
        err_str = str(error).lower()
        sec_match = re.search(r"try again in (\d+(?:\.\d+)?)s", err_str)
        if sec_match:
            try:
                parsed_sec = float(sec_match.group(1))
                return min(max(parsed_sec + 0.5, 1.0), 30.0)
            except ValueError:
                pass

        min_sec_match = re.search(r"try again in (\d+)m(\d+)s", err_str)
        if min_sec_match:
            try:
                mins = int(min_sec_match.group(1))
                secs = int(min_sec_match.group(2))
                total = mins * 60 + secs
                return min(float(total) + 1.0, 30.0)
            except ValueError:
                pass

        if "503" in err_str or "unavailable" in err_str:
            return min(float(5 * attempt), 30.0)
        return min(float(2**attempt), 30.0)

    @staticmethod
    def _extract_json_payload(raw_text: str) -> str:
        """Strips markdown fences and extracts outermost JSON object from model output."""
        text = raw_text.strip()
        if "```" in text:
            match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text, re.IGNORECASE)
            if match:
                text = match.group(1).strip()

        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            return text[start : end + 1]
        return text

    def generate_text(self, prompt: str, system_prompt: str | None = None) -> str:
        """Generates raw text response with exponential backoff on transient errors."""
        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        last_error = None
        for attempt in range(1, self.max_retries + 1):
            try:
                response = self.client.chat.completions.create(
                    model=self.model_name,
                    messages=messages,
                    max_tokens=self.max_tokens,
                )
                if response.choices and response.choices[0].message.content:
                    return response.choices[0].message.content
                raise LLMProviderError("Empty response received from Groq model.")
            except Exception as e:
                clean_msg = redact_secrets(
                    str(e), custom_secrets=[self.api_key] if self.api_key else None
                )

                if self._is_daily_quota_exhaustion(e):
                    logger.error(
                        f"Groq daily API quota exhausted. Fast-failing immediately without retries: {clean_msg}"
                    )
                    raise LLMProviderError(f"Groq daily quota exhausted: {clean_msg}") from e

                if self._is_unresolvable_token_limit(e):
                    logger.error(
                        f"Groq token limit unresolvable. Fast-failing immediately without retries: {clean_msg}"
                    )
                    raise LLMProviderError(f"Groq token limit unresolvable: {clean_msg}") from e

                if "401" in str(e) or "invalid_api_key" in str(e).lower():
                    raise LLMProviderError(f"Groq authentication failed: {clean_msg}") from e

                if "404" in str(e) or "model_not_found" in str(e).lower():
                    raise LLMProviderError(f"Groq model not found: {clean_msg}") from e

                last_error = e
                logger.warning(f"Groq API attempt {attempt} failed: {clean_msg}. Retrying...")
                if attempt < self.max_retries:
                    wait_seconds = self._extract_retry_delay(e, attempt)
                    time.sleep(wait_seconds)

        clean_last = redact_secrets(
            str(last_error), custom_secrets=[self.api_key] if self.api_key else None
        )
        raise LLMProviderError(
            f"Groq generate_text failed after {self.max_retries} attempts: {clean_last}"
        )

    def generate_structured(
        self,
        prompt: str,
        schema: type[T],
        system_prompt: str | None = None,
    ) -> T:
        """Generates structured response validated strictly against the given Pydantic schema."""
        schema_json = json.dumps(schema.model_json_schema(), indent=2)
        system_instruction = (
            (f"{system_prompt}\n\n" if system_prompt else "")
            + "You are an automated software development agent.\n"
            + "You MUST output a valid JSON object matching the following JSON Schema exactly.\n"
            + "Do not include any explanation, markdown code fences, or additional text outside the JSON object.\n"
            + f"JSON Schema:\n{schema_json}"
        )

        messages: list[dict[str, str]] = [
            {"role": "system", "content": system_instruction},
            {"role": "user", "content": prompt},
        ]

        json_error_count = 0
        max_schema_retries = min(2, self.max_retries)
        last_error = None

        for attempt in range(1, self.max_retries + 1):
            try:
                response = self.client.chat.completions.create(
                    model=self.model_name,
                    messages=messages,
                    response_format={"type": "json_object"},
                    max_tokens=self.max_tokens,
                )
                if not response.choices or not response.choices[0].message.content:
                    raise LLMProviderError("Empty structured response from Groq model.")

                raw_content = response.choices[0].message.content
                cleaned_json = self._extract_json_payload(raw_content)

                try:
                    return schema.model_validate_json(cleaned_json)
                except (ValidationError, ValueError, json.JSONDecodeError) as val_err:
                    json_error_count += 1
                    clean_val_err = redact_secrets(
                        str(val_err), custom_secrets=[self.api_key] if self.api_key else None
                    )
                    logger.warning(
                        f"Groq structured generation produced malformed JSON on attempt {attempt}: {clean_val_err}"
                    )
                    if json_error_count >= max_schema_retries:
                        raise LLMProviderError(
                            f"Groq structured generation failed: output failed schema validation after {json_error_count} attempts: {clean_val_err}"
                        ) from val_err
                    continue

            except Exception as e:
                if isinstance(e, LLMProviderError):
                    raise

                clean_msg = redact_secrets(
                    str(e), custom_secrets=[self.api_key] if self.api_key else None
                )

                if self._is_daily_quota_exhaustion(e):
                    logger.error(
                        f"Groq daily API quota exhausted. Fast-failing immediately without retries: {clean_msg}"
                    )
                    raise LLMProviderError(f"Groq daily quota exhausted: {clean_msg}") from e

                if self._is_unresolvable_token_limit(e):
                    logger.error(
                        f"Groq token limit unresolvable. Fast-failing immediately without retries: {clean_msg}"
                    )
                    raise LLMProviderError(f"Groq token limit unresolvable: {clean_msg}") from e

                if "401" in str(e) or "invalid_api_key" in str(e).lower():
                    raise LLMProviderError(f"Groq authentication failed: {clean_msg}") from e

                if "404" in str(e) or "model_not_found" in str(e).lower():
                    raise LLMProviderError(f"Groq model not found: {clean_msg}") from e

                last_error = e
                logger.warning(
                    f"Groq structured generation attempt {attempt} failed: {clean_msg}. Retrying..."
                )
                if attempt < self.max_retries:
                    wait_seconds = self._extract_retry_delay(e, attempt)
                    time.sleep(wait_seconds)

        clean_last = redact_secrets(
            str(last_error), custom_secrets=[self.api_key] if self.api_key else None
        )
        raise LLMProviderError(
            f"Groq structured generation failed after {self.max_retries} attempts: {clean_last}"
        )
