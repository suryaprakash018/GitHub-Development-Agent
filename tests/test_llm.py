"""Unit tests for LLM provider contract, factory, and error handling."""

from unittest.mock import MagicMock

import pytest
from pydantic import BaseModel

from agent.core.config import AppConfig
from agent.core.exceptions import LLMProviderError
from agent.llm import GeminiProvider, GroqProvider, get_llm_provider


class SampleTaskPlan(BaseModel):
    task_id: str
    summary: str
    target_files: list[str]


def test_gemini_missing_api_key_raises_error(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(LLMProviderError, match="GEMINI_API_KEY is not configured"):
        GeminiProvider(api_key="")


def test_get_llm_provider_unsupported_raises_error():
    config = AppConfig()
    config.ai.provider = "unsupported_provider"
    with pytest.raises(LLMProviderError, match="Unsupported LLM provider"):
        get_llm_provider(config)


def test_gemini_provider_mock_structured_generation(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "dummy_mock_key")

    provider = GeminiProvider(api_key="dummy_mock_key")

    # Mock the underlying client generate_content
    mock_response = MagicMock()
    mock_response.text = (
        '{"task_id": "test_01", "summary": "Build test module", "target_files": ["a.py", "b.py"]}'
    )

    provider.client = MagicMock()
    provider.client.models.generate_content.return_value = mock_response

    result = provider.generate_structured(
        prompt="Generate task plan",
        schema=SampleTaskPlan,
    )

    assert isinstance(result, SampleTaskPlan)
    assert result.task_id == "test_01"
    assert result.summary == "Build test module"
    assert result.target_files == ["a.py", "b.py"]


def test_gemini_provider_default_model(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "dummy_mock_key")
    provider = GeminiProvider(api_key="dummy_mock_key")
    assert provider.model_name == "gemini-3.8-flash"


def test_gemini_provider_custom_model():
    provider = GeminiProvider(api_key="dummy_mock_key", model_name="gemini-custom-model")
    assert provider.model_name == "gemini-custom-model"


def test_get_llm_provider_wires_model_from_config(monkeypatch):
    monkeypatch.setenv("AI_PROVIDER", "gemini")
    config = AppConfig()
    config.ai.provider = "gemini"
    config.ai.primary_model = "gemini-3.8-flash"
    config.ai.thinking_level = "LOW"
    config.ai.gemini_api_key = "dummy_mock_key"
    provider = get_llm_provider(config)
    assert isinstance(provider, GeminiProvider)
    assert provider.model_name == "gemini-3.8-flash"
    assert provider.thinking_level == "LOW"


def test_gemini_provider_thinking_config_construction():
    provider_default = GeminiProvider(api_key="dummy_mock_key")
    assert provider_default.thinking_level is None
    assert provider_default._build_thinking_config() is None

    provider_with_level = GeminiProvider(api_key="dummy_mock_key", thinking_level="LOW")
    thinking_cfg = provider_with_level._build_thinking_config()
    assert thinking_cfg is not None
    assert str(thinking_cfg.thinking_level) == "ThinkingLevel.LOW"
    assert thinking_cfg.thinking_budget is None


def test_gemini_provider_generate_content_config_has_no_deprecated_parameters():
    provider = GeminiProvider(api_key="dummy_mock_key", thinking_level="LOW")
    mock_response = MagicMock()
    mock_response.text = '{"task_id": "test", "summary": "test", "target_files": []}'

    provider.client = MagicMock()
    provider.client.models.generate_content.return_value = mock_response

    # Call generate_text
    provider.generate_text(prompt="hello")
    _, kwargs = provider.client.models.generate_content.call_args
    cfg = kwargs["config"]
    assert cfg.temperature is None
    assert cfg.top_p is None
    assert cfg.top_k is None
    assert cfg.candidate_count is None
    assert cfg.thinking_config.thinking_budget is None
    assert str(cfg.thinking_config.thinking_level) == "ThinkingLevel.LOW"

    # Call generate_structured
    provider.generate_structured(prompt="hello", schema=SampleTaskPlan)
    _, kwargs = provider.client.models.generate_content.call_args
    cfg_structured = kwargs["config"]
    assert cfg_structured.temperature is None
    assert cfg_structured.top_p is None
    assert cfg_structured.top_k is None
    assert cfg_structured.candidate_count is None
    assert cfg_structured.thinking_config.thinking_budget is None
    assert str(cfg_structured.thinking_config.thinking_level) == "ThinkingLevel.LOW"
    assert cfg_structured.response_mime_type == "application/json"


def test_gemini_provider_daily_quota_exhaustion_fails_fast_structured():
    """Confirms that explicit daily free-tier quota exhaustion fails immediately without retrying."""
    provider = GeminiProvider(api_key="dummy_mock_key", max_retries=5)
    provider.client = MagicMock()
    quota_error = Exception(
        "429 RESOURCE_EXHAUSTED: Quota exceeded for quota metric "
        "'GenerateRequestsPerDayPerProjectPerModel-FreeTier' and limit "
        "'GenerateRequestsPerDayPerProjectPerModel-FreeTier'"
    )
    provider.client.models.generate_content.side_effect = quota_error

    with pytest.raises(LLMProviderError, match="Gemini daily quota exhausted"):
        provider.generate_structured(prompt="hello", schema=SampleTaskPlan)

    # CRITICAL: Verify generate_content was called ONLY once (failed immediately without retries)
    assert provider.client.models.generate_content.call_count == 1


def test_gemini_provider_daily_quota_exhaustion_fails_fast_text():
    """Confirms that text generation also fast-fails on daily quota exhaustion."""
    provider = GeminiProvider(api_key="dummy_mock_key", max_retries=5)
    provider.client = MagicMock()
    quota_error = Exception("429 Resource has been exhausted: quota exceeded for daily quota limit")
    provider.client.models.generate_content.side_effect = quota_error

    with pytest.raises(LLMProviderError, match="Gemini daily quota exhausted"):
        provider.generate_text(prompt="hello")

    assert provider.client.models.generate_content.call_count == 1


def test_gemini_provider_transient_rate_limit_retries_and_succeeds(monkeypatch):
    """Temporary per-minute rate limits (RPM) should be retried with backoff."""
    monkeypatch.setattr("time.sleep", lambda s: None)  # Avoid sleep delays in unit tests

    provider = GeminiProvider(api_key="dummy_mock_key", max_retries=3)
    provider.client = MagicMock()

    transient_error = Exception(
        "429 RESOURCE_EXHAUSTED: Rate limit exceeded for GenerateRequestsPerMinutePerProject"
    )
    mock_response = MagicMock()
    mock_response.text = '{"task_id": "test_rpm", "summary": "RPM test", "target_files": []}'

    # First attempt fails with transient per-minute limit; second attempt succeeds
    provider.client.models.generate_content.side_effect = [transient_error, mock_response]

    res = provider.generate_structured(prompt="hello", schema=SampleTaskPlan)
    assert res.task_id == "test_rpm"
    assert provider.client.models.generate_content.call_count == 2


def test_gemini_provider_transient_503_retries_and_succeeds(monkeypatch):
    """Confirms genuine transient 503 errors retry with backoff and succeed."""
    monkeypatch.setattr("time.sleep", lambda s: None)

    provider = GeminiProvider(api_key="dummy_mock_key", max_retries=3)
    provider.client = MagicMock()

    service_unavailable = Exception("503 The model is overloaded. Please try again later.")
    mock_response = MagicMock()
    mock_response.text = "Hello world"

    provider.client.models.generate_content.side_effect = [service_unavailable, mock_response]

    text = provider.generate_text(prompt="hello")
    assert text == "Hello world"
    assert provider.client.models.generate_content.call_count == 2


def test_gemini_provider_quota_error_redacts_credentials():
    """Confirms sensitive API keys are never exposed in quota error messages."""
    fake_key = "AIzaSySecretKey98765432101234567890"
    provider = GeminiProvider(api_key=fake_key, max_retries=3)
    provider.client = MagicMock()

    error_with_key = Exception(
        f"429 RESOURCE_EXHAUSTED: Quota exceeded for GenerateRequestsPerDay with key={fake_key}"
    )
    provider.client.models.generate_content.side_effect = error_with_key

    with pytest.raises(LLMProviderError) as exc_info:
        provider.generate_text(prompt="test")

    err_msg = str(exc_info.value)
    assert fake_key not in err_msg
    assert "[REDACTED_SECRET]" in err_msg


def test_groq_missing_api_key_raises_error(monkeypatch):
    """Confirms error when GROQ_API_KEY is not configured."""
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(LLMProviderError, match="GROQ_API_KEY is not configured"):
        GroqProvider(api_key="", model_name="llama-3.3-70b-versatile")


def test_groq_missing_model_raises_error(monkeypatch):
    """Confirms error when model is not configured."""
    monkeypatch.setenv("GROQ_API_KEY", "gsk_mock_dummy_key")
    with pytest.raises(LLMProviderError, match="GROQ_MODEL is not configured"):
        GroqProvider(api_key="gsk_mock_dummy_key", model_name="")


def test_groq_mock_text_generation(monkeypatch):
    """Confirms successful text generation with Groq."""
    monkeypatch.setenv("GROQ_API_KEY", "gsk_mock_dummy_key")
    provider = GroqProvider(api_key="gsk_mock_dummy_key", model_name="llama-3.3-70b-versatile")
    mock_choice = MagicMock()
    mock_choice.message.content = "def add(a, b): return a + b"
    mock_response = MagicMock()
    mock_response.choices = [mock_choice]
    provider.client = MagicMock()
    provider.client.chat.completions.create.return_value = mock_response

    res = provider.generate_text(prompt="Write add function")
    assert res == "def add(a, b): return a + b"


def test_groq_mock_structured_generation(monkeypatch):
    """Confirms successful structured generation with schema validation on Groq."""
    monkeypatch.setenv("GROQ_API_KEY", "gsk_mock_dummy_key")
    provider = GroqProvider(api_key="gsk_mock_dummy_key", model_name="llama-3.3-70b-versatile")
    mock_choice = MagicMock()
    mock_choice.message.content = (
        '{"task_id": "groq_01", "summary": "Build Groq module", "target_files": ["groq.py"]}'
    )
    mock_response = MagicMock()
    mock_response.choices = [mock_choice]
    provider.client = MagicMock()
    provider.client.chat.completions.create.return_value = mock_response

    plan = provider.generate_structured(prompt="Create plan", schema=SampleTaskPlan)
    assert isinstance(plan, SampleTaskPlan)
    assert plan.task_id == "groq_01"
    assert plan.summary == "Build Groq module"
    assert plan.target_files == ["groq.py"]


def test_groq_provider_daily_quota_exhaustion_fails_fast_structured(monkeypatch):
    """Confirms Groq daily quota exhaustion fails immediately without retrying."""
    monkeypatch.setenv("GROQ_API_KEY", "gsk_mock_dummy_key")
    provider = GroqProvider(
        api_key="gsk_mock_dummy_key", model_name="llama-3.3-70b-versatile", max_retries=5
    )
    provider.client = MagicMock()
    quota_err = Exception("429 Rate limit reached for model on requests per day (RPD)")
    provider.client.chat.completions.create.side_effect = quota_err

    with pytest.raises(LLMProviderError, match="Groq daily quota exhausted"):
        provider.generate_structured(prompt="hello", schema=SampleTaskPlan)

    assert provider.client.chat.completions.create.call_count == 1


def test_groq_provider_daily_quota_exhaustion_fails_fast_text(monkeypatch):
    """Confirms Groq daily quota exhaustion fails immediately in text generation."""
    monkeypatch.setenv("GROQ_API_KEY", "gsk_mock_dummy_key")
    provider = GroqProvider(
        api_key="gsk_mock_dummy_key", model_name="llama-3.3-70b-versatile", max_retries=5
    )
    provider.client = MagicMock()
    quota_err = Exception("429 Rate limit reached: daily quota limit exceeded")
    provider.client.chat.completions.create.side_effect = quota_err

    with pytest.raises(LLMProviderError, match="Groq daily quota exhausted"):
        provider.generate_text(prompt="hello")

    assert provider.client.chat.completions.create.call_count == 1


def test_groq_provider_transient_rate_limit_retries_and_succeeds(monkeypatch):
    """Confirms Groq transient TPM rate limits retry with backoff and succeed."""
    monkeypatch.setattr("time.sleep", lambda s: None)
    monkeypatch.setenv("GROQ_API_KEY", "gsk_mock_dummy_key")
    provider = GroqProvider(
        api_key="gsk_mock_dummy_key", model_name="llama-3.3-70b-versatile", max_retries=3
    )
    provider.client = MagicMock()

    transient_err = Exception(
        "429 Rate limit reached on tokens per minute (TPM). Please try again in 1.5s"
    )
    mock_choice = MagicMock()
    mock_choice.message.content = (
        '{"task_id": "tpm_01", "summary": "TPM retry", "target_files": []}'
    )
    mock_resp = MagicMock()
    mock_resp.choices = [mock_choice]

    provider.client.chat.completions.create.side_effect = [transient_err, mock_resp]
    res = provider.generate_structured(prompt="hello", schema=SampleTaskPlan)
    assert res.task_id == "tpm_01"
    assert provider.client.chat.completions.create.call_count == 2


def test_groq_provider_transient_503_retries_and_succeeds(monkeypatch):
    """Confirms Groq transient 503 service unavailable retries and succeeds."""
    monkeypatch.setattr("time.sleep", lambda s: None)
    monkeypatch.setenv("GROQ_API_KEY", "gsk_mock_dummy_key")
    provider = GroqProvider(
        api_key="gsk_mock_dummy_key", model_name="llama-3.3-70b-versatile", max_retries=3
    )
    provider.client = MagicMock()

    srv_err = Exception("503 Service Unavailable")
    mock_choice = MagicMock()
    mock_choice.message.content = "Recovered text"
    mock_resp = MagicMock()
    mock_resp.choices = [mock_choice]

    provider.client.chat.completions.create.side_effect = [srv_err, mock_resp]
    res = provider.generate_text(prompt="hello")
    assert res == "Recovered text"
    assert provider.client.chat.completions.create.call_count == 2


def test_groq_provider_quota_error_redacts_credentials():
    """Confirms sensitive Groq API keys are redacted from errors and logs."""
    fake_groq_key = "gsk_1234567890abcdefghijklmnopqrstuvwxyz12345678"
    provider = GroqProvider(
        api_key=fake_groq_key, model_name="llama-3.3-70b-versatile", max_retries=3
    )
    provider.client = MagicMock()

    err_with_key = Exception(f"429 Rate limit reached on requests per day with key={fake_groq_key}")
    provider.client.chat.completions.create.side_effect = err_with_key

    with pytest.raises(LLMProviderError) as exc_info:
        provider.generate_text(prompt="hello")

    err_msg = str(exc_info.value)
    assert fake_groq_key not in err_msg
    assert "[REDACTED_SECRET]" in err_msg


def test_get_llm_provider_wires_groq():
    """Confirms provider factory wires Groq correctly when configured."""
    config = AppConfig()
    config.ai.provider = "groq"
    config.ai.groq_api_key = "gsk_dummy_mock_key"
    config.ai.groq_model = "llama-3.3-70b-versatile"
    provider = get_llm_provider(config)
    assert isinstance(provider, GroqProvider)
    assert provider.model_name == "llama-3.3-70b-versatile"


def test_is_llm_configured_handles_gemini_and_groq():
    """Confirms is_llm_configured dynamically evaluates the active provider."""
    cfg = AppConfig()
    cfg.ai.provider = "gemini"
    cfg.ai.gemini_api_key = "dummy_key"
    assert cfg.is_llm_configured() is True

    cfg.ai.gemini_api_key = None
    assert cfg.is_llm_configured() is False

    cfg.ai.provider = "groq"
    cfg.ai.groq_api_key = "gsk_dummy"
    assert cfg.is_llm_configured() is True

    cfg.ai.groq_api_key = None
    assert cfg.is_llm_configured() is False


def test_groq_custom_and_env_max_tokens(monkeypatch):
    """Confirms GroqProvider respects custom max_tokens and GROQ_MAX_TOKENS env variable."""
    monkeypatch.setenv("GROQ_API_KEY", "gsk_mock_dummy_key")
    monkeypatch.delenv("GROQ_MAX_TOKENS", raising=False)
    p1 = GroqProvider(api_key="gsk_mock_dummy_key", model_name="llama-3.3-70b-versatile")
    assert p1.max_tokens == 4000

    p2 = GroqProvider(
        api_key="gsk_mock_dummy_key", model_name="llama-3.3-70b-versatile", max_tokens=500
    )
    assert p2.max_tokens == 500

    monkeypatch.setenv("GROQ_MAX_TOKENS", "750")
    p3 = GroqProvider(api_key="gsk_mock_dummy_key", model_name="llama-3.3-70b-versatile")
    assert p3.max_tokens == 750


def test_groq_passes_max_tokens_to_completions(monkeypatch):
    """Confirms max_tokens is passed to chat.completions.create for text and structured."""
    monkeypatch.setenv("GROQ_API_KEY", "gsk_mock_dummy_key")
    provider = GroqProvider(
        api_key="gsk_mock_dummy_key", model_name="llama-3.3-70b-versatile", max_tokens=600
    )
    mock_choice = MagicMock()
    mock_choice.message.content = "output text"
    mock_resp = MagicMock(choices=[mock_choice])
    provider.client = MagicMock()
    provider.client.chat.completions.create.return_value = mock_resp

    provider.generate_text("test prompt")
    assert provider.client.chat.completions.create.call_args[1]["max_tokens"] == 600

    mock_choice.message.content = '{"task_id": "01", "summary": "s", "target_files": []}'
    provider.generate_structured("test prompt", schema=SampleTaskPlan)
    assert provider.client.chat.completions.create.call_args[1]["max_tokens"] == 600


def test_groq_unresolvable_token_limit_fails_fast(monkeypatch):
    """Confirms requests exceeding model TPM allocation fail fast without retrying."""
    monkeypatch.setenv("GROQ_API_KEY", "gsk_mock_dummy_key")
    provider = GroqProvider(
        api_key="gsk_mock_dummy_key", model_name="llama-3.3-70b-versatile", max_retries=5
    )
    provider.client = MagicMock()
    err = Exception(
        "Rate limit reached for model on tokens per minute (TPM): Limit 1000, Used 0, Requested 2048. Please try again in 1m14s."
    )
    provider.client.chat.completions.create.side_effect = err

    with pytest.raises(LLMProviderError, match="Groq token limit unresolvable"):
        provider.generate_text("large prompt")

    assert provider.client.chat.completions.create.call_count == 1


def test_groq_context_length_exceeded_fails_fast(monkeypatch):
    """Confirms context length exceeded errors fail fast without retrying."""
    monkeypatch.setenv("GROQ_API_KEY", "gsk_mock_dummy_key")
    provider = GroqProvider(
        api_key="gsk_mock_dummy_key", model_name="llama-3.3-70b-versatile", max_retries=5
    )
    provider.client = MagicMock()
    err = Exception("400 context_length_exceeded: maximum context length is 4096 tokens")
    provider.client.chat.completions.create.side_effect = err

    with pytest.raises(LLMProviderError, match="Groq token limit unresolvable"):
        provider.generate_structured("prompt", schema=SampleTaskPlan)

    assert provider.client.chat.completions.create.call_count == 1


def test_groq_structured_extracts_markdown_and_prose(monkeypatch):
    """Confirms structured generation extracts JSON from markdown fences and prose."""
    monkeypatch.setenv("GROQ_API_KEY", "gsk_mock_dummy_key")
    provider = GroqProvider(api_key="gsk_mock_dummy_key", model_name="llama-3.3-70b-versatile")
    mock_choice = MagicMock()
    mock_choice.message.content = (
        "Here is the result:\n```json\n"
        '{"task_id": "fenced_01", "summary": "Extracted", "target_files": ["f.py"]}\n'
        "```\nHope that helps!"
    )
    provider.client = MagicMock()
    provider.client.chat.completions.create.return_value = MagicMock(choices=[mock_choice])

    plan = provider.generate_structured("prompt", schema=SampleTaskPlan)
    assert plan.task_id == "fenced_01"
    assert plan.summary == "Extracted"
    assert plan.target_files == ["f.py"]


def test_groq_structured_malformed_json_bounded_retries(monkeypatch):
    """Confirms malformed JSON output is bounded to max 2 retries and fails fast."""
    monkeypatch.setenv("GROQ_API_KEY", "gsk_mock_dummy_key")
    provider = GroqProvider(
        api_key="gsk_mock_dummy_key", model_name="llama-3.3-70b-versatile", max_retries=5
    )
    mock_choice = MagicMock()
    mock_choice.message.content = "Definitely Not Valid JSON { unclosed"
    provider.client = MagicMock()
    provider.client.chat.completions.create.return_value = MagicMock(choices=[mock_choice])

    with pytest.raises(LLMProviderError, match="output failed schema validation after 2 attempts"):
        provider.generate_structured("prompt", schema=SampleTaskPlan)

    assert provider.client.chat.completions.create.call_count == 2


def test_groq_structured_malformed_json_recovers_on_retry(monkeypatch):
    """Confirms structured generation succeeds if second attempt fixes malformed JSON."""
    monkeypatch.setenv("GROQ_API_KEY", "gsk_mock_dummy_key")
    provider = GroqProvider(
        api_key="gsk_mock_dummy_key", model_name="llama-3.3-70b-versatile", max_retries=5
    )
    mock_choice_bad = MagicMock(message=MagicMock(content="broken json {"))
    mock_choice_good = MagicMock(
        message=MagicMock(
            content='{"task_id": "recovered_01", "summary": "Fixed", "target_files": []}'
        )
    )
    provider.client = MagicMock()
    provider.client.chat.completions.create.side_effect = [
        MagicMock(choices=[mock_choice_bad]),
        MagicMock(choices=[mock_choice_good]),
    ]

    plan = provider.generate_structured("prompt", schema=SampleTaskPlan)
    assert plan.task_id == "recovered_01"
    assert provider.client.chat.completions.create.call_count == 2


def test_groq_tpm_under_limit_retries_and_succeeds(monkeypatch):
    """Confirms TPM error where Requested <= Limit is treated as temporary and retries successfully."""
    monkeypatch.setattr("time.sleep", lambda s: None)
    monkeypatch.setenv("GROQ_API_KEY", "gsk_mock_dummy_key")
    provider = GroqProvider(
        api_key="gsk_mock_dummy_key", model_name="llama-3.3-70b-versatile", max_retries=3
    )
    provider.client = MagicMock()

    tpm_err = Exception(
        "429 Rate limit reached for model on tokens per minute (TPM): Limit 6000, Used 5500, Requested 1000. Request exceeds the limit. Please try again in 5s."
    )
    mock_choice = MagicMock()
    mock_choice.message.content = "recovered result"
    provider.client.chat.completions.create.side_effect = [
        tpm_err,
        MagicMock(choices=[mock_choice]),
    ]

    res = provider.generate_text("test")
    assert res == "recovered result"
    assert provider.client.chat.completions.create.call_count == 2


def test_groq_transient_rate_limit_bounded_to_max_retries(monkeypatch):
    """Confirms persistent transient rate limits fail after exactly max_retries attempts."""
    monkeypatch.setattr("time.sleep", lambda s: None)
    monkeypatch.setenv("GROQ_API_KEY", "gsk_mock_dummy_key")
    provider = GroqProvider(
        api_key="gsk_mock_dummy_key", model_name="llama-3.3-70b-versatile", max_retries=3
    )
    provider.client = MagicMock()

    transient_err = Exception("429 Rate limit reached on RPM. Please try again in 1s.")
    provider.client.chat.completions.create.side_effect = transient_err

    with pytest.raises(LLMProviderError, match="Groq generate_text failed after 3 attempts"):
        provider.generate_text("test")

    assert provider.client.chat.completions.create.call_count == 3


def test_groq_retry_delays_are_bounded():
    """Confirms retry delays never exceed the maximum ceiling of 30.0 seconds."""
    # try again in 120s
    err_long_sec = Exception("429 Rate limit. Please try again in 120s.")
    delay1 = GroqProvider._extract_retry_delay(err_long_sec, attempt=1)
    assert delay1 == 30.0

    # try again in 5m30s
    err_min = Exception("429 Rate limit. Please try again in 5m30s.")
    delay2 = GroqProvider._extract_retry_delay(err_min, attempt=1)
    assert delay2 == 30.0

    # 503 high attempt
    err_503 = Exception("503 Service Unavailable")
    delay3 = GroqProvider._extract_retry_delay(err_503, attempt=10)
    assert delay3 == 30.0

    # exponential backoff high attempt
    err_generic = Exception("Network timeout")
    delay4 = GroqProvider._extract_retry_delay(err_generic, attempt=10)
    assert delay4 == 30.0


def test_get_llm_provider_wires_groq_max_tokens_propagation():
    """Confirms get_llm_provider propagates groq_max_tokens to GroqProvider without altering Gemini."""
    config = AppConfig()
    config.ai.provider = "groq"
    config.ai.groq_api_key = "gsk_dummy_mock_key"
    config.ai.groq_model = "llama-3.3-70b-versatile"
    config.ai.groq_max_tokens = 500

    provider = get_llm_provider(config)
    assert isinstance(provider, GroqProvider)
    assert provider.max_tokens == 500

    # Gemini provider ignores groq_max_tokens and maintains default behaviour
    config_gemini = AppConfig()
    config_gemini.ai.provider = "gemini"
    config_gemini.ai.gemini_api_key = "gemini_dummy_key"
    gemini_prov = get_llm_provider(config_gemini)
    assert isinstance(gemini_prov, GeminiProvider)
    assert not hasattr(gemini_prov, "groq_max_tokens")


def test_groq_structured_error_redacts_credentials(monkeypatch):
    """Confirms structured generation redacts credentials from unexpected exceptions."""
    monkeypatch.setenv("GROQ_API_KEY", "gsk_secret_token_12345")
    secret_key = "gsk_secret_token_12345"
    provider = GroqProvider(api_key=secret_key, model_name="llama-3.3-70b-versatile", max_retries=1)
    provider.client = MagicMock()
    provider.client.chat.completions.create.side_effect = Exception(
        f"API failed with authorization bearer {secret_key}"
    )

    with pytest.raises(LLMProviderError) as exc_info:
        provider.generate_structured("prompt", schema=SampleTaskPlan)

    err_str = str(exc_info.value)
    assert secret_key not in err_str
    assert "[REDACTED_SECRET]" in err_str


def test_groq_json_validate_failed_bounded_retries(monkeypatch):
    """Confirms server-side json_validate_failed errors are bounded to max 2 attempts and do not sleep."""
    monkeypatch.setenv("GROQ_API_KEY", "gsk_mock_dummy_key")
    provider = GroqProvider(
        api_key="gsk_mock_dummy_key", model_name="llama-3.3-70b-versatile", max_retries=5
    )
    provider.client = MagicMock()
    json_val_err = Exception("400 BadRequest: json_validate_failed: failed to validate JSON")
    provider.client.chat.completions.create.side_effect = json_val_err

    with pytest.raises(
        LLMProviderError, match="server-side JSON validation failed after 2 attempts"
    ):
        provider.generate_structured("prompt", schema=SampleTaskPlan)

    assert provider.client.chat.completions.create.call_count == 2


def test_groq_maximum_completion_tokens_fails_fast(monkeypatch):
    """Confirms completion token truncation fails fast on attempt 1 without repeating identical requests."""
    monkeypatch.setenv("GROQ_API_KEY", "gsk_mock_dummy_key")
    provider = GroqProvider(
        api_key="gsk_mock_dummy_key", model_name="llama-3.3-70b-versatile", max_retries=5
    )
    provider.client = MagicMock()
    trunc_err = Exception(
        "400 BadRequest: Maximum completion tokens reached before valid JSON was generated"
    )
    provider.client.chat.completions.create.side_effect = trunc_err

    with pytest.raises(LLMProviderError, match="Groq token limit unresolvable"):
        provider.generate_structured("prompt", schema=SampleTaskPlan)

    assert provider.client.chat.completions.create.call_count == 1


def test_groq_json_validate_failed_redacts_credentials(monkeypatch):
    """Confirms credentials are redacted when server-side JSON validation fails."""
    monkeypatch.setenv("GROQ_API_KEY", "gsk_secret_json_key_999")
    secret_key = "gsk_secret_json_key_999"
    provider = GroqProvider(api_key=secret_key, model_name="llama-3.3-70b-versatile", max_retries=1)
    provider.client = MagicMock()
    provider.client.chat.completions.create.side_effect = Exception(
        f"400 json_validate_failed with auth {secret_key}"
    )

    with pytest.raises(LLMProviderError) as exc_info:
        provider.generate_structured("prompt", schema=SampleTaskPlan)

    err_str = str(exc_info.value)
    assert secret_key not in err_str
    assert "[REDACTED_SECRET]" in err_str


def test_groq_json_validate_failed_with_max_completion_tokens_fails_fast(monkeypatch):
    """Confirms json_validate_failed due to max completion tokens reached fails fast immediately."""
    monkeypatch.setenv("GROQ_API_KEY", "gsk_mock_dummy_key")
    provider = GroqProvider(
        api_key="gsk_mock_dummy_key", model_name="llama-3.3-70b-versatile", max_retries=5
    )
    provider.client = MagicMock()
    trunc_err = Exception(
        "400 BadRequest: json_validate_failed: max completion tokens reached before generating a valid document"
    )
    provider.client.chat.completions.create.side_effect = trunc_err

    with pytest.raises(LLMProviderError, match="Groq token limit unresolvable"):
        provider.generate_structured("prompt", schema=SampleTaskPlan)

    # Must fail fast on attempt 1 without retrying
    assert provider.client.chat.completions.create.call_count == 1


def test_groq_tpm_under_limit_transient_rate_limit_with_seconds_delay(monkeypatch):
    """Confirms TPM limit where Requested <= Limit (e.g. Limit 1000, Used 859, Requested 1000) is transient."""
    monkeypatch.setattr("time.sleep", lambda s: None)
    monkeypatch.setenv("GROQ_API_KEY", "gsk_mock_dummy_key")
    provider = GroqProvider(
        api_key="gsk_mock_dummy_key", model_name="llama-3.3-70b-versatile", max_retries=3
    )
    provider.client = MagicMock()

    tpm_err = Exception(
        "Rate limit reached for model on tokens per minute (TPM): Limit 1000, Used 859, Requested 1000. Please try again in 51.54s."
    )
    mock_choice = MagicMock()
    mock_choice.message.content = (
        '{"task_id": "recovered_tpm", "summary": "ok", "target_files": []}'
    )
    provider.client.chat.completions.create.side_effect = [
        tpm_err,
        MagicMock(choices=[mock_choice]),
    ]

    res = provider.generate_structured("test", schema=SampleTaskPlan)
    assert res.task_id == "recovered_tpm"
    # Retried and succeeded on attempt 2
    assert provider.client.chat.completions.create.call_count == 2


def test_groq_json_validate_failed_empty_failed_generation_fails_fast(monkeypatch):
    """Confirms json_validate_failed with empty failed_generation fails fast immediately without retrying identical rejected request."""
    monkeypatch.setenv("GROQ_API_KEY", "gsk_mock_dummy_key")
    provider = GroqProvider(
        api_key="gsk_mock_dummy_key", model_name="llama-3.3-70b-versatile", max_retries=5
    )
    provider.client = MagicMock()
    empty_failed_gen_err = Exception(
        "Error code: 400 - {'error': {'message': \"Failed to validate JSON. Please adjust your prompt. See 'failed_generation' for more details.\", 'type': 'invalid_request_error', 'code': 'json_validate_failed', 'failed_generation': ''}}"
    )
    provider.client.chat.completions.create.side_effect = empty_failed_gen_err

    with pytest.raises(LLMProviderError, match="empty failed_generation"):
        provider.generate_structured("prompt", schema=SampleTaskPlan)

    # Must fail fast on attempt 1 without retrying
    assert provider.client.chat.completions.create.call_count == 1


def test_groq_generate_text_finish_reason_length_raises_error(monkeypatch):
    """Confirms GroqProvider raises LLMProviderError when output is truncated due to token limit (finish_reason='length')."""
    monkeypatch.setenv("GROQ_API_KEY", "gsk_mock_dummy_key")
    provider = GroqProvider(
        api_key="gsk_mock_dummy_key", model_name="llama-3.3-70b-versatile", max_retries=1
    )
    mock_choice = MagicMock()
    mock_choice.message.content = "incomplete code..."
    mock_choice.finish_reason = "length"
    mock_response = MagicMock(choices=[mock_choice])
    provider.client = MagicMock()
    provider.client.chat.completions.create.return_value = mock_response

    with pytest.raises(LLMProviderError, match="Groq output was truncated"):
        provider.generate_text("generate long file")
