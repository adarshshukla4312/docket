"""OpenAI-compatible chat LLM client supporting Groq and Sarvam Token Factory."""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any

from docket.config import ALLOWED_SARVAM_LLM_MODELS, AppConfig
from docket.models import CallTelemetry

# Published reference rates ($/1M tokens, input / output) for cost estimates.
# Sarvam Token Factory INR rates converted at 84 INR/USD.
LLM_PRICE_PER_M: dict[str, tuple[float, float]] = {
    "qwen/qwen3.8-27b": (0.20, 0.60),
    "openai/gpt-oss-20b": (0.10, 0.50),
    "openai/gpt-oss-120b": (0.15, 0.75),
    "sarvam-105b": (0.119, 0.298),
    "sarvam-105b-conversations": (0.119, 0.298),
    "deepseekv4.1-flash-1214": (0.167, 0.655),
    "deepseekv4.1-flash-1017": (0.167, 0.655),
    "deepseekv4.1-flash-1017-interactive": (0.167, 0.655),
    "deepseekv4-pro": (0.35, 1.20),
}

REASONING_MODELS: frozenset[str] = frozenset(
    {
        "openai/gpt-oss-20b",
        "openai/gpt-oss-120b",
        "deepseekv4.1-flash-1214",
        "deepseekv4.1-flash-1017",
        "deepseekv4.1-flash-1017-interactive",
        "deepseekv4-pro",
        "sarvam-105b",
    }
)


@dataclass(frozen=True)
class LLMResponse:
    model: str
    content: str
    parsed_json: dict[str, Any] | None
    telemetry: CallTelemetry


class LLMClientError(RuntimeError):
    """Raised when an LLM API call fails after retries and fallbacks."""


class _AuthError(LLMClientError):
    """Non-retryable authentication or authorization failure."""


class _DailyQuotaExceeded(LLMClientError):
    """Signals immediate model rotation when a model hits its daily quota."""


class _ModelUnavailable(LLMClientError):
    """Signals immediate model rotation when a model is missing or unsupported."""


def _parse_reset_duration_seconds(raw: str | None) -> float | None:
    if not raw:
        return None
    total = 0.0
    matched = False
    for val, unit in re.findall(r"([0-9]+(?:\.[0-9]+)?)(ms|s|m|h)", raw):
        matched = True
        num = float(val)
        if unit == "ms":
            total += num / 1000.0
        elif unit == "s":
            total += num
        elif unit == "m":
            total += num * 60.0
        elif unit == "h":
            total += num * 3600.0
    return total if matched else None


def _strip_json_fences(text: str) -> str:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


class LLMClient:
    """Telemetry-instrumented OpenAI-compatible chat client for Groq and Sarvam."""

    GROQ_ENDPOINT = "https://api.groq.com/openai/v1/chat/completions"

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.provider = config.llm_provider
        if self.provider == "groq":
            if not config.groq_api_key:
                raise LLMClientError("GROQ_API_KEY is missing.")
            self.endpoint = self.GROQ_ENDPOINT
            self.api_key = config.groq_api_key
        elif self.provider == "sarvam":
            if not config.sarvam_api_key:
                raise LLMClientError("SARVAM_API_KEY is missing.")
            self.endpoint = f"{config.sarvam_base_url}/chat/completions"
            self.api_key = config.sarvam_api_key
        else:
            raise LLMClientError(f"Unsupported LLM_PROVIDER={self.provider!r}. Expected 'groq' or 'sarvam'.")

        self._daily_exhausted_models: set[str] = set()
        self._unavailable_models: set[str] = set()

    def _candidate_models(self, preferred_model: str) -> list[str]:
        if self.provider == "sarvam":
            if preferred_model not in ALLOWED_SARVAM_LLM_MODELS:
                raise LLMClientError(
                    f"Model {preferred_model!r} is not supported on Sarvam provider. "
                    f"Supported models: {sorted(ALLOWED_SARVAM_LLM_MODELS)}"
                )
            return [preferred_model]
        ordered = [preferred_model, *[m for m in self.config.groq_fallback_models if m != preferred_model]]
        blocked = self._daily_exhausted_models | self._unavailable_models
        return [m for m in ordered if m not in blocked]

    def chat(
        self,
        *,
        model: str,
        system_prompt: str,
        user_prompt: str,
        stage: str,
        entity_id: str,
        json_schema: dict[str, Any] | None = None,
        schema_name: str = "structured_output",
        temperature: float = 0.0,
        max_tokens: int = 1200,
    ) -> LLMResponse:
        candidates = self._candidate_models(model)
        if not candidates:
            raise LLMClientError(f"All configured {self.provider} models are exhausted or unavailable.")

        last_err: Exception | None = None
        for active_model in candidates:
            try:
                return self._call_single_model(
                    model=active_model,
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    stage=stage,
                    entity_id=entity_id,
                    json_schema=json_schema,
                    schema_name=schema_name,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
            except _AuthError:
                raise
            except _DailyQuotaExceeded as exc:
                self._daily_exhausted_models.add(active_model)
                last_err = exc
                continue
            except _ModelUnavailable as exc:
                self._unavailable_models.add(active_model)
                last_err = exc
                continue
            except LLMClientError as exc:
                last_err = exc
                continue

        raise LLMClientError(f"{self.provider} failed across models {candidates} for {entity_id}: {last_err}")

    def _call_single_model(
        self,
        *,
        model: str,
        system_prompt: str,
        user_prompt: str,
        stage: str,
        entity_id: str,
        json_schema: dict[str, Any] | None,
        schema_name: str,
        temperature: float,
        max_tokens: int,
    ) -> LLMResponse:
        # Reasoning models spend part of the output budget on internal reasoning tokens.
        effective_budget = max(max_tokens, 2048) if model in REASONING_MODELS else max_tokens

        payload: dict[str, Any] = {
            "model": model,
            "temperature": temperature,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        if self.provider == "sarvam":
            payload["max_tokens"] = effective_budget
        else:
            payload["max_completion_tokens"] = effective_budget
        if model in REASONING_MODELS:
            payload["reasoning_effort"] = "low"

        if json_schema is not None:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": schema_name,
                    "strict": True,
                    "schema": json_schema,
                },
            }

        encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "User-Agent": "docket/0.1",
        }

        retries = 0
        t_start = time.perf_counter()

        for attempt in range(self.config.max_retries + 1):
            req = urllib.request.Request(self.endpoint, data=encoded, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=self.config.request_timeout_s) as resp:
                    resp_headers = {k.lower(): v for k, v in resp.headers.items()}
                    raw = json.loads(resp.read().decode("utf-8"))

                if self.provider == "groq":
                    rem_tok = resp_headers.get("x-ratelimit-remaining-tokens")
                    if rem_tok and rem_tok.isdigit() and int(rem_tok) < 1200:
                        reset_s = _parse_reset_duration_seconds(resp_headers.get("x-ratelimit-reset-tokens"))
                        if reset_s and reset_s <= 15.0:
                            time.sleep(min(reset_s + 0.25, 10.0))

                choice = (raw.get("choices") or [{}])[0]
                finish_reason = choice.get("finish_reason")
                content = ((choice.get("message") or {}).get("content") or "").strip()

                if not content and finish_reason == "length":
                    raise LLMClientError(
                        f"{self.provider} ({model}) exhausted output budget ({effective_budget} tokens) "
                        f"with empty content on {entity_id}."
                    )

                parsed: dict[str, Any] | None = None
                if json_schema is not None:
                    parsed = json.loads(_strip_json_fences(content))

                total_latency_ms = (time.perf_counter() - t_start) * 1000.0
                usage = raw.get("usage") or {}
                in_tok = int(usage.get("prompt_tokens") or 0)
                out_tok = int(usage.get("completion_tokens") or 0)
                details = usage.get("completion_tokens_details") or {}
                reasoning_tok = int(details.get("reasoning_tokens") or 0)

                in_rate, out_rate = LLM_PRICE_PER_M.get(model, (0.20, 0.60))
                cost_usd = (in_tok / 1_000_000.0) * in_rate + (out_tok / 1_000_000.0) * out_rate

                telemetry = CallTelemetry(
                    stage=stage,
                    provider=self.provider,
                    model=str(raw.get("model") or model),
                    email_or_deal_id=entity_id,
                    input_tokens=in_tok,
                    output_tokens=out_tok,
                    reasoning_tokens=reasoning_tok,
                    latency_ms=round(total_latency_ms, 2),
                    estimated_cost_usd=round(cost_usd, 8),
                    retries=retries,
                    attempts=retries + 1,
                )
                return LLMResponse(
                    model=telemetry.model,
                    content=content,
                    parsed_json=parsed,
                    telemetry=telemetry,
                )
            except (LLMClientError, _AuthError, _DailyQuotaExceeded, _ModelUnavailable):
                raise
            except urllib.error.HTTPError as exc:
                err_body = exc.read().decode("utf-8", errors="replace")[:600]
                lowered = err_body.lower()
                if exc.code in (401, 403):
                    raise _AuthError(
                        f"{self.provider} authentication failed (HTTP {exc.code}) on {entity_id}: {err_body}"
                    ) from exc
                if exc.code == 404 or (
                    exc.code == 400
                    and any(
                        tok in lowered
                        for tok in ("model_not_found", "decommissioned", "does not exist", "unsupported model")
                    )
                ):
                    raise _ModelUnavailable(
                        f"{self.provider} model {model!r} unavailable (HTTP {exc.code}) on {entity_id}: {err_body}"
                    ) from exc
                if exc.code == 429:
                    retry_after = exc.headers.get("Retry-After") if exc.headers else None
                    retry_after_s = (
                        float(retry_after)
                        if retry_after and re.match(r"^[0-9]+(\.[0-9]+)?$", retry_after)
                        else None
                    )
                    if (
                        "requests per day" in lowered
                        or "tokens per day" in lowered
                        or "(rpd)" in lowered
                        or "(tpd)" in lowered
                        or (retry_after_s is not None and retry_after_s > 30.0)
                    ):
                        raise _DailyQuotaExceeded(
                            f"{model} daily/long quota exceeded (retry_after={retry_after_s}s): {err_body}"
                        ) from exc
                    if attempt < self.config.max_retries:
                        retries += 1
                        wait_s = min(retry_after_s, 25.0) if retry_after_s is not None else min(3.0 * (attempt + 1), 20.0)
                        time.sleep(wait_s)
                        continue
                if exc.code in (500, 502, 503, 504) and attempt < self.config.max_retries:
                    retries += 1
                    time.sleep(min(2.0**attempt, 10.0))
                    continue
                raise LLMClientError(f"{self.provider} HTTP {exc.code} ({model}) on {entity_id}: {err_body}") from exc
            except json.JSONDecodeError as exc:
                if attempt < self.config.max_retries:
                    retries += 1
                    time.sleep(0.5)
                    continue
                raise LLMClientError(f"{self.provider} invalid JSON ({model}) on {entity_id}: {exc}") from exc
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                if attempt < self.config.max_retries:
                    retries += 1
                    time.sleep(min(1.5**attempt, 8.0))
                    continue
                raise LLMClientError(f"{self.provider} error ({model}) on {entity_id}: {exc}") from exc

        raise LLMClientError(f"{self.provider} retries exhausted ({model}) on {entity_id}")
