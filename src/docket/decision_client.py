"""Unified System One decision model client for Cloudflare Workers AI and Nace.AI."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any

from docket.config import AppConfig
from docket.models import CallTelemetry

# Published unit prices per 1M input tokens in USD (output tokens are $0).
DECISION_INPUT_PRICE_PER_M: dict[str, float] = {
    "@cf/cloudflare/clef-2": 0.24,
    "clef-2": 0.24,
    "@cf/cloudflare/clef": 0.24,
    "clef": 0.24,
    "@cf/cloudflare/clef-flash": 0.09,
    "clef-flash": 0.09,
    "@cf/cloudflare/clef-omni": 0.15,
    "clef-omni": 0.15,
    "drex-max-v2.5": 0.035,
    "drex-max-v2": 0.035,
    "drex-latest": 0.035,
}


@dataclass(frozen=True)
class SystemOneResponse:
    provider: str
    model: str
    answers: dict[str, dict[str, Any]]
    telemetry: CallTelemetry


class DecisionClientError(RuntimeError):
    """Raised when a System One decision request fails."""


class SystemOneDecisionClient:
    """Wire-compatible System One client for Cloudflare Clef and Nace Drex Max."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.provider = config.decision_provider
        if self.provider == "cloudflare":
            if not config.cloudflare_account_id or not config.cloudflare_api_token:
                raise DecisionClientError(
                    "Cloudflare provider selected but CLOUDFLARE_ACCOUNT_ID / CLOUDFLARE_API_TOKEN are missing."
                )
            self.model_id = config.cloudflare_decision_model
        elif self.provider == "nace":
            if not config.nace_api_key:
                raise DecisionClientError("Nace provider selected but NACE_API_KEY is missing.")
            self.model_id = config.nace_decision_model
        else:
            raise DecisionClientError(
                f"Unsupported DECISION_PROVIDER={self.provider!r}. Expected 'cloudflare' or 'nace'."
            )

    def _build_request(
        self,
        state: Any,
        questions: dict[str, dict[str, Any]],
    ) -> tuple[str, dict[str, str], dict[str, Any]]:
        if self.provider == "cloudflare":
            cf_path_model = self.model_id
            short_model = cf_path_model.rsplit("/", 1)[-1]
            url = (
                f"https://api.cloudflare.com/client/v4/accounts/"
                f"{self.config.cloudflare_account_id}/ai/run/{cf_path_model}"
            )
            headers = {
                "Authorization": f"Bearer {self.config.cloudflare_api_token}",
                "Content-Type": "application/json",
                "User-Agent": "docket/0.1",
            }
            payload = {
                "model": short_model,
                "state": state,
                "questions": questions,
            }
            return url, headers, payload

        url = f"{self.config.nace_base_url}/v1/systemone"
        headers = {
            "Authorization": f"Bearer {self.config.nace_api_key}",
            "Content-Type": "application/json",
            "User-Agent": "docket/0.1",
        }
        payload = {
            "model": self.model_id,
            "state": state,
            "questions": questions,
        }
        return url, headers, payload

    def _parse_response(self, raw: dict[str, Any]) -> tuple[str, dict[str, dict[str, Any]], int, int]:
        if self.provider == "cloudflare":
            if not raw.get("success", False):
                raise DecisionClientError(f"Cloudflare API returned success=false: {raw.get('errors')}")
            body = raw.get("result", {})
        else:
            body = raw

        resolved_model = str(body.get("model") or self.model_id)
        answers = body.get("answers")
        if not isinstance(answers, dict):
            raise DecisionClientError(f"Unexpected decision model payload (missing 'answers'): {body}")

        usage = body.get("usage") or {}
        input_tokens = int(usage.get("input_tokens") or 0)
        output_tokens = int(usage.get("output_tokens") or 0)
        return resolved_model, answers, input_tokens, output_tokens

    def decide(
        self,
        *,
        state: Any,
        questions: dict[str, dict[str, Any]],
        stage: str,
        entity_id: str,
    ) -> SystemOneResponse:
        """Evaluate 1 to 64 typed System One questions in a single forward pass."""
        if not questions or len(questions) > 64:
            raise ValueError(f"System One requires 1..64 questions, got {len(questions)}")

        url, headers, payload = self._build_request(state, questions)
        encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")

        retries = 0
        last_err: Exception | None = None
        t_start = time.perf_counter()

        for attempt in range(self.config.max_retries + 1):
            req = urllib.request.Request(url, data=encoded, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=self.config.request_timeout_s) as resp:
                    raw = json.loads(resp.read().decode("utf-8"))
                resolved_model, answers, in_tok, out_tok = self._parse_response(raw)
                total_latency_ms = (time.perf_counter() - t_start) * 1000.0
                price_per_m = DECISION_INPUT_PRICE_PER_M.get(
                    resolved_model,
                    DECISION_INPUT_PRICE_PER_M.get(self.model_id, 0.24),
                )
                cost_usd = (in_tok / 1_000_000.0) * price_per_m
                telemetry = CallTelemetry(
                    stage=stage,
                    provider=self.provider,
                    model=resolved_model,
                    email_or_deal_id=entity_id,
                    input_tokens=in_tok,
                    output_tokens=out_tok,
                    latency_ms=round(total_latency_ms, 2),
                    estimated_cost_usd=round(cost_usd, 8),
                    retries=retries,
                    attempts=retries + 1,
                )
                return SystemOneResponse(
                    provider=self.provider,
                    model=resolved_model,
                    answers=answers,
                    telemetry=telemetry,
                )
            except DecisionClientError:
                raise
            except urllib.error.HTTPError as exc:
                err_body = exc.read().decode("utf-8", errors="replace")[:500]
                last_err = DecisionClientError(
                    f"{self.provider} HTTP {exc.code} on {entity_id}: {err_body}"
                )
                if exc.code == 429 and (
                    '"code":4006' in err_body.replace(" ", "") or "daily free allocation" in err_body.lower()
                ):
                    raise last_err from exc
                if exc.code in (429, 500, 502, 503, 504, 529) and attempt < self.config.max_retries:
                    retries += 1
                    retry_after = exc.headers.get("Retry-After") if exc.headers else None
                    sleep_s = float(retry_after) if retry_after and retry_after.isdigit() else min(2.0**attempt, 10.0)
                    time.sleep(sleep_s)
                    continue
                raise last_err from exc
            except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
                last_err = exc
                if attempt < self.config.max_retries:
                    retries += 1
                    time.sleep(min(1.5**attempt, 8.0))
                    continue
                raise DecisionClientError(f"{self.provider} request failed on {entity_id}: {exc}") from exc

        raise DecisionClientError(f"{self.provider} exhausted retries on {entity_id}: {last_err}")
