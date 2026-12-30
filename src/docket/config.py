"""Runtime configuration loaded from environment variables and an optional .env file."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

# Supported Sarvam Token Factory chat models.
ALLOWED_SARVAM_LLM_MODELS: frozenset[str] = frozenset(
    {
        "deepseekv4.1-flash-1214",
        "deepseekv4.1-flash-1017",
        "deepseekv4.1-flash-1017-interactive",
        "deepseekv4-pro",
        "sarvam-105b",
        "sarvam-105b-conversations",
    }
)


def _strip_inline_comment(value: str) -> str:
    """Strip an unquoted trailing '# comment' from a .env value."""
    in_quote: str | None = None
    for idx, ch in enumerate(value):
        if ch in ('"', "'"):
            if in_quote is None:
                in_quote = ch
            elif in_quote == ch:
                in_quote = None
        elif ch == "#" and in_quote is None and (idx == 0 or value[idx - 1].isspace()):
            return value[:idx].rstrip()
    return value


def load_dotenv_file(env_path: Path | None = None) -> None:
    """Load key=value pairs from a local .env file without overriding existing env vars."""
    path = env_path or Path(".env")
    if not path.is_file():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export ") :].lstrip()
        key, raw_value = line.split("=", 1)
        key = key.strip()
        value = _strip_inline_comment(raw_value.strip())
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ('"', "'"):
            value = value[1:-1]
        if key and key not in os.environ:
            os.environ[key] = value


@dataclass(frozen=True)
class Thresholds:
    """Calibrated probability and policy thresholds for triage and routing."""

    prompt_injection: float = 0.50
    credential_phishing: float = 0.60
    upfront_payment: float = 0.65
    intent_scam_choice: float = 0.50
    spam_or_newsletter: float = 0.60
    spam_intent_choice: float = 0.55
    spam_intent_partner_guard: float = 0.45
    partnership_guard_for_spam: float = 0.40
    exclusivity_conflict: float = 0.55
    content_rule_violation: float = 0.60
    borderline_review: float = 0.35
    borderline_combined_min: float = 0.45
    other_non_deal_choice: float = 0.50
    usage_policy_violation: float = 0.65
    sensitive_details_request: float = 0.55
    same_deal_merge: float = 0.65
    missing_attachment_ref: float = 0.60
    uncertainty_low: float = 0.25
    uncertainty_high: float = 0.70
    high_severity_discount_pct: float = 25.0
    tight_deadline_days: int = 4
    extreme_barter_ratio: float = 0.15


@dataclass(frozen=True)
class AppConfig:
    """Typed runtime settings for decision model and chat LLM providers."""

    decision_provider: str
    llm_provider: str
    cloudflare_account_id: str | None
    cloudflare_api_token: str | None = field(repr=False)
    cloudflare_decision_model: str = "@cf/cloudflare/clef-2"
    nace_api_key: str | None = field(repr=False, default=None)
    nace_base_url: str = "https://console.nace.ai"
    nace_decision_model: str = "drex-max-v2.5"
    sarvam_api_key: str | None = field(repr=False, default=None)
    sarvam_base_url: str = "https://api.sarvam.ai/v2"
    sarvam_extract_model: str = "deepseekv4.1-flash-1214"
    sarvam_draft_model: str = "sarvam-105b-conversations"
    groq_api_key: str | None = field(repr=False, default=None)
    groq_extract_model: str = "qwen/qwen3.8-27b"
    groq_draft_model: str = "qwen/qwen3.8-27b"
    groq_fallback_models: tuple[str, ...] = ("qwen/qwen3.8-27b", "openai/gpt-oss-120b", "openai/gpt-oss-20b")
    request_timeout_s: float = 45.0
    max_retries: int = 4
    thresholds: Thresholds = Thresholds()

    @property
    def active_decision_model(self) -> str:
        if self.decision_provider == "cloudflare":
            return self.cloudflare_decision_model
        return self.nace_decision_model

    @property
    def active_extract_model(self) -> str:
        if self.llm_provider == "sarvam":
            return self.sarvam_extract_model
        return self.groq_extract_model

    @property
    def active_draft_model(self) -> str:
        if self.llm_provider == "sarvam":
            return self.sarvam_draft_model
        return self.groq_draft_model

    @classmethod
    def from_env(
        cls,
        *,
        decision_provider: str | None = None,
        decision_model: str | None = None,
        llm_provider: str | None = None,
        extract_model: str | None = None,
        draft_model: str | None = None,
        groq_extract_model: str | None = None,
        groq_draft_model: str | None = None,
    ) -> "AppConfig":
        load_dotenv_file()

        d_provider = (decision_provider or os.environ.get("DECISION_PROVIDER", "nace")).strip().lower()
        l_provider = (llm_provider or os.environ.get("LLM_PROVIDER", "groq")).strip().lower()

        cf_model = os.environ.get("CLOUDFLARE_DECISION_MODEL", "@cf/cloudflare/clef-2").strip()
        nace_model = os.environ.get("NACE_DECISION_MODEL", "drex-max-v2.5").strip()

        if decision_model:
            if d_provider == "cloudflare":
                cf_model = decision_model
            elif d_provider == "nace":
                nace_model = decision_model

        g_extract = (groq_extract_model or os.environ.get("GROQ_EXTRACT_MODEL", "qwen/qwen3.8-27b")).strip()
        g_draft = (groq_draft_model or os.environ.get("GROQ_DRAFT_MODEL", "qwen/qwen3.8-27b")).strip()
        s_extract = os.environ.get("SARVAM_EXTRACT_MODEL", "deepseekv4.1-flash-1214").strip()
        s_draft = os.environ.get("SARVAM_DRAFT_MODEL", "sarvam-105b-conversations").strip()

        if extract_model:
            if l_provider == "sarvam":
                s_extract = extract_model
            else:
                g_extract = extract_model
        if draft_model:
            if l_provider == "sarvam":
                s_draft = draft_model
            else:
                g_draft = draft_model

        if l_provider == "sarvam":
            for m in (s_extract, s_draft):
                if m not in ALLOWED_SARVAM_LLM_MODELS:
                    raise ValueError(
                        f"Unsupported Sarvam LLM model {m!r}. Supported models: "
                        f"{sorted(ALLOWED_SARVAM_LLM_MODELS)}"
                    )

        return cls(
            decision_provider=d_provider,
            llm_provider=l_provider,
            cloudflare_account_id=os.environ.get("CLOUDFLARE_ACCOUNT_ID") or None,
            cloudflare_api_token=os.environ.get("CLOUDFLARE_API_TOKEN") or None,
            cloudflare_decision_model=cf_model,
            nace_api_key=os.environ.get("NACE_API_KEY") or None,
            nace_base_url=os.environ.get("NACE_BASE_URL", "https://console.nace.ai").rstrip("/"),
            nace_decision_model=nace_model,
            sarvam_api_key=os.environ.get("SARVAM_API_KEY") or None,
            sarvam_base_url=os.environ.get("SARVAM_BASE_URL", "https://api.sarvam.ai/v2").rstrip("/"),
            sarvam_extract_model=s_extract,
            sarvam_draft_model=s_draft,
            groq_api_key=os.environ.get("GROQ_API_KEY") or None,
            groq_extract_model=g_extract,
            groq_draft_model=g_draft,
            groq_fallback_models=("qwen/qwen3.8-27b", "openai/gpt-oss-120b", "openai/gpt-oss-20b"),
        )
