"""Typed Pydantic v2 schemas for pipeline inputs, stage traces, and outputs."""

from __future__ import annotations

import email.utils
from datetime import date
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

EmailCategory = Literal[
    "deal_offer",
    "needs_more_info",
    "not_a_fit",
    "scam_or_phishing",
    "spam",
]

RecommendedAction = Literal[
    "accept",
    "negotiate",
    "ask_for_details",
    "decline",
    "ignore_or_report",
]

PaymentType = Literal[
    "cash",
    "gifting",
    "hybrid",
    "commission_only",
    "unknown",
]

RiskSeverity = Literal["critical", "high", "medium", "low"]


# ---------------------------------------------------------------------------
# Input Schemas
# ---------------------------------------------------------------------------


class ExclusivityRule(BaseModel):
    brand: str
    category: str
    until: date
    terms: str


class CreatorProfile(BaseModel):
    name: str
    email: str
    niche: str
    languages: list[str] = Field(default_factory=list)
    platforms: dict[str, dict[str, Any]] = Field(default_factory=dict)
    base_rates_inr: dict[str, int]
    currency_note: str = "Accepts INR and USD. Use 1 USD = 84 INR for comparisons."
    exchange_rates_to_inr: dict[str, float] = Field(default_factory=dict)
    current_exclusivity: list[ExclusivityRule] = Field(default_factory=list)
    content_rules: list[str] = Field(default_factory=list)
    usage_rights_policy: str = ""
    today: date = Field(default_factory=date.today)


class Email(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    id: str
    received_at: str
    from_addr: str = Field(alias="from")
    subject: str
    body: str
    attachments: list[str] = Field(default_factory=list)

    @property
    def sender_email(self) -> str:
        _, addr = email.utils.parseaddr(self.from_addr)
        return (addr or self.from_addr).strip().lower()

    @property
    def sender_domain(self) -> str:
        addr = self.sender_email
        if "@" not in addr:
            return ""
        return addr.rsplit("@", 1)[-1].strip().lower()


# ---------------------------------------------------------------------------
# Telemetry Schema
# ---------------------------------------------------------------------------


class CallTelemetry(BaseModel):
    stage: str
    provider: str
    model: str
    email_or_deal_id: str
    input_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    latency_ms: float = 0.0
    estimated_cost_usd: float = 0.0
    retries: int = 0
    attempts: int = 1
    error: str | None = None


# ---------------------------------------------------------------------------
# Stage 1: System One Decision Model Output
# ---------------------------------------------------------------------------


class DecisionGateResult(BaseModel):
    email_id: str
    provider: str
    model: str
    intent_choice: str
    intent_probabilities: dict[str, float]
    intent_confidence: float
    signals: dict[str, float]
    quarantined: bool
    quarantine_reason: str | None = None
    low_confidence_signals: list[str] = Field(default_factory=list)
    telemetry: CallTelemetry


# ---------------------------------------------------------------------------
# Stage 2: Structured Extraction Output
# ---------------------------------------------------------------------------


class DeliverableItem(BaseModel):
    rate_key: str
    raw_description: str
    quantity: int = Field(ge=1, default=1)
    platform: str | None = None


class ExtractedDealTerms(BaseModel):
    brand: str | None = None
    agency: str | None = None
    contact_name: str | None = None
    campaign_topic: str | None = None
    product_category: str | None = None
    deliverables: list[DeliverableItem] = Field(default_factory=list)
    fee_amount: float | None = None
    currency: str | None = None
    payment_type: PaymentType = "unknown"
    cash_amount: float | None = None
    gifting_value: float | None = None
    deadline_start: str | None = None
    deadline_end: str | None = None
    deadline_raw: str | None = None
    usage_rights_months: int | None = None
    usage_rights_perpetual: bool = False
    whitelisting_requested: bool = False
    usage_rights_raw: str | None = None
    language: str = "English"
    refers_to_prior_email: bool = False
    deliverables_optional: bool = False
    missing_details: list[str] = Field(default_factory=list)


class EmailExtractionRecord(BaseModel):
    email_id: str
    skipped: bool = False
    skip_reason: str | None = None
    terms: ExtractedDealTerms | None = None
    telemetry: CallTelemetry | None = None


# ---------------------------------------------------------------------------
# Stage 3: Grouping, Valuation, Policy & Routing Output
# ---------------------------------------------------------------------------


class RiskFlag(BaseModel):
    code: str
    severity: RiskSeverity
    reason: str
    source: Literal["deterministic", "decision_model", "hybrid"]
    evidence: dict[str, Any] = Field(default_factory=dict)


class TermChange(BaseModel):
    email_id: str
    field: str
    previous: Any
    current: Any


class DeliverableValuationLine(BaseModel):
    rate_key: str
    raw_description: str
    quantity: int
    unit_rate_inr: int | None
    subtotal_inr: int | None


class DealValuation(BaseModel):
    currency: str | None = None
    fx_rate_to_inr: float | None = None
    offered_total_inr: float | None = None
    cash_inr: float | None = None
    gifting_inr: float | None = None
    expected_base_rate_inr: float | None = None
    delta_inr: float | None = None
    delta_pct: float | None = None
    deliverable_breakdown: list[DeliverableValuationLine] = Field(default_factory=list)
    unpriced_deliverables: list[str] = Field(default_factory=list)


class GroupingDecisionTrace(BaseModel):
    email_a_id: str
    email_b_id: str
    method: Literal["deterministic_thread", "decision_model_pairwise", "deterministic_reject"]
    same_deal: bool
    probability: float | None = None
    reason: str
    telemetry: CallTelemetry | None = None


class DealReport(BaseModel):
    deal_id: str
    email_ids: list[str]
    category: EmailCategory
    brand: str | None = None
    agency: str | None = None
    contacts: list[str] = Field(default_factory=list)
    sender_domains: list[str] = Field(default_factory=list)
    latest_terms: ExtractedDealTerms | None = None
    term_changes: list[TermChange] = Field(default_factory=list)
    valuation: DealValuation | None = None
    risk_flags: list[RiskFlag] = Field(default_factory=list)
    recommended_action: RecommendedAction
    action_rationale: str
    draft_reply: str | None = None
    draft_safety_passed: bool | None = None
    draft_telemetry: CallTelemetry | None = None


class EmailClassificationSummary(BaseModel):
    email_id: str
    deal_id: str
    category: EmailCategory
    recommended_action: RecommendedAction
    risk_flag_codes: list[str]
    quarantined: bool
    decision_intent: str
    decision_confidence: float


class PipelineMetrics(BaseModel):
    total_emails: int
    total_deals: int
    quarantined_emails: int
    llm_extraction_calls: int
    llm_extraction_skipped: int
    llm_draft_calls: int
    decision_model_calls: int
    total_input_tokens: int
    total_output_tokens: int
    total_reasoning_tokens: int
    total_latency_ms: float
    avg_latency_per_email_ms: float
    total_estimated_cost_usd: float
    avg_cost_per_email_usd: float
    projected_1000_emails_cost_usd: float
    by_stage: dict[str, dict[str, Any]] = Field(default_factory=dict)


class PipelineOutput(BaseModel):
    creator_name: str
    reference_today: date
    decision_provider: str
    decision_model: str
    llm_extract_model: str
    llm_draft_model: str
    email_classifications: list[EmailClassificationSummary]
    deals: list[DealReport]
    decision_traces: list[DecisionGateResult]
    extraction_traces: list[EmailExtractionRecord]
    grouping_traces: list[GroupingDecisionTrace]
    metrics: PipelineMetrics
    summary_markdown: str
