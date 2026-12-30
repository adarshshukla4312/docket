"""End-to-end pipeline orchestrator, metrics aggregation, and offline trace replay."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

from docket.config import AppConfig
from docket.decision_client import SystemOneDecisionClient
from docket.decision_gate import evaluate_email_gate
from docket.extractor import extract_email_terms
from docket.grouper import group_emails_into_deals
from docket.llm_client import LLMClient
from docket.models import (
    CallTelemetry,
    CreatorProfile,
    DealReport,
    DecisionGateResult,
    Email,
    EmailClassificationSummary,
    EmailExtractionRecord,
    GroupingDecisionTrace,
    PipelineMetrics,
    PipelineOutput,
)
from docket.responder import audit_draft_reply, generate_draft_reply, render_summary_markdown
from docket.rules import evaluate_deal_group


def _aggregate_metrics(
    *,
    total_emails: int,
    deals: list[DealReport],
    gates: list[DecisionGateResult],
    extractions: list[EmailExtractionRecord],
    all_telemetry: list[CallTelemetry],
) -> PipelineMetrics:
    by_stage: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "calls": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "reasoning_tokens": 0,
            "latency_ms": 0.0,
            "estimated_cost_usd": 0.0,
            "retries": 0,
            "attempts": 0,
        }
    )

    total_in = 0
    total_out = 0
    total_reason = 0
    total_lat = 0.0
    total_cost = 0.0

    for t in all_telemetry:
        total_in += t.input_tokens
        total_out += t.output_tokens
        total_reason += t.reasoning_tokens
        total_lat += t.latency_ms
        total_cost += t.estimated_cost_usd

        st = by_stage[t.stage]
        st["calls"] += 1
        st["input_tokens"] += t.input_tokens
        st["output_tokens"] += t.output_tokens
        st["reasoning_tokens"] += t.reasoning_tokens
        st["latency_ms"] = round(st["latency_ms"] + t.latency_ms, 2)
        st["estimated_cost_usd"] = round(st["estimated_cost_usd"] + t.estimated_cost_usd, 8)
        st["retries"] += t.retries
        st["attempts"] += t.attempts

    for st in by_stage.values():
        calls = max(st["calls"], 1)
        st["avg_latency_ms"] = round(st["latency_ms"] / calls, 2)

    denom = max(total_emails, 1)
    avg_cost = total_cost / denom
    return PipelineMetrics(
        total_emails=total_emails,
        total_deals=len(deals),
        quarantined_emails=sum(1 for g in gates if g.quarantined),
        llm_extraction_calls=sum(1 for e in extractions if not e.skipped),
        llm_extraction_skipped=sum(1 for e in extractions if e.skipped),
        llm_draft_calls=sum(1 for d in deals if d.draft_telemetry is not None),
        decision_model_calls=sum(
            1 for t in all_telemetry if t.stage in ("L1_decision_gate", "L3_pairwise_grouping")
        ),
        total_input_tokens=total_in,
        total_output_tokens=total_out,
        total_reasoning_tokens=total_reason,
        total_latency_ms=round(total_lat, 2),
        avg_latency_per_email_ms=round(total_lat / denom, 2),
        total_estimated_cost_usd=round(total_cost, 6),
        avg_cost_per_email_usd=round(avg_cost, 6),
        projected_1000_emails_cost_usd=round(avg_cost * 1000.0, 4),
        by_stage=dict(by_stage),
    )


def _format_actual_models(telemetries: list[CallTelemetry], fallback: str) -> str:
    models = sorted({f"{t.provider}/{t.model}" for t in telemetries if t.model})
    return ", ".join(models) if models else fallback


def run_pipeline(
    emails: list[Email],
    profile: CreatorProfile,
    config: AppConfig,
    *,
    skip_drafts: bool = False,
    decision_client: SystemOneDecisionClient | None = None,
    llm_client: LLMClient | None = None,
) -> PipelineOutput:
    """Execute the full four-stage inbox processing pipeline."""
    d_client = decision_client or SystemOneDecisionClient(config)
    l_client = llm_client or LLMClient(config)
    emails_by_id = {e.id: e for e in emails}

    all_telemetry: list[CallTelemetry] = []

    # Stage 1: System One decision gate (runs on every email).
    gates_by_id: dict[str, DecisionGateResult] = {}
    decision_traces: list[DecisionGateResult] = []
    for email in emails:
        gate = evaluate_email_gate(email, profile, d_client, config.thresholds)
        gates_by_id[email.id] = gate
        decision_traces.append(gate)
        all_telemetry.append(gate.telemetry)

    # Stage 2: Structured extraction (bypassed for blocked, spam, and non-deal mail).
    extractions_by_id: dict[str, EmailExtractionRecord] = {}
    extraction_traces: list[EmailExtractionRecord] = []
    for email in emails:
        ext = extract_email_terms(email, gates_by_id[email.id], profile, l_client, config)
        extractions_by_id[email.id] = ext
        extraction_traces.append(ext)
        if ext.telemetry is not None:
            all_telemetry.append(ext.telemetry)

    # Stage 3A: Chronological deal grouping.
    grouped_emails, grouping_traces = group_emails_into_deals(
        emails=emails,
        gates=gates_by_id,
        extractions=extractions_by_id,
        decision_client=d_client,
        thresholds=config.thresholds,
    )
    for gt in grouping_traces:
        if gt.telemetry is not None:
            all_telemetry.append(gt.telemetry)

    # Stage 3B & Stage 4: Deterministic rules, valuation, grounded drafts, and safety audit.
    deals: list[DealReport] = []
    for idx, grp in enumerate(grouped_emails, start=1):
        deal_id = f"D-{idx:02d}"
        deal = evaluate_deal_group(
            deal_id=deal_id,
            group_emails=grp,
            gates=gates_by_id,
            extractions=extractions_by_id,
            profile=profile,
            thresholds=config.thresholds,
        )
        if not skip_drafts:
            deal = generate_draft_reply(deal, profile, l_client, config)
            if deal.draft_telemetry is not None:
                all_telemetry.append(deal.draft_telemetry)
        deals.append(deal)

    deal_by_email = {eid: d for d in deals for eid in d.email_ids}
    email_summaries = [
        EmailClassificationSummary(
            email_id=email.id,
            deal_id=deal_by_email[email.id].deal_id,
            category=deal_by_email[email.id].category,
            recommended_action=deal_by_email[email.id].recommended_action,
            risk_flag_codes=[f.code for f in deal_by_email[email.id].risk_flags],
            quarantined=gates_by_id[email.id].quarantined,
            decision_intent=gates_by_id[email.id].intent_choice,
            decision_confidence=gates_by_id[email.id].intent_confidence,
        )
        for email in emails
    ]

    metrics = _aggregate_metrics(
        total_emails=len(emails),
        deals=deals,
        gates=decision_traces,
        extractions=extraction_traces,
        all_telemetry=all_telemetry,
    )
    summary_md = render_summary_markdown(profile, deals, metrics, emails_by_id=emails_by_id)

    extract_tels = [e.telemetry for e in extraction_traces if e.telemetry is not None]
    draft_tels = [d.draft_telemetry for d in deals if d.draft_telemetry is not None]
    decision_tels = [g.telemetry for g in decision_traces if g.telemetry is not None]
    actual_decision_model = _format_actual_models(decision_tels, d_client.model_id)
    if "/" in actual_decision_model and actual_decision_model.startswith(f"{d_client.provider}/"):
        actual_decision_model = actual_decision_model.split("/", 1)[1]

    return PipelineOutput(
        creator_name=profile.name,
        reference_today=profile.today,
        decision_provider=d_client.provider,
        decision_model=actual_decision_model,
        llm_extract_model=_format_actual_models(extract_tels, "none"),
        llm_draft_model="skipped" if skip_drafts else _format_actual_models(draft_tels, "none"),
        email_classifications=email_summaries,
        deals=deals,
        decision_traces=decision_traces,
        extraction_traces=extraction_traces,
        grouping_traces=grouping_traces,
        metrics=metrics,
        summary_markdown=summary_md,
    )


def replay_pipeline_from_trace(
    trace_path: Path,
    emails: list[Email],
    profile: CreatorProfile,
    config: AppConfig,
) -> PipelineOutput:
    """Re-run grouping, deterministic rules, draft audits, and briefing offline from a saved trace."""
    saved = PipelineOutput.model_validate_json(trace_path.read_text(encoding="utf-8"))
    emails_by_id = {e.id: e for e in emails}
    gates_by_id = {g.email_id: g for g in saved.decision_traces}
    exts_by_id = {e.email_id: e for e in saved.extraction_traces}

    cached_pairwise: dict[tuple[str, str], GroupingDecisionTrace] = {}
    for gt in saved.grouping_traces:
        if gt.method == "decision_model_pairwise":
            cached_pairwise[(gt.email_a_id, gt.email_b_id)] = gt

    saved_drafts_by_key: dict[frozenset[str], tuple[str | None, CallTelemetry | None]] = {
        frozenset(d.email_ids): (d.draft_reply, d.draft_telemetry) for d in saved.deals
    }

    grouped_emails, grouping_traces = group_emails_into_deals(
        emails=emails,
        gates=gates_by_id,
        extractions=exts_by_id,
        decision_client=None,
        thresholds=config.thresholds,
        cached_pairwise=cached_pairwise,
    )

    exclusive_brands = [ex.brand for ex in profile.current_exclusivity]
    replayed_deals: list[DealReport] = []
    all_telemetry: list[CallTelemetry] = [g.telemetry for g in saved.decision_traces if g.telemetry is not None]
    all_telemetry.extend(e.telemetry for e in saved.extraction_traces if e.telemetry is not None)
    all_telemetry.extend(gt.telemetry for gt in grouping_traces if gt.telemetry is not None)

    for idx, grp in enumerate(grouped_emails, start=1):
        deal_id = f"D-{idx:02d}"
        new_deal = evaluate_deal_group(
            deal_id=deal_id,
            group_emails=grp,
            gates=gates_by_id,
            extractions=exts_by_id,
            profile=profile,
            thresholds=config.thresholds,
        )
        saved_draft, saved_tel = saved_drafts_by_key.get(frozenset(new_deal.email_ids), (None, None))
        if saved_draft is not None:
            passed, issues = audit_draft_reply(
                new_deal,
                saved_draft,
                creator_name=profile.name,
                exclusive_brands=exclusive_brands,
            )
            if passed:
                new_deal.draft_reply = saved_draft
                new_deal.draft_safety_passed = True
            else:
                new_deal.draft_reply = None
                new_deal.draft_safety_passed = False
                new_deal.action_rationale += f" (Draft withheld by safety check: {'; '.join(issues)})"
            new_deal.draft_telemetry = saved_tel
        elif saved_tel is not None:
            new_deal.draft_telemetry = saved_tel
        if new_deal.draft_telemetry is not None:
            all_telemetry.append(new_deal.draft_telemetry)
        replayed_deals.append(new_deal)

    deal_by_email = {eid: d for d in replayed_deals for eid in d.email_ids}
    email_summaries = [
        EmailClassificationSummary(
            email_id=e.id,
            deal_id=deal_by_email[e.id].deal_id,
            category=deal_by_email[e.id].category,
            recommended_action=deal_by_email[e.id].recommended_action,
            risk_flag_codes=[f.code for f in deal_by_email[e.id].risk_flags],
            quarantined=gates_by_id[e.id].quarantined,
            decision_intent=gates_by_id[e.id].intent_choice,
            decision_confidence=gates_by_id[e.id].intent_confidence,
        )
        for e in emails
    ]

    metrics = _aggregate_metrics(
        total_emails=len(emails),
        deals=replayed_deals,
        gates=saved.decision_traces,
        extractions=saved.extraction_traces,
        all_telemetry=all_telemetry,
    )
    summary_md = render_summary_markdown(profile, replayed_deals, metrics, emails_by_id=emails_by_id)

    extract_tels = [e.telemetry for e in saved.extraction_traces if e.telemetry is not None]
    draft_tels = [d.draft_telemetry for d in replayed_deals if d.draft_telemetry is not None]
    decision_tels = [g.telemetry for g in saved.decision_traces if g.telemetry is not None]
    actual_decision_model = _format_actual_models(decision_tels, saved.decision_model)
    if actual_decision_model.startswith(f"{saved.decision_provider}/"):
        actual_decision_model = actual_decision_model.split("/", 1)[1]

    return PipelineOutput(
        creator_name=profile.name,
        reference_today=profile.today,
        decision_provider=saved.decision_provider,
        decision_model=actual_decision_model,
        llm_extract_model=_format_actual_models(extract_tels, "none"),
        llm_draft_model="skipped" if not draft_tels else _format_actual_models(draft_tels, "none"),
        email_classifications=email_summaries,
        deals=replayed_deals,
        decision_traces=saved.decision_traces,
        extraction_traces=saved.extraction_traces,
        grouping_traces=grouping_traces,
        metrics=metrics,
        summary_markdown=summary_md,
    )
