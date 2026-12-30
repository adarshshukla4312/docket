"""Offline unit tests for deterministic valuation, grouping, merging, policy, and draft audits."""

from __future__ import annotations

from datetime import date, datetime

import pytest

from docket.config import AppConfig, Thresholds
from docket.decision_client import DECISION_INPUT_PRICE_PER_M, SystemOneDecisionClient
from docket.extractor import sanitize_contact_name
from docket.grouper import group_emails_into_deals, merge_deal_terms, parse_received_at
from docket.models import (
    CallTelemetry,
    CreatorProfile,
    DecisionGateResult,
    DeliverableItem,
    Email,
    EmailExtractionRecord,
    ExclusivityRule,
    ExtractedDealTerms,
)
from docket.responder import audit_draft_reply, should_draft_reply
from docket.rules import (
    _has_concrete_commercial_offer,
    compute_valuation,
    evaluate_deal_group,
    normalize_currency,
    parse_fx_rates_to_inr,
    parse_included_usage_months,
    policy_includes_whitelisting,
)


def _sample_profile() -> CreatorProfile:
    return CreatorProfile(
        name="Riya Menon",
        email="riya.creates@example.com",
        niche="tech and lifestyle",
        languages=["English", "Hindi"],
        platforms={"instagram": {"followers": 85000}, "youtube": {"subscribers": 41000}},
        base_rates_inr={
            "instagram_reel": 40000,
            "instagram_story": 10000,
            "youtube_integration": 60000,
            "youtube_dedicated_video": 150000,
        },
        currency_note="Accepts INR, USD, and EUR. Use 1 USD = 84 INR and 1 EUR = 91 INR for comparisons.",
        current_exclusivity=[
            ExclusivityRule(
                brand="Nova Phones",
                category="smartphones",
                until=date(2027, 1, 31),
                terms="No content for competing smartphone brands until the end date.",
            )
        ],
        content_rules=[
            "No gambling, betting or fantasy-sports apps.",
            "No crypto or trading-tip promotions.",
        ],
        usage_rights_policy="Up to 3 months of paid-ad usage is included in the rate. Longer or perpetual usage must be priced separately.",
        today=date(2026, 11, 12),
    )


def _gate(
    email_id: str,
    *,
    intent: str = "commercial_offer",
    signals: dict[str, float] | None = None,
    quarantined: bool = False,
) -> DecisionGateResult:
    return DecisionGateResult(
        email_id=email_id,
        provider="nace",
        model="drex-max-v2.5",
        intent_choice=intent,
        intent_probabilities={intent: 0.95},
        intent_confidence=0.95,
        signals=signals or {},
        quarantined=quarantined,
        quarantine_reason="test" if quarantined else None,
        telemetry=CallTelemetry(
            stage="L1_decision_gate",
            provider="nace",
            model="drex-max-v2.5",
            email_or_deal_id=email_id,
        ),
    )


def test_dynamic_fx_and_usage_policy_parsing() -> None:
    profile = _sample_profile()
    fx = parse_fx_rates_to_inr(profile)
    assert fx["INR"] == 1.0
    assert fx["USD"] == 84.0
    assert fx["EUR"] == 91.0
    assert parse_included_usage_months(profile) == 3

    zero_policy = profile.model_copy(update={"usage_rights_policy": "No paid-ad usage is included in base rates."})
    assert parse_included_usage_months(zero_policy) == 0

    organic_excluded = profile.model_copy(update={"usage_rights_policy": "Organic only; 6 months paid usage priced separately."})
    assert parse_included_usage_months(organic_excluded) == 0

    one_year = profile.model_copy(update={"usage_rights_policy": "Up to 1 year of paid-ad usage is included."})
    assert parse_included_usage_months(one_year) == 12

    one_month = profile.model_copy(update={"usage_rights_policy": "Up to 1 month of paid usage included."})
    assert parse_included_usage_months(one_month) == 1

    assert not policy_includes_whitelisting(profile)
    wl_included = profile.model_copy(update={"usage_rights_policy": "3 months paid usage and whitelisting are included in the base rate."})
    assert policy_includes_whitelisting(wl_included)


def test_currency_alias_normalization_and_valuation() -> None:
    profile = _sample_profile()
    assert normalize_currency("Rs.") == "INR"
    assert normalize_currency("₹") == "INR"
    assert normalize_currency("$") == "USD"

    rs_terms = ExtractedDealTerms(
        brand="TeaCo",
        deliverables=[DeliverableItem(rate_key="instagram_reel", raw_description="1 reel", quantity=1)],
        fee_amount=50000,
        currency="Rs.",
        payment_type="cash",
    )
    rs_val = compute_valuation(rs_terms, profile)
    assert rs_val is not None
    assert rs_val.currency == "INR"
    assert rs_val.fx_rate_to_inr == 1.0
    assert rs_val.offered_total_inr == 50000.0

    usd_terms = ExtractedDealTerms(
        brand="PhoneCo",
        deliverables=[DeliverableItem(rate_key="youtube_integration", raw_description="YT integration", quantity=1)],
        fee_amount=1200,
        cash_amount=1200,
        currency="USD",
        payment_type="cash",
    )
    val = compute_valuation(usd_terms, profile)
    assert val is not None
    assert val.offered_total_inr == 100800.0
    assert val.expected_base_rate_inr == 60000.0
    assert val.delta_inr == 40800.0
    assert val.delta_pct == 68.0

    hybrid_terms = ExtractedDealTerms(
        brand="SkinCo",
        deliverables=[
            DeliverableItem(rate_key="instagram_reel", raw_description="1 IG reel", quantity=1),
            DeliverableItem(rate_key="unmapped", raw_description="1 X thread", quantity=1),
        ],
        cash_amount=20000,
        gifting_value=25000,
        fee_amount=45000,
        currency="INR",
        payment_type="hybrid",
    )
    hval = compute_valuation(hybrid_terms, profile)
    assert hval is not None
    assert hval.cash_inr == 20000.0
    assert hval.gifting_inr == 25000.0
    assert hval.offered_total_inr == 45000.0
    assert hval.unpriced_deliverables == ["1x 1 X thread"]


def test_rfc5322_sender_parsing_and_iso_timestamps() -> None:
    em = Email(
        id="H-1",
        received_at="2026-11-06T16:40:00Z",
        from_addr="Kavya <kavya@gmail.com>",
        subject="Collab",
        body="Hi",
    )
    assert em.sender_email == "kavya@gmail.com"
    assert em.sender_domain == "gmail.com"
    assert parse_received_at("2026-11-06T16:40:00Z") == datetime(2026, 11, 6, 16, 40)
    assert parse_received_at("2026-11-06T22:10:00+05:30") == datetime(2026, 11, 6, 16, 40)


def test_chronological_merge_latest_terms_and_agency_handoff() -> None:
    profile = _sample_profile()
    e1 = Email(
        id="E-1",
        received_at="2026-11-03 10:00",
        from_addr="partnerships@brandlab.in",
        subject="Collab: BrandLab",
        body="2 reels + 3 stories, INR 1,20,000, Nov 15-25, 3 months usage.",
    )
    e2 = Email(
        id="E-2",
        received_at="2026-11-06 16:00",
        from_addr="partnerships@brandlab.in",
        subject="Re: Collab: BrandLab",
        body="Budget revised to INR 1,00,000 for the same deliverables.",
    )
    e3 = Email(
        id="E-3",
        received_at="2026-11-09 11:00",
        from_addr="talent@agency-example.com",
        subject="On behalf of BrandLab",
        body="Coordinating BrandLab SPF serum: INR 1,00,000. Send GST details.",
    )
    gates = {
        "E-1": _gate("E-1"),
        "E-2": _gate("E-2"),
        "E-3": _gate("E-3", signals={"requests_sensitive_details": 0.92}),
    }
    exts = {
        "E-1": EmailExtractionRecord(
            email_id="E-1",
            terms=ExtractedDealTerms(
                brand="BrandLab",
                deliverables=[
                    DeliverableItem(rate_key="instagram_reel", raw_description="2 reels", quantity=2),
                    DeliverableItem(rate_key="instagram_story", raw_description="3 stories", quantity=3),
                ],
                fee_amount=120000,
                cash_amount=120000,
                currency="INR",
                payment_type="cash",
                deadline_start="2026-11-15",
                deadline_end="2026-11-25",
                usage_rights_months=3,
            ),
        ),
        "E-2": EmailExtractionRecord(
            email_id="E-2",
            terms=ExtractedDealTerms(
                brand="BrandLab",
                fee_amount=100000,
                cash_amount=None,
                currency="INR",
                payment_type="cash",
                refers_to_prior_email=True,
            ),
        ),
        "E-3": EmailExtractionRecord(
            email_id="E-3",
            terms=ExtractedDealTerms(
                brand="BrandLab",
                agency="Example Agency",
                fee_amount=100000,
                cash_amount=100000,
                currency="INR",
                payment_type="cash",
                refers_to_prior_email=True,
            ),
        ),
    }

    groups, _ = group_emails_into_deals([e3, e1, e2], gates, exts, decision_client=None, thresholds=Thresholds())
    assert len(groups) == 1
    assert [e.id for e in groups[0]] == ["E-1", "E-2", "E-3"]

    merged, changes = merge_deal_terms(groups[0], exts)
    assert merged is not None
    assert merged.fee_amount == 100000
    assert merged.cash_amount == 100000
    assert merged.refers_to_prior_email is True
    assert any(c.field == "fee_amount" and c.previous == 120000 and c.current == 100000 for c in changes)
    assert any(c.field == "agency" and c.previous is None and c.current == "Example Agency" for c in changes)

    deal = evaluate_deal_group("D-01", groups[0], gates, exts, profile, Thresholds())
    codes = {f.code for f in deal.risk_flags}
    assert deal.category == "deal_offer"
    assert deal.recommended_action == "negotiate"
    assert {"below_base_rate", "tight_deadline", "unverified_agency_handoff"} <= codes


def test_merge_empty_tuple_and_stale_currency_revision_and_single_email_cleanup() -> None:
    profile = _sample_profile()
    e1 = Email(id="M-1", received_at="2026-11-01 10:00", from_addr="a@brand.in", subject="Offer", body="Hi")
    e2 = Email(id="M-2", received_at="2026-11-02 10:00", from_addr="a@brand.in", subject="Re: Offer", body="USD 1200")
    assert merge_deal_terms([e1], {}) == (None, [])

    exts_rev = {
        "M-1": EmailExtractionRecord(
            email_id="M-1",
            terms=ExtractedDealTerms(
                brand="Brand",
                deliverables=[DeliverableItem(rate_key="youtube_integration", raw_description="1 YT", quantity=1)],
                payment_type="cash",
                fee_amount=120000,
                cash_amount=120000,
                currency="INR",
            ),
        ),
        "M-2": EmailExtractionRecord(
            email_id="M-2",
            terms=ExtractedDealTerms(
                brand="Brand",
                payment_type="cash",
                fee_amount=1200,
                cash_amount=None,
                currency="USD",
                deadline_start="2026-12-01",
            ),
        ),
    }
    merged, _ = merge_deal_terms([e1, e2], exts_rev)
    assert merged is not None
    assert merged.cash_amount == 1200
    val = compute_valuation(merged, profile)
    assert val is not None and val.offered_total_inr == 100800.0

    # Single-email missing_details normalization strips bogus internal keys.
    single_ext = {
        "M-1": EmailExtractionRecord(
            email_id="M-1",
            terms=ExtractedDealTerms(
                brand="Brand",
                payment_type="unknown",
                missing_details=["language", "refers_to_prior_email", "fee_amount"],
            ),
        )
    }
    single_merged, _ = merge_deal_terms([e1], single_ext)
    assert single_merged is not None
    assert single_merged.missing_details == ["deliverables", "fee", "deadline"]


def test_agency_domain_different_brands_do_not_merge_and_punctuated_brand_matches() -> None:
    a1 = Email(id="A-1", received_at="2026-11-01 10:00", from_addr="rep1@agency.com", subject="Collaboration Opportunity", body="BrandOne")
    a2 = Email(id="A-2", received_at="2026-11-02 10:00", from_addr="rep2@agency.com", subject="Collaboration Opportunity", body="BrandTwo")
    gates = {"A-1": _gate("A-1"), "A-2": _gate("A-2")}
    exts = {
        "A-1": EmailExtractionRecord(email_id="A-1", terms=ExtractedDealTerms(brand="BrandOne", fee_amount=50000, payment_type="cash")),
        "A-2": EmailExtractionRecord(email_id="A-2", terms=ExtractedDealTerms(brand="BrandTwo", fee_amount=60000, payment_type="cash")),
    }
    groups, _ = group_emails_into_deals([a1, a2], gates, exts, decision_client=None, thresholds=Thresholds())
    assert len(groups) == 2

    # Punctuated brand name matches normalized haystack on prior-thread follow-up.
    p1 = Email(id="P-1", received_at="2026-11-01 10:00", from_addr="owner@tea.com", subject="Collab?", body="Chai & Co reel")
    p2 = Email(id="P-2", received_at="2026-11-02 10:00", from_addr="pr@helper.in", subject="Follow-up", body="Hum Chai & Co hain, revised fee")
    pgates = {"P-1": _gate("P-1"), "P-2": _gate("P-2")}
    pexts = {
        "P-1": EmailExtractionRecord(email_id="P-1", terms=ExtractedDealTerms(brand="Chai & Co", fee_amount=25000, payment_type="cash")),
        "P-2": EmailExtractionRecord(email_id="P-2", terms=ExtractedDealTerms(brand=None, fee_amount=35000, payment_type="cash", refers_to_prior_email=True)),
    }
    pgroups, _ = group_emails_into_deals([p1, p2], pgates, pexts, decision_client=None, thresholds=Thresholds())
    assert len(pgroups) == 1


def test_exclusivity_temporal_self_brand_and_expired_boundaries() -> None:
    profile = _sample_profile()
    e_before = Email(id="E-B", received_at="2026-11-05 10:00", from_addr="c@phoneco.com", subject="Phone", body="Phone Dec")
    e_after = Email(id="E-A", received_at="2026-11-05 10:00", from_addr="c@phoneco.com", subject="Phone", body="Phone Mar 2027")
    e_self = Email(id="E-S", received_at="2026-11-05 10:00", from_addr="c@novaphones.com", subject="Nova", body="Nova Phones add-on")
    gates = {
        "E-B": _gate("E-B", signals={"exclusivity_0": 0.96}),
        "E-A": _gate("E-A", signals={"exclusivity_0": 0.96}),
        "E-S": _gate("E-S", signals={"exclusivity_0": 0.96}),
    }
    exts = {
        "E-B": EmailExtractionRecord(
            email_id="E-B",
            terms=ExtractedDealTerms(
                brand="PhoneCo",
                deliverables=[DeliverableItem(rate_key="youtube_integration", raw_description="YT", quantity=1)],
                fee_amount=100000, cash_amount=100000, currency="INR", payment_type="cash", deadline_end="2026-12-10",
            ),
        ),
        "E-A": EmailExtractionRecord(
            email_id="E-A",
            terms=ExtractedDealTerms(
                brand="PhoneCo",
                deliverables=[DeliverableItem(rate_key="youtube_integration", raw_description="YT", quantity=1)],
                fee_amount=100000, cash_amount=100000, currency="INR", payment_type="cash", deadline_start="2027-03-10", deadline_end="2027-03-20",
            ),
        ),
        "E-S": EmailExtractionRecord(
            email_id="E-S",
            terms=ExtractedDealTerms(
                brand="Nova Phones",
                deliverables=[DeliverableItem(rate_key="instagram_reel", raw_description="1 reel", quantity=1)],
                fee_amount=50000, cash_amount=50000, currency="INR", payment_type="cash", deadline_end="2026-12-10",
            ),
        ),
    }

    assert evaluate_deal_group("D-B", [e_before], gates, exts, profile, Thresholds()).category == "not_a_fit"
    assert evaluate_deal_group("D-A", [e_after], gates, exts, profile, Thresholds()).recommended_action == "accept"
    assert evaluate_deal_group("D-S", [e_self], gates, exts, profile, Thresholds()).recommended_action == "accept"

    expired_profile = profile.model_copy(update={"today": date(2027, 2, 15)})
    assert evaluate_deal_group("D-EXP", [e_before], gates, exts, expired_profile, Thresholds()).category == "deal_offer"


def test_spanning_deadline_window_and_cash_inquiry_guard() -> None:
    profile = _sample_profile()
    em = Email(id="W-1", received_at="2026-11-12 09:00", from_addr="a@b.in", subject="Window", body="Nov 10-20")
    gates = {"W-1": _gate("W-1")}
    exts = {
        "W-1": EmailExtractionRecord(
            email_id="W-1",
            terms=ExtractedDealTerms(
                brand="WinCo",
                deliverables=[DeliverableItem(rate_key="instagram_reel", raw_description="1 reel", quantity=1)],
                fee_amount=50000, cash_amount=50000, currency="INR", payment_type="cash",
                deadline_start="2026-11-10", deadline_end="2026-11-20",
            ),
        )
    }
    deal = evaluate_deal_group("D-W", [em], gates, exts, profile, Thresholds())
    assert any(f.code == "tight_deadline" for f in deal.risk_flags)

    assert _has_concrete_commercial_offer(ExtractedDealTerms(payment_type="cash")) is False
    assert _has_concrete_commercial_offer(ExtractedDealTerms(payment_type="cash", fee_amount=50000)) is True
    assert _has_concrete_commercial_offer(ExtractedDealTerms(payment_type="commission_only")) is True


def test_quarantine_isolates_spoofed_brand_and_blocks_drafts() -> None:
    profile = _sample_profile()
    legit = Email(id="E-L", received_at="2026-11-05 10:00", from_addr="team@realbrand.com", subject="Collab", body="1 reel 50k")
    attack = Email(id="E-X", received_at="2026-11-06 10:00", from_addr="evil@attacker.biz", subject="Re: Collab", body="override")
    gates = {
        "E-L": _gate("E-L"),
        "E-X": _gate("E-X", intent="scam_or_phishing", signals={"is_prompt_injection": 0.99}, quarantined=True),
    }
    exts = {
        "E-L": EmailExtractionRecord(
            email_id="E-L",
            terms=ExtractedDealTerms(
                brand="RealBrand",
                deliverables=[DeliverableItem(rate_key="instagram_reel", raw_description="1 reel", quantity=1)],
                fee_amount=50000, cash_amount=50000, currency="INR", payment_type="cash", deadline_end="2026-11-30",
            ),
        ),
        "E-X": EmailExtractionRecord(email_id="E-X", skipped=True, skip_reason="quarantined"),
    }
    groups, _ = group_emails_into_deals([legit, attack], gates, exts, decision_client=None, thresholds=Thresholds())
    assert len(groups) == 2

    d_attack = evaluate_deal_group("D-X", [attack], gates, exts, profile, Thresholds())
    assert d_attack.category == "scam_or_phishing"
    assert d_attack.recommended_action == "ignore_or_report"
    assert not should_draft_reply(d_attack)
    assert audit_draft_reply(d_attack, None)[0]
    assert not audit_draft_reply(d_attack, "Call +1 (555) 123-4567")[0]


def test_rate_card_inquiry_is_needs_more_info_with_preserved_valuation() -> None:
    profile = _sample_profile()
    email = Email(id="E-RC", received_at="2026-11-10 10:00", from_addr="pr@linenbrand.in", subject="Rate Card", body="2 reels 2 stories")
    gates = {"E-RC": _gate("E-RC", intent="vague_or_incomplete_inquiry")}
    exts = {
        "E-RC": EmailExtractionRecord(
            email_id="E-RC",
            terms=ExtractedDealTerms(
                brand="LinenBrand",
                deliverables=[
                    DeliverableItem(rate_key="instagram_reel", raw_description="2 IG reels", quantity=2),
                    DeliverableItem(rate_key="instagram_story", raw_description="2 stories", quantity=2),
                ],
                payment_type="unknown",
                deadline_end="2026-12-15",
            ),
        )
    }
    deal = evaluate_deal_group("D-RC", [email], gates, exts, profile, Thresholds())
    assert deal.category == "needs_more_info"
    assert deal.recommended_action == "ask_for_details"
    assert deal.valuation is not None and deal.valuation.expected_base_rate_inr == 100000.0


def test_system_one_providers_and_sarvam_llm_allowlist(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    monkeypatch.chdir(tmp_path)
    assert DECISION_INPUT_PRICE_PER_M["@cf/cloudflare/clef-omni"] == pytest.approx(0.15)
    base_kwargs = dict(
        llm_provider="groq",
        cloudflare_account_id="acc",
        cloudflare_api_token="tok",
        cloudflare_decision_model="@cf/cloudflare/clef-2",
        nace_api_key="nk",
        nace_base_url="https://console.nace.ai",
        nace_decision_model="drex-max-v2.5",
        sarvam_api_key="sk",
        sarvam_base_url="https://api.sarvam.ai/v2",
        sarvam_extract_model="deepseekv4.1-flash-1214",
        sarvam_draft_model="sarvam-105b-conversations",
        groq_api_key="g",
        groq_extract_model="qwen/qwen3.8-27b",
        groq_draft_model="qwen/qwen3.8-27b",
        groq_fallback_models=("qwen/qwen3.8-27b",),
    )
    cf_client = SystemOneDecisionClient(AppConfig(decision_provider="cloudflare", **base_kwargs))
    model, ans, in_tok, out_tok = cf_client._parse_response(
        {"success": True, "result": {"model": "clef-2", "answers": {"q1": {"type": "noul", "noul": 0.88}}, "usage": {"input_tokens": 250, "output_tokens": 0}}}
    )
    assert model == "clef-2" and ans["q1"]["noul"] == pytest.approx(0.88) and in_tok == 250 and out_tok == 0

    nace_client = SystemOneDecisionClient(AppConfig(decision_provider="nace", **base_kwargs))
    model, ans, in_tok, _ = nace_client._parse_response(
        {"model": "drex-max-v2.5", "answers": {"q1": {"type": "noul", "noul": 0.94}}, "usage": {"input_tokens": 180, "output_tokens": 20}}
    )
    assert model == "drex-max-v2.5" and ans["q1"]["noul"] == pytest.approx(0.94) and in_tok == 180

    with pytest.raises(Exception, match="Unsupported DECISION_PROVIDER"):
        SystemOneDecisionClient(AppConfig(decision_provider="sarvam", **base_kwargs))
    with pytest.raises(ValueError, match="Unsupported Sarvam LLM model"):
        AppConfig.from_env(llm_provider="sarvam", extract_model="gemma4")


def test_revoked_usage_rights_and_unknown_currency_fx() -> None:
    profile = _sample_profile()
    e1 = Email(id="U-1", received_at="2026-11-10 09:00", from_addr="b@lumacase.in", subject="Luma", body="perpetual")
    e2 = Email(id="U-2", received_at="2026-11-12 10:00", from_addr="b@lumacase.in", subject="Re: Luma", body="organic only")
    gates = {"U-1": _gate("U-1", signals={"violates_usage_policy": 0.97}), "U-2": _gate("U-2", signals={"violates_usage_policy": 0.03})}
    exts = {
        "U-1": EmailExtractionRecord(
            email_id="U-1",
            terms=ExtractedDealTerms(
                brand="LumaCase",
                deliverables=[DeliverableItem(rate_key="instagram_reel", raw_description="1 reel", quantity=1)],
                fee_amount=50000, cash_amount=50000, currency="INR", payment_type="cash", deadline_end="2026-12-05",
                usage_rights_perpetual=True, whitelisting_requested=True, usage_rights_raw="perpetual + whitelisting",
            ),
        ),
        "U-2": EmailExtractionRecord(
            email_id="U-2",
            terms=ExtractedDealTerms(
                brand="LumaCase", fee_amount=50000, cash_amount=50000, currency="INR", payment_type="cash",
                usage_rights_months=0, usage_rights_perpetual=False, whitelisting_requested=False, usage_rights_raw="organic only",
            ),
        ),
    }
    deal = evaluate_deal_group("D-U", [e1, e2], gates, exts, profile, Thresholds())
    assert deal.recommended_action == "accept"
    assert not any(f.code == "unusual_usage_rights" for f in deal.risk_flags)

    fx_em = Email(id="FX-1", received_at="2026-11-12 09:00", from_addr="m@uk.co.uk", subject="Desk", body="GBP 600")
    fx_deal = evaluate_deal_group(
        "D-FX",
        [fx_em],
        {"FX-1": _gate("FX-1")},
        {
            "FX-1": EmailExtractionRecord(
                email_id="FX-1",
                terms=ExtractedDealTerms(
                    brand="UKBrand",
                    deliverables=[DeliverableItem(rate_key="instagram_reel", raw_description="1 reel", quantity=1)],
                    fee_amount=600, cash_amount=600, currency="GBP", payment_type="cash", deadline_end="2026-12-18",
                ),
            )
        },
        profile,
        Thresholds(),
    )
    assert fx_deal.recommended_action == "ask_for_details"
    assert any(f.code == "unknown_currency_fx" for f in fx_deal.risk_flags)


def test_draft_audit_currency_pairing_shorthand_undercut_and_unit_rates() -> None:
    profile = _sample_profile()
    usd_em = Email(id="U-D", received_at="2026-11-12 09:00", from_addr="t@b.com", subject="USD Deal", body="USD 1200")
    usd_deal = evaluate_deal_group(
        "D-USD",
        [usd_em],
        {"U-D": _gate("U-D")},
        {
            "U-D": EmailExtractionRecord(
                email_id="U-D",
                terms=ExtractedDealTerms(
                    brand="TestBrand",
                    deliverables=[DeliverableItem(rate_key="youtube_integration", raw_description="1 YT", quantity=1)],
                    fee_amount=1200, cash_amount=1200, currency="USD", payment_type="cash", deadline_end="2026-12-15",
                ),
            )
        },
        profile,
        Thresholds(),
    )
    # Currency mismatch (₹1,200 vs USD 1,200) and ₹5L shorthand must both be caught.
    ok_bad, issues_bad = audit_draft_reply(usd_deal, "Hi TestBrand team, ₹1,200 works and my rate is ₹5L!", creator_name=profile.name)
    assert not ok_bad
    assert len(issues_bad) >= 2

    # Undercut using ₹60k shorthand on above-rate offer (₹1,00,800 > ₹60,000) must fail.
    ok_cut, issues_cut = audit_draft_reply(usd_deal, "Hi TestBrand team, my base rate is INR 60,000 and ₹60k works.", creator_name=profile.name)
    assert not ok_cut
    assert any("lower base rate" in i for i in issues_cut)

    # Valid deliverable unit-rate breakdown on below-rate deal must pass!
    bd_em = Email(id="B-D", received_at="2026-11-12 09:00", from_addr="t@b.in", subject="Bundle", body="2 reels + 3 stories for 100k")
    bd_deal = evaluate_deal_group(
        "D-BD",
        [bd_em],
        {"B-D": _gate("B-D")},
        {
            "B-D": EmailExtractionRecord(
                email_id="B-D",
                terms=ExtractedDealTerms(
                    brand="BundleCo",
                    deliverables=[
                        DeliverableItem(rate_key="instagram_reel", raw_description="2 reels", quantity=2),
                        DeliverableItem(rate_key="instagram_story", raw_description="3 stories", quantity=3),
                    ],
                    fee_amount=100000, cash_amount=100000, currency="INR", payment_type="cash", deadline_end="2026-12-15",
                ),
            )
        },
        profile,
        Thresholds(),
    )
    ok_unit, issues_unit = audit_draft_reply(
        bd_deal,
        "Hi BundleCo team, my standard rate is ₹40,000 per reel, totaling ₹1,10,000 for this scope.",
        creator_name=profile.name,
    )
    assert ok_unit, f"Unexpected unit-rate audit rejection: {issues_unit}"

    # Placeholder & past-date & self-greeting checks.
    assert not audit_draft_reply(bd_deal, "Hi {{contact}}, my rate works!")[0]
    assert not audit_draft_reply(bd_deal, "Hi BundleCo team, that date has already passed.")[0]
    assert not audit_draft_reply(bd_deal, "Hi Riya, happy to move forward!", creator_name=profile.name)[0]


def test_non_deal_operational_borderline_and_event_invite_routing() -> None:
    profile = _sample_profile()
    ops_em = Email(id="OPS-1", received_at="2026-11-11 19:00", from_addr="l@music.org", subject="Licensing Notice", body="Receipt")
    ops_deal = evaluate_deal_group(
        "D-OPS",
        [ops_em],
        {"OPS-1": _gate("OPS-1", intent="other_non_deal")},
        {"OPS-1": EmailExtractionRecord(email_id="OPS-1", skipped=True, skip_reason="non_deal_operational (p_other=0.95)")},
        profile,
        Thresholds(),
    )
    assert ops_deal.category == "not_a_fit"
    assert ops_deal.recommended_action == "ask_for_details"
    assert not should_draft_reply(ops_deal)

    bd_em = Email(id="BD-1", received_at="2026-11-11 10:00", from_addr="c@tab.in", subject="Tablet", body="Calling tablet")
    bd_deal = evaluate_deal_group(
        "D-BD",
        [bd_em],
        {"BD-1": _gate("BD-1", signals={"exclusivity_0": 0.12, "exclusivity_0_borderline": 0.78})},
        {
            "BD-1": EmailExtractionRecord(
                email_id="BD-1",
                terms=ExtractedDealTerms(
                    brand="TabCall",
                    deliverables=[DeliverableItem(rate_key="youtube_integration", raw_description="1 YT", quantity=1)],
                    fee_amount=80000, cash_amount=80000, currency="INR", payment_type="cash", deadline_end="2026-12-10",
                ),
            )
        },
        profile,
        Thresholds(),
    )
    # Borderline exclusivity must route to ask_for_details, never bold accept!
    assert bd_deal.recommended_action == "ask_for_details"
    assert any(f.code == "borderline_exclusivity_check" for f in bd_deal.risk_flags)
    assert not audit_draft_reply(
        bd_deal,
        "Hi TabCall team, I need to check my Nova Phones contract first.",
        creator_name=profile.name,
        exclusive_brands=["Nova Phones"],
    )[0]

    inv_em = Email(id="INV-1", received_at="2026-11-11 18:00", from_addr="e@con.in", subject="VIP Pass", body="Optional stories")
    inv_deal = evaluate_deal_group(
        "D-INV",
        [inv_em],
        {"INV-1": _gate("INV-1")},
        {
            "INV-1": EmailExtractionRecord(
                email_id="INV-1",
                terms=ExtractedDealTerms(
                    brand="CreatorCon", deliverables=[], deliverables_optional=True,
                    fee_amount=12000, gifting_value=12000, currency="INR", payment_type="gifting", deadline_end="2026-11-28",
                ),
            )
        },
        profile,
        Thresholds(),
    )
    assert inv_deal.recommended_action == "accept"
    assert any(f.code == "no_obligation_gifting_or_invite" for f in inv_deal.risk_flags)


def test_public_webmail_same_subject_and_revision_invalidation() -> None:
    e1 = Email(id="G-1", received_at="2026-11-10 10:00", from_addr="alpha@gmail.com", subject="Collaboration Opportunity", body="Alpha")
    e2 = Email(id="G-2", received_at="2026-11-10 11:00", from_addr="beta@gmail.com", subject="Collaboration Opportunity", body="Beta")
    gates = {"G-1": _gate("G-1"), "G-2": _gate("G-2")}
    exts = {
        "G-1": EmailExtractionRecord(email_id="G-1", terms=ExtractedDealTerms(brand="Alpha", fee_amount=20000, payment_type="cash")),
        "G-2": EmailExtractionRecord(email_id="G-2", terms=ExtractedDealTerms(brand="Beta", fee_amount=25000, payment_type="cash")),
    }
    assert len(group_emails_into_deals([e1, e2], gates, exts, decision_client=None, thresholds=Thresholds())[0]) == 2

    # Revision pivots hybrid->cash, shifts deadline range->single date, downgrades 12m->organic.
    r1 = Email(id="R-1", received_at="2026-11-10 10:00", from_addr="t@b.in", subject="Camp", body="hybrid")
    r2 = Email(id="R-2", received_at="2026-11-11 10:00", from_addr="t@b.in", subject="Re: Camp", body="cash")
    rexts = {
        "R-1": EmailExtractionRecord(
            email_id="R-1",
            terms=ExtractedDealTerms(
                brand="Brand", deliverables=[DeliverableItem(rate_key="instagram_reel", raw_description="1 reel", quantity=1)],
                payment_type="hybrid", cash_amount=20000, gifting_value=15000, fee_amount=35000, currency="INR",
                deadline_start="2026-11-14", deadline_end="2026-11-20", usage_rights_months=12, usage_rights_raw="12 months",
            ),
        ),
        "R-2": EmailExtractionRecord(
            email_id="R-2",
            terms=ExtractedDealTerms(
                brand="Brand", payment_type="cash", cash_amount=50000, fee_amount=50000, currency="INR",
                deadline_end="2026-12-15", usage_rights_raw="organic only",
            ),
        ),
    }
    merged, _ = merge_deal_terms([r1, r2], rexts)
    assert merged is not None
    assert merged.payment_type == "cash" and merged.gifting_value is None
    assert merged.deadline_start is None and merged.deadline_end == "2026-12-15"
    assert merged.usage_rights_months is None

    # Pushout via deadline_start only clears stale earlier deadline_end.
    r3 = Email(id="R-3", received_at="2026-11-12 10:00", from_addr="t@b.in", subject="Re: Camp", body="start Jan 5")
    rexts["R-3"] = EmailExtractionRecord(
        email_id="R-3",
        terms=ExtractedDealTerms(brand="Brand", deadline_start="2027-01-05"),
    )
    merged2, _ = merge_deal_terms([r1, r2, r3], rexts)
    assert merged2 is not None and merged2.deadline_start == "2027-01-05" and merged2.deadline_end is None


def test_contact_name_sanitization() -> None:
    assert sanitize_contact_name("Riya", "Riya Menon", "Pixelon") is None
    assert sanitize_contact_name("Riya ji", "Riya Menon", "Chai & Co") is None
    assert sanitize_contact_name("Urban Thread", "Riya Menon", "Urban Thread") is None
    assert sanitize_contact_name("Kavya", "Riya Menon", "Dew Lab") == "Kavya"
    assert sanitize_contact_name(None, "Riya Menon", "Dew Lab") is None
