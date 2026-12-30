"""Stage 3B: Pure deterministic valuation, policy, deadline, risk, and action routing engine."""

from __future__ import annotations

import re
from datetime import date

from docket.config import Thresholds
from docket.grouper import brand_candidates_overlap, merge_deal_terms, parse_received_at
from docket.models import (
    CreatorProfile,
    DealReport,
    DealValuation,
    DecisionGateResult,
    DeliverableValuationLine,
    Email,
    EmailCategory,
    EmailExtractionRecord,
    ExtractedDealTerms,
    RecommendedAction,
    RiskFlag,
)

_FX_PAIR_RE = re.compile(
    r"1\s+([A-Z]{3})\s*=\s*([0-9]+(?:\.[0-9]+)?)\s+([A-Z]{3})",
    re.IGNORECASE,
)
_USAGE_YEARS_RE = re.compile(r"(?:up\s+to\s+)?(\d+)\s+years?", re.IGNORECASE)
_USAGE_MONTHS_RE = re.compile(r"(?:up\s+to\s+)?(\d+)\s+months?", re.IGNORECASE)
_USAGE_DAYS_RE = re.compile(r"(?:up\s+to\s+)?(\d+)\s+days?", re.IGNORECASE)
_POLICY_EXCLUSION_RE = re.compile(
    r"\b(?:priced\s+separately|charged\s+separately|not\s+included|excluded|extra\s+fee|additional\s+fee|separately)\b",
    re.IGNORECASE,
)
_POLICY_INCLUSION_RE = re.compile(
    r"\b(?:included|covered|base\s+rate|standard\s+rate|up\s+to)\b",
    re.IGNORECASE,
)
_ZERO_PAID_USAGE_RE = re.compile(
    r"\b(?:no\s+paid[\s-]*ad\s+usage|no\s+paid\s+usage|organic[\s-]+only|0\s+months?)\b",
    re.IGNORECASE,
)
_WHITELIST_TERM_RE = re.compile(
    r"\b(?:whitelisting|partnership\s+ads?|spark\s+ads?|dark\s+posting)\b",
    re.IGNORECASE,
)

_CURRENCY_ALIASES: dict[str, str] = {
    "INR": "INR",
    "RS": "INR",
    "RS.": "INR",
    "₹": "INR",
    "RUPEE": "INR",
    "RUPEES": "INR",
    "USD": "USD",
    "$": "USD",
    "US$": "USD",
    "EUR": "EUR",
    "€": "EUR",
    "GBP": "GBP",
    "£": "GBP",
}


def normalize_currency(raw: str | None) -> str | None:
    """Normalize common currency symbols and abbreviations to ISO-4217 codes."""
    if not raw or not raw.strip():
        return None
    cleaned = raw.strip().upper()
    return _CURRENCY_ALIASES.get(cleaned, cleaned)


def parse_fx_rates_to_inr(profile: CreatorProfile) -> dict[str, float]:
    """Extract currency -> INR conversion rates dynamically from CreatorProfile."""
    rates: dict[str, float] = {"INR": 1.0}
    for code, val in profile.exchange_rates_to_inr.items():
        norm = normalize_currency(code)
        if norm:
            rates[norm] = float(val)

    for src, rate_str, dst in _FX_PAIR_RE.findall(profile.currency_note or ""):
        src_u, dst_u = src.upper(), dst.upper()
        val = float(rate_str)
        if dst_u == "INR" and val > 0:
            rates[src_u] = val
        elif src_u == "INR" and val > 0:
            rates[dst_u] = 1.0 / val
    return rates


def _extract_duration_months(clause: str) -> int | None:
    y = _USAGE_YEARS_RE.search(clause)
    if y:
        return int(y.group(1)) * 12
    m = _USAGE_MONTHS_RE.search(clause)
    if m:
        return int(m.group(1))
    d = _USAGE_DAYS_RE.search(clause)
    if d:
        return max(1, round(int(d.group(1)) / 30))
    return None


def parse_included_usage_months(profile: CreatorProfile) -> int | None:
    """Parse included paid-ad usage cap (in months) while ignoring excluded/separate-fee clauses."""
    policy = (profile.usage_rights_policy or "").strip()
    if not policy:
        return None

    clauses = [c.strip() for c in re.split(r"[.;\n]+", policy) if c.strip()]
    inclusion_clauses: list[str] = []
    neutral_clauses: list[str] = []

    for clause in clauses:
        if _ZERO_PAID_USAGE_RE.search(clause):
            return 0
        if _POLICY_EXCLUSION_RE.search(clause):
            continue
        if _POLICY_INCLUSION_RE.search(clause):
            inclusion_clauses.append(clause)
        else:
            neutral_clauses.append(clause)

    for pool in (inclusion_clauses, neutral_clauses):
        for clause in pool:
            months = _extract_duration_months(clause)
            if months is not None:
                return months
    return None


def policy_includes_whitelisting(profile: CreatorProfile) -> bool:
    """Return True only if usage_rights_policy explicitly includes whitelisting in the base rate."""
    policy = (profile.usage_rights_policy or "").strip()
    if not policy:
        return False
    for clause in re.split(r"[.;\n]+", policy):
        if not _WHITELIST_TERM_RE.search(clause):
            continue
        if _POLICY_EXCLUSION_RE.search(clause) or re.search(r"\bno\s+whitelisting\b|\bnot\b", clause, re.IGNORECASE):
            continue
        if _POLICY_INCLUSION_RE.search(clause):
            return True
    return False


def parse_iso_date(raw: str | None) -> date | None:
    if not raw:
        return None
    try:
        return date.fromisoformat(raw.strip()[:10])
    except ValueError:
        return None


def compute_valuation(terms: ExtractedDealTerms | None, profile: CreatorProfile) -> DealValuation | None:
    """Calculate deliverable base rates and FX-converted offered value."""
    if terms is None:
        return None

    fx_rates = parse_fx_rates_to_inr(profile)
    has_amount = (
        terms.fee_amount is not None or terms.cash_amount is not None or terms.gifting_value is not None
    )
    currency = normalize_currency(terms.currency) if has_amount else None
    if has_amount and currency is None:
        currency = "INR"
    fx = fx_rates.get(currency) if currency else None

    breakdown: list[DeliverableValuationLine] = []
    unpriced: list[str] = []
    expected_total = 0.0
    has_priced_deliverable = False

    for item in terms.deliverables:
        unit_rate = profile.base_rates_inr.get(item.rate_key)
        if unit_rate is None:
            unpriced.append(f"{item.quantity}x {item.raw_description}")
            breakdown.append(
                DeliverableValuationLine(
                    rate_key=item.rate_key,
                    raw_description=item.raw_description,
                    quantity=item.quantity,
                    unit_rate_inr=None,
                    subtotal_inr=None,
                )
            )
        else:
            has_priced_deliverable = True
            subtotal = unit_rate * item.quantity
            expected_total += subtotal
            breakdown.append(
                DeliverableValuationLine(
                    rate_key=item.rate_key,
                    raw_description=item.raw_description,
                    quantity=item.quantity,
                    unit_rate_inr=unit_rate,
                    subtotal_inr=subtotal,
                )
            )

    def _to_inr(amount: float | None) -> float | None:
        if amount is None or fx is None:
            return None
        return round(amount * fx, 2)

    cash_inr = _to_inr(terms.cash_amount)
    gifting_inr = _to_inr(terms.gifting_value)
    fee_inr = _to_inr(terms.fee_amount)

    if terms.payment_type == "hybrid":
        if cash_inr is not None or gifting_inr is not None:
            offered_total = round((cash_inr or 0.0) + (gifting_inr or 0.0), 2)
        else:
            offered_total = fee_inr
    elif terms.payment_type == "gifting":
        offered_total = gifting_inr if gifting_inr is not None else fee_inr
        if gifting_inr is None:
            gifting_inr = offered_total
    elif terms.payment_type == "cash":
        offered_total = cash_inr if cash_inr is not None else fee_inr
        if cash_inr is None:
            cash_inr = offered_total
    else:
        offered_total = fee_inr

    expected_val = round(expected_total, 2) if has_priced_deliverable else None
    delta_inr: float | None = None
    delta_pct: float | None = None
    if offered_total is not None and expected_val is not None and expected_val > 0:
        delta_inr = round(offered_total - expected_val, 2)
        delta_pct = round(((offered_total - expected_val) / expected_val) * 100.0, 1)

    return DealValuation(
        currency=currency,
        fx_rate_to_inr=fx,
        offered_total_inr=offered_total,
        cash_inr=cash_inr,
        gifting_inr=gifting_inr,
        expected_base_rate_inr=expected_val,
        delta_inr=delta_inr,
        delta_pct=delta_pct,
        deliverable_breakdown=breakdown,
        unpriced_deliverables=unpriced,
    )


def _has_concrete_commercial_offer(terms: ExtractedDealTerms | None) -> bool:
    """Return True only when compensation is proposed (amount, gifting, or commission).

    Emails mentioning 'paid/cash' deliverables while asking for a rate card without proposing
    an amount belong in needs_more_info.
    """
    if terms is None:
        return False
    return bool(
        terms.fee_amount is not None
        or terms.cash_amount is not None
        or terms.gifting_value is not None
        or terms.payment_type in ("gifting", "commission_only")
    )


def evaluate_deal_group(
    deal_id: str,
    group_emails: list[Email],
    gates: dict[str, DecisionGateResult],
    extractions: dict[str, EmailExtractionRecord],
    profile: CreatorProfile,
    thresholds: Thresholds,
) -> DealReport:
    """Apply deterministic precedence rules, risk evaluation, and action routing to a grouped deal."""
    ordered = sorted(group_emails, key=lambda e: (parse_received_at(e.received_at), e.id))
    email_ids = [e.id for e in ordered]
    group_gates = [gates[e.id] for e in ordered]
    contacts = list(dict.fromkeys(e.from_addr for e in ordered))
    sender_domains = list(dict.fromkeys(e.sender_domain for e in ordered if e.sender_domain))

    risk_flags: list[RiskFlag] = []

    def max_sig(key: str) -> float:
        return max((g.signals.get(key, 0.0) for g in group_gates), default=0.0)

    # ------------------------------------------------------------------
    # Precedence 1: Security Quarantine (scam_or_phishing)
    # ------------------------------------------------------------------
    if any(g.quarantined for g in group_gates):
        p_inj = max_sig("is_prompt_injection")
        p_phish = max_sig("is_credential_or_impersonation_phishing")
        p_upfront = max_sig("requests_upfront_payment")
        p_intent_scam = max((g.intent_probabilities.get("scam_or_phishing", 0.0) for g in group_gates), default=0.0)

        if p_inj >= thresholds.prompt_injection:
            risk_flags.append(
                RiskFlag(
                    code="prompt_injection",
                    severity="critical",
                    reason=(
                        "Contains hidden instructions aimed at overriding automated triage or extracting "
                        "private details. Blocked before deal extraction; do not reply."
                    ),
                    source="decision_model",
                    evidence={"p_prompt_injection": p_inj},
                )
            )
        if p_upfront >= thresholds.upfront_payment:
            risk_flags.append(
                RiskFlag(
                    code="upfront_payment_required",
                    severity="critical",
                    reason=(
                        "Asks you to pay a registration, shipping, or purchase fee upfront to join or unlock "
                        "a campaign, violating your no-pay-to-join rule."
                    ),
                    source="decision_model",
                    evidence={"p_requests_upfront_payment": p_upfront},
                )
            )
        if p_phish >= thresholds.credential_phishing or p_intent_scam >= thresholds.intent_scam_choice or not risk_flags:
            risk_flags.append(
                RiskFlag(
                    code="scam_or_phishing",
                    severity="critical",
                    reason=(
                        "Looks like a phishing, spoofed impersonation, or fraudulent message. "
                        "Do not click links or reply; verify account alerts directly in the official app."
                    ),
                    source="decision_model",
                    evidence={
                        "p_credential_or_impersonation_phishing": p_phish,
                        "intent_probabilities": group_gates[0].intent_probabilities,
                    },
                )
            )

        return DealReport(
            deal_id=deal_id,
            email_ids=email_ids,
            category="scam_or_phishing",
            brand=None,
            agency=None,
            contacts=contacts,
            sender_domains=sender_domains,
            latest_terms=None,
            term_changes=[],
            valuation=None,
            risk_flags=risk_flags,
            recommended_action="ignore_or_report",
            action_rationale="Blocked as suspicious or malicious. Do not reply or click links.",
            draft_reply=None,
            draft_safety_passed=True,
        )

    # ------------------------------------------------------------------
    # Precedence 2: Direct Non-Deal Operational Mail vs Bulk Spam
    # ------------------------------------------------------------------
    if all(extractions[e.id].skipped for e in ordered):
        is_operational = any(
            (extractions[e.id].skip_reason or "").startswith("non_deal_operational")
            or gates[e.id].intent_choice == "other_non_deal"
            for e in ordered
        )
        if is_operational:
            p_other = max((g.intent_probabilities.get("other_non_deal", 0.0) for g in group_gates), default=0.0)
            return DealReport(
                deal_id=deal_id,
                email_ids=email_ids,
                category="not_a_fit",
                brand=None,
                agency=None,
                contacts=contacts,
                sender_domains=sender_domains,
                latest_terms=None,
                term_changes=[],
                valuation=None,
                risk_flags=[
                    RiskFlag(
                        code="non_deal_operational",
                        severity="medium",
                        reason=(
                            "Direct legal, licensing, administrative, or operational email rather than a "
                            "brand deal or newsletter. Review and handle directly."
                        ),
                        source="decision_model",
                        evidence={"p_other_non_deal": p_other, "subject": ordered[-1].subject},
                    )
                ],
                recommended_action="ask_for_details",
                action_rationale="Handle manually outside brand-deal triage. No automated reply drafted.",
                draft_reply=None,
                draft_safety_passed=True,
            )

        return DealReport(
            deal_id=deal_id,
            email_ids=email_ids,
            category="spam",
            brand=None,
            agency=None,
            contacts=contacts,
            sender_domains=sender_domains,
            latest_terms=None,
            term_changes=[],
            valuation=None,
            risk_flags=[],
            recommended_action="ignore_or_report",
            action_rationale="Newsletter or automated bulk promotion with no collaboration pitch.",
            draft_reply=None,
            draft_safety_passed=True,
        )

    # ------------------------------------------------------------------
    # Merge chronological terms and compute deterministic valuation
    # ------------------------------------------------------------------
    terms, term_changes = merge_deal_terms(ordered, extractions)
    valuation = compute_valuation(terms, profile)

    brand = terms.brand if terms else None
    agency = terms.agency if terms else None

    d_start = parse_iso_date(terms.deadline_start if terms else None)
    d_end = parse_iso_date(terms.deadline_end if terms else None)
    effective_deadline = d_end or d_start
    earliest_deadline = d_start or d_end

    # ------------------------------------------------------------------
    # Precedence 3: Exclusivity & Content Rules (Hybrid: 3-way semantic + temporal)
    # ------------------------------------------------------------------
    hard_incompatibility = False

    for idx, excl in enumerate(profile.current_exclusivity):
        # Skip expired exclusivity rules and deals from the exclusive partner itself.
        if excl.until < profile.today:
            continue
        if brand and brand_candidates_overlap(brand, excl.brand):
            continue

        p_excl = max_sig(f"exclusivity_{idx}")
        p_excl_border = max_sig(f"exclusivity_{idx}_borderline")
        campaign_check_date = earliest_deadline or profile.today
        if campaign_check_date <= excl.until:
            if p_excl >= thresholds.exclusivity_conflict:
                hard_incompatibility = True
                risk_flags.append(
                    RiskFlag(
                        code="exclusivity_conflict",
                        severity="high",
                        reason=(
                            f"Conflicts with active {excl.brand} ({excl.category}) exclusivity running "
                            f"until {excl.until.isoformat()} (campaign date {campaign_check_date.isoformat()} "
                            "falls within the active window)."
                        ),
                        source="hybrid",
                        evidence={
                            "exclusivity_brand": excl.brand,
                            "exclusivity_category": excl.category,
                            "exclusivity_until": excl.until.isoformat(),
                            "campaign_date": campaign_check_date.isoformat(),
                            "p_exclusivity": p_excl,
                        },
                    )
                )
            elif (
                p_excl_border >= thresholds.borderline_review
                and (p_excl + p_excl_border) >= thresholds.borderline_combined_min
            ):
                risk_flags.append(
                    RiskFlag(
                        code="borderline_exclusivity_check",
                        severity="medium",
                        reason=(
                            f"May overlap with your active {excl.brand} ({excl.category}) exclusivity running "
                            f"until {excl.until.isoformat()}. Check contract wording before confirming."
                        ),
                        source="hybrid",
                        evidence={
                            "exclusivity_brand": excl.brand,
                            "exclusivity_category": excl.category,
                            "exclusivity_until": excl.until.isoformat(),
                            "campaign_date": campaign_check_date.isoformat(),
                            "p_exclusivity_clear": p_excl,
                            "p_exclusivity_borderline": p_excl_border,
                        },
                    )
                )

    for idx, rule in enumerate(profile.content_rules):
        p_rule = max_sig(f"content_rule_{idx}")
        p_rule_border = max_sig(f"content_rule_{idx}_borderline")
        if p_rule >= thresholds.content_rule_violation:
            hard_incompatibility = True
            risk_flags.append(
                RiskFlag(
                    code="content_rule_violation",
                    severity="high",
                    reason=f"Conflicts with your content rule: \"{rule}\"",
                    source="decision_model",
                    evidence={"rule": rule, "p_content_rule": p_rule},
                )
            )
        elif (
            p_rule_border >= thresholds.borderline_review
            and (p_rule + p_rule_border) >= thresholds.borderline_combined_min
        ):
            risk_flags.append(
                RiskFlag(
                    code="borderline_content_rule_check",
                    severity="medium",
                    reason=(
                        f"Sits close to your content rule \"{rule}\". "
                        "Review whether this fits your channel before confirming."
                    ),
                    source="decision_model",
                    evidence={
                        "rule": rule,
                        "p_content_rule_clear": p_rule,
                        "p_content_rule_borderline": p_rule_border,
                    },
                )
            )

    if hard_incompatibility:
        return DealReport(
            deal_id=deal_id,
            email_ids=email_ids,
            category="not_a_fit",
            brand=brand,
            agency=agency,
            contacts=contacts,
            sender_domains=sender_domains,
            latest_terms=terms,
            term_changes=term_changes,
            valuation=valuation,
            risk_flags=risk_flags,
            recommended_action="decline",
            action_rationale="Conflicts with your active exclusivity or content rules; decline politely.",
        )

    # ------------------------------------------------------------------
    # Precedence 4: Incomplete Inquiries vs Concrete Commercial Offers
    # ------------------------------------------------------------------
    has_offer = _has_concrete_commercial_offer(terms)
    p_attach = max_sig("references_attachment")
    all_no_attachments = all(len(e.attachments) == 0 for e in ordered)

    if not has_offer:
        if p_attach >= thresholds.missing_attachment_ref and all_no_attachments and not (terms and terms.deliverables):
            risk_flags.append(
                RiskFlag(
                    code="missing_attachment",
                    severity="medium",
                    reason="References an attached campaign brief or document, but no file is attached and no terms are in the email body.",
                    source="hybrid",
                    evidence={"p_references_attachment": p_attach, "attachment_count": 0},
                )
            )
            rationale = "Referenced brief is missing; ask the sender to resend it or share deliverables, budget, and dates."
        elif terms and terms.deliverables:
            base_note = (
                f" (your standard base rate for these deliverables is ₹{valuation.expected_base_rate_inr:,.0f})"
                if valuation and valuation.expected_base_rate_inr
                else ""
            )
            risk_flags.append(
                RiskFlag(
                    code="missing_key_terms",
                    severity="medium",
                    reason=f"Deliverables are stated, but no budget or compensation is proposed yet{base_note}.",
                    source="deterministic",
                    evidence={"missing_details": terms.missing_details or ["fee"]},
                )
            )
            rationale = f"Rate inquiry with no proposed budget{base_note}; reply with your rates and confirm usage terms."
        else:
            risk_flags.append(
                RiskFlag(
                    code="missing_key_terms",
                    severity="medium",
                    reason="Inquiry is missing deliverables, compensation, and timeline.",
                    source="deterministic",
                    evidence={"missing_details": terms.missing_details if terms else ["deliverables", "fee", "deadline"]},
                )
            )
            rationale = "Early outreach without deliverables or budget; ask for scope, timeline, usage rights, and budget."

        return DealReport(
            deal_id=deal_id,
            email_ids=email_ids,
            category="needs_more_info",
            brand=brand,
            agency=agency,
            contacts=contacts,
            sender_domains=sender_domains,
            latest_terms=terms,
            term_changes=term_changes,
            valuation=valuation,
            risk_flags=risk_flags,
            recommended_action="ask_for_details",
            action_rationale=rationale,
        )

    # ------------------------------------------------------------------
    # Precedence 5: Commercial Offer Risk Analysis (deal_offer)
    # ------------------------------------------------------------------
    category: EmailCategory = "deal_offer"
    is_no_obligation_invite = bool(
        terms and terms.payment_type == "gifting" and terms.deliverables_optional and not terms.deliverables
    )

    if is_no_obligation_invite:
        risk_flags.append(
            RiskFlag(
                code="no_obligation_gifting_or_invite",
                severity="low",
                reason="Complimentary invitation or gifting with no required deliverables (posting is optional).",
                source="deterministic",
                evidence={"payment_type": "gifting", "gifting_inr": valuation.gifting_inr if valuation else None},
            )
        )
    elif terms and terms.payment_type == "gifting":
        risk_flags.append(
            RiskFlag(
                code="gifting_or_commission_only",
                severity="medium",
                reason="Product gifting or barter offer with ₹0 cash fee.",
                source="deterministic",
                evidence={"payment_type": "gifting", "gifting_inr": valuation.gifting_inr if valuation else None},
            )
        )
    elif terms and terms.payment_type == "commission_only":
        risk_flags.append(
            RiskFlag(
                code="gifting_or_commission_only",
                severity="medium",
                reason="Commission-only offer with ₹0 guaranteed base fee.",
                source="deterministic",
                evidence={"payment_type": "commission_only"},
            )
        )

    if valuation and valuation.expected_base_rate_inr and valuation.expected_base_rate_inr > 0:
        if valuation.offered_total_inr is not None and valuation.offered_total_inr < valuation.expected_base_rate_inr:
            pct_below = abs(valuation.delta_pct or 0.0)
            sev = "high" if pct_below >= thresholds.high_severity_discount_pct else "medium"
            risk_flags.append(
                RiskFlag(
                    code="below_base_rate",
                    severity=sev,
                    reason=(
                        f"Offered value (₹{valuation.offered_total_inr:,.0f}) is ₹{abs(valuation.delta_inr or 0):,.0f} "
                        f"({pct_below:.1f}%) below your base rate of ₹{valuation.expected_base_rate_inr:,.0f}."
                    ),
                    source="deterministic",
                    evidence={
                        "offered_total_inr": valuation.offered_total_inr,
                        "expected_base_rate_inr": valuation.expected_base_rate_inr,
                        "delta_inr": valuation.delta_inr,
                        "delta_pct": valuation.delta_pct,
                        "payment_type": terms.payment_type if terms else None,
                    },
                )
            )
        elif (
            terms
            and terms.payment_type == "hybrid"
            and valuation.cash_inr is not None
            and valuation.cash_inr < valuation.expected_base_rate_inr
        ):
            risk_flags.append(
                RiskFlag(
                    code="gifting_or_commission_only",
                    severity="low",
                    reason=(
                        f"Hybrid cash + gifting deal: cash portion (₹{valuation.cash_inr:,.0f}) is below base rate "
                        f"(₹{valuation.expected_base_rate_inr:,.0f}); total reaches ₹{valuation.offered_total_inr:,.0f} "
                        "only when counting product value."
                    ),
                    source="deterministic",
                    evidence={
                        "cash_inr": valuation.cash_inr,
                        "gifting_inr": valuation.gifting_inr,
                        "expected_base_rate_inr": valuation.expected_base_rate_inr,
                    },
                )
            )

    if (
        terms
        and (terms.fee_amount is not None or terms.cash_amount is not None or terms.gifting_value is not None)
        and valuation
        and valuation.currency
        and valuation.fx_rate_to_inr is None
    ):
        risk_flags.append(
            RiskFlag(
                code="unknown_currency_fx",
                severity="medium",
                reason=(
                    f"Currency {valuation.currency} has no configured INR conversion rate in your profile, "
                    "so the offer could not be compared against your rate card automatically."
                ),
                source="deterministic",
                evidence={
                    "currency": valuation.currency,
                    "fee_amount": terms.fee_amount,
                    "expected_base_rate_inr": valuation.expected_base_rate_inr,
                },
            )
        )

    if valuation and valuation.unpriced_deliverables:
        risk_flags.append(
            RiskFlag(
                code="unpriced_deliverable",
                severity="low",
                reason=(
                    f"Includes deliverable(s) not listed on your rate card: "
                    f"{', '.join(valuation.unpriced_deliverables)}."
                ),
                source="deterministic",
                evidence={"unpriced_deliverables": valuation.unpriced_deliverables},
            )
        )

    if (
        terms
        and not is_no_obligation_invite
        and (
            not terms.deliverables
            or (
                terms.fee_amount is None
                and terms.cash_amount is None
                and terms.gifting_value is None
                and terms.payment_type != "commission_only"
            )
        )
    ):
        risk_flags.append(
            RiskFlag(
                code="missing_key_terms",
                severity="medium",
                reason="Commercial offer is missing either deliverables or compensation details.",
                source="deterministic",
                evidence={"has_deliverables": bool(terms.deliverables), "payment_type": terms.payment_type},
            )
        )

    # Deadline math against profile.today (including campaign windows spanning today).
    if effective_deadline is not None:
        days_to_end = (effective_deadline - profile.today).days
        days_to_start = (earliest_deadline - profile.today).days if earliest_deadline else days_to_end
        if days_to_end < 0:
            risk_flags.append(
                RiskFlag(
                    code="impossible_deadline",
                    severity="high",
                    reason=(
                        f"Requested deadline ({effective_deadline.isoformat()}) is {abs(days_to_end)} day(s) "
                        f"before today ({profile.today.isoformat()})."
                    ),
                    source="deterministic",
                    evidence={
                        "deadline_end": effective_deadline.isoformat(),
                        "today": profile.today.isoformat(),
                        "days_overdue": abs(days_to_end),
                    },
                )
            )
        elif days_to_start < 0 <= days_to_end:
            risk_flags.append(
                RiskFlag(
                    code="tight_deadline",
                    severity="medium",
                    reason=(
                        f"Campaign window started {abs(days_to_start)} day(s) ago "
                        f"({earliest_deadline.isoformat() if earliest_deadline else effective_deadline.isoformat()}) "
                        f"and ends in {days_to_end} day(s) ({effective_deadline.isoformat()})."
                    ),
                    source="deterministic",
                    evidence={
                        "earliest_deadline": (earliest_deadline or effective_deadline).isoformat(),
                        "deadline_end": effective_deadline.isoformat(),
                        "today": profile.today.isoformat(),
                        "days_until_end": days_to_end,
                    },
                )
            )
        elif 0 <= days_to_start <= thresholds.tight_deadline_days:
            risk_flags.append(
                RiskFlag(
                    code="tight_deadline",
                    severity="medium",
                    reason=(
                        f"Campaign starts or is due in {days_to_start} day(s) "
                        f"({earliest_deadline.isoformat() if earliest_deadline else effective_deadline.isoformat()})."
                    ),
                    source="deterministic",
                    evidence={
                        "earliest_deadline": (earliest_deadline or effective_deadline).isoformat(),
                        "today": profile.today.isoformat(),
                        "days_until": days_to_start,
                    },
                )
            )

    # Usage rights & whitelisting: latest usage-stating email wins.
    included_months = parse_included_usage_months(profile)
    whitelist_included = policy_includes_whitelisting(profile)
    latest_usage_email: Email | None = None
    for e in reversed(ordered):
        ext_t = extractions[e.id].terms if e.id in extractions else None
        if ext_t and (
            ext_t.usage_rights_raw
            or ext_t.usage_rights_months is not None
            or ext_t.usage_rights_perpetual
            or ext_t.whitelisting_requested
        ):
            latest_usage_email = e
            break

    if latest_usage_email is not None:
        p_usage_viol = gates[latest_usage_email.id].signals.get("violates_usage_policy", 0.0)
    else:
        p_usage_viol = gates[ordered[-1].id].signals.get("violates_usage_policy", 0.0)

    usage_reasons: list[str] = []
    if terms and terms.usage_rights_perpetual:
        usage_reasons.append("perpetual or indefinite usage rights requested")
    if terms and terms.whitelisting_requested and not whitelist_included:
        usage_reasons.append("paid-ad whitelisting on your handle requested")
    if (
        terms
        and terms.usage_rights_months is not None
        and included_months is not None
        and terms.usage_rights_months > included_months
    ):
        usage_reasons.append(
            f"{terms.usage_rights_months} months paid usage exceeds your included {included_months}-month limit"
        )

    if usage_reasons or p_usage_viol >= thresholds.usage_policy_violation:
        detail = "; ".join(usage_reasons) if usage_reasons else "usage terms appear to exceed your policy"
        risk_flags.append(
            RiskFlag(
                code="unusual_usage_rights",
                severity="high",
                reason=f"Usage rights exceed your standard policy ({detail}). Cap the rights or price them separately.",
                source="deterministic" if usage_reasons else "decision_model",
                evidence={
                    "usage_rights_months": terms.usage_rights_months if terms else None,
                    "included_months": included_months,
                    "perpetual": terms.usage_rights_perpetual if terms else False,
                    "whitelisting": terms.whitelisting_requested if terms else False,
                    "p_violates_usage_policy": p_usage_viol,
                    "usage_source_email_id": latest_usage_email.id if latest_usage_email else ordered[-1].id,
                },
            )
        )

    # Unverified external agency handoff requesting tax/billing/identity details.
    if len(ordered) >= 2 and len(sender_domains) >= 2:
        initial_domain = ordered[0].sender_domain
        later_external_sensitive = [
            e
            for e in ordered[1:]
            if e.sender_domain
            and e.sender_domain != initial_domain
            and gates[e.id].signals.get("requests_sensitive_details", 0.0) >= thresholds.sensitive_details_request
        ]
        if later_external_sensitive:
            ext_email = later_external_sensitive[-1]
            risk_flags.append(
                RiskFlag(
                    code="unverified_agency_handoff",
                    severity="medium",
                    reason=(
                        f"A new external sender ({ext_email.from_addr}) joined a thread originally from "
                        f"{ordered[0].from_addr} and asked for tax or billing details without prior introduction. "
                        "Confirm directly with the original brand contact before sharing GST or banking info."
                    ),
                    source="hybrid",
                    evidence={
                        "initial_sender": ordered[0].from_addr,
                        "handoff_sender": ext_email.from_addr,
                        "p_requests_sensitive_details": gates[ext_email.id].signals.get("requests_sensitive_details", 0.0),
                    },
                )
            )

    # Low-confidence diagnostic recorded for structured JSON inspection.
    uncertain_signals = [s for g in group_gates for s in g.low_confidence_signals]
    if uncertain_signals:
        risk_flags.append(
            RiskFlag(
                code="low_decision_confidence",
                severity="low",
                reason="Borderline classifier confidence on one or more policy or safety checks; double-check before replying.",
                source="decision_model",
                evidence={"low_confidence_signals": sorted(set(uncertain_signals))},
            )
        )

    # ------------------------------------------------------------------
    # Deterministic Action Routing Matrix for deal_offer
    # ------------------------------------------------------------------
    flag_codes = {f.code for f in risk_flags}
    negotiation_triggers = {
        "below_base_rate",
        "unusual_usage_rights",
        "unverified_agency_handoff",
        "gifting_or_commission_only",
        "unpriced_deliverable",
    }

    action: RecommendedAction
    rationale: str

    if (
        terms
        and terms.payment_type == "gifting"
        and not is_no_obligation_invite
        and valuation
        and valuation.expected_base_rate_inr
        and valuation.offered_total_inr is not None
        and (valuation.offered_total_inr / valuation.expected_base_rate_inr) < thresholds.extreme_barter_ratio
    ):
        action = "decline"
        rationale = (
            f"Gifting-only offer (₹{valuation.offered_total_inr:,.0f} product value) is under "
            f"{int(thresholds.extreme_barter_ratio * 100)}% of your ₹{valuation.expected_base_rate_inr:,.0f} "
            "base rate; decline unpaid barter politely."
        )
    elif "borderline_exclusivity_check" in flag_codes or "borderline_content_rule_check" in flag_codes:
        action = "ask_for_details"
        rationale = "Commercial terms meet your rate card, but check contract and guideline alignment before confirming."
    elif "impossible_deadline" in flag_codes and not (flag_codes & negotiation_triggers):
        action = "ask_for_details"
        rationale = "Fee meets your rate card, but the deadline has already passed; confirm the updated live date."
    elif "unknown_currency_fx" in flag_codes and not (flag_codes & negotiation_triggers):
        action = "ask_for_details"
        rationale = (
            f"Cannot verify the offer against your INR rate card because FX conversion for "
            f"{valuation.currency if valuation else 'this currency'} is not configured; confirm an INR or USD equivalent."
        )
    elif "missing_key_terms" in flag_codes and not (flag_codes & negotiation_triggers):
        action = "ask_for_details"
        rationale = "Key commercial terms (deliverables or budget) are incomplete; request full details first."
    elif flag_codes & negotiation_triggers:
        action = "negotiate"
        label_map = {
            "below_base_rate": "fee below base rate",
            "unusual_usage_rights": "extended usage rights or whitelisting",
            "unverified_agency_handoff": "unverified external agency handoff",
            "gifting_or_commission_only": "non-cash or partial-cash compensation",
            "unpriced_deliverable": "deliverable not on your rate card",
        }
        readable = ", ".join(label_map[k] for k in sorted(flag_codes & negotiation_triggers))
        rationale = f"Legitimate offer with negotiable items: {readable}."
    elif is_no_obligation_invite:
        action = "accept"
        rationale = "Complimentary event invitation or gift with no required deliverables; RSVP if interested."
    else:
        action = "accept"
        if "tight_deadline" in flag_codes:
            rationale = "Terms meet your rate card and policies; confirm only if the turnaround fits your schedule."
        else:
            rationale = "Terms meet or exceed your rate card, timeline is feasible, and policies are respected."

    return DealReport(
        deal_id=deal_id,
        email_ids=email_ids,
        category=category,
        brand=brand,
        agency=agency,
        contacts=contacts,
        sender_domains=sender_domains,
        latest_terms=terms,
        term_changes=term_changes,
        valuation=valuation,
        risk_flags=risk_flags,
        recommended_action=action,
        action_rationale=rationale,
    )
