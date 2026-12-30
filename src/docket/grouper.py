"""Stage 3A: Chronological deal grouping and latest-terms merging."""

from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Any

from docket.config import Thresholds
from docket.decision_client import SystemOneDecisionClient
from docket.models import (
    DecisionGateResult,
    Email,
    EmailExtractionRecord,
    ExtractedDealTerms,
    GroupingDecisionTrace,
    TermChange,
)

_SUBJECT_PREFIX_RE = re.compile(r"^(?:(?:re|fwd|fw)\s*:\s*)+", re.IGNORECASE)
_LEGAL_SUFFIX_RE = re.compile(
    r"\b(?:inc|llc|ltd|limited|pvt|private|corp|corporation|co|india|official|brand|labs?)\b",
    re.IGNORECASE,
)

_PUBLIC_WEBMAIL_DOMAINS: frozenset[str] = frozenset(
    {
        "gmail.com",
        "googlemail.com",
        "yahoo.com",
        "yahoo.co.in",
        "outlook.com",
        "hotmail.com",
        "live.com",
        "icloud.com",
        "me.com",
        "proton.me",
        "protonmail.com",
        "rediffmail.com",
        "aol.com",
    }
)


def parse_received_at(raw: str) -> datetime:
    """Parse email timestamps (including ISO-8601 Z/offsets) to naive UTC for consistent sorting."""
    text = raw.strip()
    if not text:
        return datetime.min
    try:
        iso_candidate = text[:-1] + "+00:00" if text.endswith(("Z", "z")) else text
        dt = datetime.fromisoformat(iso_candidate)
        if dt.tzinfo is not None:
            dt = dt.astimezone(timezone.utc).replace(tzinfo=None)
        return dt
    except ValueError:
        pass

    for fmt in ("%Y-%m-%d %H:%M", "%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d"):
        try:
            return datetime.strptime(text, fmt)
        except ValueError:
            continue
    return datetime.min


def normalize_subject(subject: str) -> str:
    cleaned = _SUBJECT_PREFIX_RE.sub("", subject.strip()).strip().lower()
    return re.sub(r"\s+", " ", cleaned)


def normalize_brand(brand: str | None) -> str:
    if not brand:
        return ""
    s = brand.strip().lower()
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def compact_brand_key(brand: str | None) -> str:
    """Compact alphanumeric brand signature resilient to spacing and minor suffix variations."""
    norm = normalize_brand(brand)
    if not norm:
        return ""
    stripped = _LEGAL_SUFFIX_RE.sub("", norm)
    compact = re.sub(r"\s+", "", stripped).strip()
    return compact or re.sub(r"\s+", "", norm)


def brand_candidates_overlap(brand_a: str | None, brand_b: str | None) -> bool:
    if not brand_a or not brand_b:
        return False
    na, nb = normalize_brand(brand_a), normalize_brand(brand_b)
    if na == nb:
        return True
    ca, cb = compact_brand_key(brand_a), compact_brand_key(brand_b)
    if not ca or not cb:
        return False
    if ca == cb:
        return True
    if len(ca) >= 4 and len(cb) >= 4 and (ca in cb or cb in ca):
        return True
    return False


def _is_isolated_non_deal(gate: DecisionGateResult, extraction: EmailExtractionRecord) -> bool:
    """Quarantined, spam, and non-deal emails stay isolated from legitimate deal threads."""
    return gate.quarantined or extraction.skipped


def _same_deterministic_sender(prev: Email, cur: Email) -> bool:
    """Require exact sender address match on shared webmail; domain match on corporate domains."""
    if not prev.sender_domain or prev.sender_domain != cur.sender_domain:
        return False
    if cur.sender_domain in _PUBLIC_WEBMAIL_DOMAINS:
        return prev.sender_email == cur.sender_email
    return True


def _verify_same_deal_pairwise(
    email_a: Email,
    terms_a: ExtractedDealTerms | None,
    email_b: Email,
    terms_b: ExtractedDealTerms | None,
    decision_client: SystemOneDecisionClient,
    thresholds: Thresholds,
    *,
    thread_root: Email | None = None,
) -> GroupingDecisionTrace:
    """Ask the decision model whether two brand-overlapping emails belong to the same campaign."""
    state: dict[str, Any] = {
        "email_a": {
            "id": email_a.id,
            "received_at": email_a.received_at,
            "from": email_a.from_addr,
            "subject": email_a.subject,
            "body": email_a.body,
            "extracted_brand": terms_a.brand if terms_a else None,
            "extracted_campaign": terms_a.campaign_topic if terms_a else None,
        },
        "email_b": {
            "id": email_b.id,
            "received_at": email_b.received_at,
            "from": email_b.from_addr,
            "subject": email_b.subject,
            "body": email_b.body,
            "extracted_brand": terms_b.brand if terms_b else None,
            "extracted_campaign": terms_b.campaign_topic if terms_b else None,
        },
    }
    if thread_root is not None and thread_root.id != email_a.id:
        state["email_a_thread_initial"] = {
            "id": thread_root.id,
            "received_at": thread_root.received_at,
            "from": thread_root.from_addr,
            "subject": thread_root.subject,
            "body": thread_root.body,
        }
    questions = {
        "same_deal": {
            "type": "noul",
            "instructions": (
                "Are email_a and email_b about the exact same brand-deal campaign (including follow-ups, "
                "revised fees or deliverables, or a talent/PR agency coordinating that same campaign)? "
                "Answer NO if they describe separate campaigns or different product launches."
            ),
        }
    }
    resp = decision_client.decide(
        state=state,
        questions=questions,
        stage="L3_pairwise_grouping",
        entity_id=f"{email_a.id}+{email_b.id}",
    )
    prob = float((resp.answers.get("same_deal") or {}).get("noul") or 0.0)
    same = prob >= thresholds.same_deal_merge
    return GroupingDecisionTrace(
        email_a_id=email_a.id,
        email_b_id=email_b.id,
        method="decision_model_pairwise",
        same_deal=same,
        probability=round(prob, 4),
        reason=(
            f"Brand candidate overlap checked by decision model: p(same_deal)={prob:.3f} "
            f"({'merge' if same else 'keep separate'}, threshold={thresholds.same_deal_merge})"
        ),
        telemetry=resp.telemetry,
    )


def group_emails_into_deals(
    emails: list[Email],
    gates: dict[str, DecisionGateResult],
    extractions: dict[str, EmailExtractionRecord],
    decision_client: SystemOneDecisionClient | None,
    thresholds: Thresholds,
    *,
    cached_pairwise: dict[tuple[str, str], GroupingDecisionTrace] | None = None,
) -> tuple[list[list[Email]], list[GroupingDecisionTrace]]:
    """Group chronologically sorted emails into deal clusters with full tracing."""
    sorted_emails = sorted(emails, key=lambda e: (parse_received_at(e.received_at), e.id))
    groups: list[list[Email]] = []
    traces: list[GroupingDecisionTrace] = []

    for email in sorted_emails:
        gate = gates[email.id]
        ext = extractions[email.id]

        if _is_isolated_non_deal(gate, ext):
            groups.append([email])
            continue

        terms = ext.terms
        norm_subj = normalize_subject(email.subject)
        matched_group_idx: int | None = None

        for g_idx, grp in enumerate(groups):
            anchor = grp[-1]
            if _is_isolated_non_deal(gates[anchor.id], extractions[anchor.id]):
                continue

            grp_brands = [
                extractions[prev.id].terms.brand
                for prev in grp
                if extractions[prev.id].terms and extractions[prev.id].terms.brand
            ]

            # Guard against agencies sending unrelated brands under identical generic subjects.
            has_conflicting_brands = bool(
                grp_brands
                and terms
                and terms.brand
                and not any(brand_candidates_overlap(prev_brand, terms.brand) for prev_brand in grp_brands)
            )

            same_thread_domain = (
                not has_conflicting_brands
                and any(
                    normalize_subject(prev.subject) == norm_subj
                    and _same_deterministic_sender(prev, email)
                    and norm_subj != ""
                    for prev in grp
                )
            )
            if same_thread_domain:
                traces.append(
                    GroupingDecisionTrace(
                        email_a_id=anchor.id,
                        email_b_id=email.id,
                        method="deterministic_thread",
                        same_deal=True,
                        probability=1.0,
                        reason=f"Exact normalized subject ({norm_subj!r}) and verified sender match ({email.sender_email})",
                    )
                )
                matched_group_idx = g_idx
                break

            has_brand_overlap = any(
                brand_candidates_overlap(prev_brand, terms.brand if terms else None)
                for prev_brand in grp_brands
            )

            if not has_brand_overlap and terms and terms.refers_to_prior_email:
                norm_haystack = normalize_brand(f"{email.subject} {email.body}")
                has_brand_overlap = any(
                    normalize_brand(b) and normalize_brand(b) in norm_haystack for b in grp_brands
                )

            if has_brand_overlap:
                pair_key = (anchor.id, email.id)
                rev_key = (email.id, anchor.id)
                if cached_pairwise and (pair_key in cached_pairwise or rev_key in cached_pairwise):
                    cached = cached_pairwise.get(pair_key) or cached_pairwise[rev_key]
                    traces.append(cached)
                    if cached.same_deal:
                        matched_group_idx = g_idx
                        break
                elif decision_client is not None:
                    trace = _verify_same_deal_pairwise(
                        email_a=anchor,
                        terms_a=extractions[anchor.id].terms,
                        email_b=email,
                        terms_b=terms,
                        decision_client=decision_client,
                        thresholds=thresholds,
                        thread_root=grp[0],
                    )
                    traces.append(trace)
                    if trace.same_deal:
                        matched_group_idx = g_idx
                        break
                else:
                    traces.append(
                        GroupingDecisionTrace(
                            email_a_id=anchor.id,
                            email_b_id=email.id,
                            method="deterministic_thread",
                            same_deal=True,
                            probability=None,
                            reason="Offline brand overlap fallback (no decision client configured)",
                        )
                    )
                    matched_group_idx = g_idx
                    break

        if matched_group_idx is not None:
            groups[matched_group_idx].append(email)
        else:
            groups.append([email])

    return groups, traces


def _recompute_missing_details(merged: dict[str, Any]) -> list[str]:
    """Derive canonical missing commercial details from the resolved deal state."""
    remaining: list[str] = []
    if not merged["deliverables"] and not merged.get("deliverables_optional"):
        remaining.append("deliverables")
    if (
        merged["fee_amount"] is None
        and merged["cash_amount"] is None
        and merged["gifting_value"] is None
        and merged["payment_type"] != "commission_only"
    ):
        remaining.append("fee")
    if not merged["deadline_start"] and not merged["deadline_end"] and not merged["deadline_raw"]:
        remaining.append("deadline")
    return remaining


def merge_deal_terms(
    group_emails: list[Email],
    extractions: dict[str, EmailExtractionRecord],
) -> tuple[ExtractedDealTerms | None, list[TermChange]]:
    """Merge chronological deal extractions so latest terms win and stale fields clear.

    Returns (None, []) when no email in the group carries extracted terms.
    """
    ordered = sorted(group_emails, key=lambda e: (parse_received_at(e.received_at), e.id))
    merged: dict[str, Any] | None = None
    changes: list[TermChange] = []

    scalar_fields = (
        "brand",
        "agency",
        "contact_name",
        "campaign_topic",
        "product_category",
        "fee_amount",
        "currency",
        "cash_amount",
        "gifting_value",
        "deadline_start",
        "deadline_end",
        "deadline_raw",
        "usage_rights_months",
        "usage_rights_raw",
        "language",
    )

    for email in ordered:
        ext = extractions.get(email.id)
        if not ext or not ext.terms:
            continue
        cur = ext.terms.model_dump()
        if merged is None:
            merged = dict(cur)
            continue

        # Merge prior-thread indicator across the deal.
        merged["refers_to_prior_email"] = bool(merged.get("refers_to_prior_email") or cur.get("refers_to_prior_email"))

        # Deliverables update only when explicitly restated; record change only when counts/keys change.
        if cur["deliverables"]:
            prev_sig = sorted((d["rate_key"], int(d["quantity"])) for d in merged["deliverables"])
            cur_sig = sorted((d["rate_key"], int(d["quantity"])) for d in cur["deliverables"])
            if merged["deliverables"] and prev_sig != cur_sig:
                changes.append(
                    TermChange(
                        email_id=email.id,
                        field="deliverables",
                        previous=[f"{q}x {k}" for k, q in prev_sig],
                        current=[f"{q}x {k}" for k, q in cur_sig],
                    )
                )
            merged["deliverables"] = cur["deliverables"]
            merged["deliverables_optional"] = False
        elif cur.get("deliverables_optional"):
            merged["deliverables_optional"] = True

        prev_currency = (merged.get("currency") or "").upper()
        cur_currency = (cur.get("currency") or "").upper()
        currency_changed = bool(cur_currency and prev_currency and cur_currency != prev_currency)
        fee_updated = cur["fee_amount"] is not None and cur["fee_amount"] != merged.get("fee_amount")

        # Payment type update and component invalidation on structure pivot.
        if cur["payment_type"] != "unknown":
            if merged["payment_type"] != "unknown" and cur["payment_type"] != merged["payment_type"]:
                changes.append(
                    TermChange(
                        email_id=email.id,
                        field="payment_type",
                        previous=merged["payment_type"],
                        current=cur["payment_type"],
                    )
                )
                if cur["payment_type"] == "cash" and cur["gifting_value"] is None:
                    merged["gifting_value"] = None
                elif cur["payment_type"] == "gifting" and cur["cash_amount"] is None:
                    merged["cash_amount"] = None
                elif cur["payment_type"] == "commission_only":
                    if cur["cash_amount"] is None:
                        merged["cash_amount"] = None
                    if cur["gifting_value"] is None:
                        merged["gifting_value"] = None
            merged["payment_type"] = cur["payment_type"]

        # Synchronize cash_amount / gifting_value when fee_amount or currency changes without restating components.
        eff_payment = merged["payment_type"]
        if currency_changed or fee_updated:
            if eff_payment == "cash" and cur["cash_amount"] is None:
                merged["cash_amount"] = cur["fee_amount"] if cur["fee_amount"] is not None else None
            elif eff_payment == "gifting" and cur["gifting_value"] is None:
                merged["gifting_value"] = cur["fee_amount"] if cur["fee_amount"] is not None else None
            elif eff_payment == "hybrid" and currency_changed:
                if cur["cash_amount"] is None:
                    merged["cash_amount"] = None
                if cur["gifting_value"] is None:
                    merged["gifting_value"] = None

        # Clear stale deadline_start when replaced by a single new deadline_end.
        if cur["deadline_end"] and cur["deadline_end"] != merged.get("deadline_end") and not cur["deadline_start"]:
            if merged.get("deadline_start") is not None:
                changes.append(
                    TermChange(
                        email_id=email.id,
                        field="deadline_start",
                        previous=merged["deadline_start"],
                        current=None,
                    )
                )
                merged["deadline_start"] = None

        # Clear stale deadline_end if a new deadline_start pushes past it without a new end date.
        if cur["deadline_start"] and not cur["deadline_end"] and merged.get("deadline_end"):
            if cur["deadline_start"] > merged["deadline_end"]:
                changes.append(
                    TermChange(
                        email_id=email.id,
                        field="deadline_end",
                        previous=merged["deadline_end"],
                        current=None,
                    )
                )
                merged["deadline_end"] = None

        # Scalar fields: newest non-null overrides earlier value.
        for f in scalar_fields:
            new_val = cur[f]
            if new_val is None or new_val == "":
                continue
            old_val = merged.get(f)
            if f == "agency" and old_val is None:
                changes.append(
                    TermChange(
                        email_id=email.id,
                        field=f,
                        previous=None,
                        current=new_val,
                    )
                )
            elif old_val is not None and old_val != new_val:
                if isinstance(old_val, str) and isinstance(new_val, str) and old_val.strip().lower() == new_val.strip().lower():
                    continue
                changes.append(
                    TermChange(
                        email_id=email.id,
                        field=f,
                        previous=old_val,
                        current=new_val,
                    )
                )
            merged[f] = new_val

        # Usage terms: latest explicit restatement (raw text or duration) supersedes stale values.
        if cur["usage_rights_raw"] or cur["usage_rights_months"] is not None:
            if cur["usage_rights_months"] is None and merged.get("usage_rights_months") is not None:
                changes.append(
                    TermChange(
                        email_id=email.id,
                        field="usage_rights_months",
                        previous=merged["usage_rights_months"],
                        current=None,
                    )
                )
                merged["usage_rights_months"] = None
            for bf in ("usage_rights_perpetual", "whitelisting_requested"):
                if merged[bf] != cur[bf]:
                    changes.append(
                        TermChange(
                            email_id=email.id,
                            field=bf,
                            previous=merged[bf],
                            current=cur[bf],
                        )
                    )
                merged[bf] = cur[bf]
        else:
            merged["usage_rights_perpetual"] = merged["usage_rights_perpetual"] or cur["usage_rights_perpetual"]
            merged["whitelisting_requested"] = merged["whitelisting_requested"] or cur["whitelisting_requested"]

    if merged is None:
        return None, []

    merged["missing_details"] = _recompute_missing_details(merged)
    return ExtractedDealTerms.model_validate(merged), changes
