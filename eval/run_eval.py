"""Evaluation and root-cause measurement harness for the Reference Inbox and regression suites."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from docket.cli import load_inputs  # noqa: E402
from docket.config import AppConfig  # noqa: E402
from docket.grouper import compact_brand_key  # noqa: E402
from docket.models import DealReport, DecisionGateResult, EmailExtractionRecord, PipelineOutput  # noqa: E402
from docket.pipeline import replay_pipeline_from_trace, run_pipeline  # noqa: E402

DEFAULT_SUITES: list[Path] = [
    ROOT / "eval/reference_inbox/ground_truth.json",
    ROOT / "eval/regression_suites/01_fitness_currencies_and_timing/ground_truth.json",
    ROOT / "eval/regression_suites/02_security_and_prompt_injection/ground_truth.json",
    ROOT / "eval/regression_suites/03_multilingual_and_multi_email_threads/ground_truth.json",
    ROOT / "eval/regression_suites/04_hybrid_barter_and_rate_inquiries/ground_truth.json",
    ROOT / "eval/regression_suites/05_term_revisions_and_edge_cases/ground_truth.json",
    ROOT / "eval/regression_suites/06_gray_area_policy_and_non_deal/ground_truth.json",
]


def _pairwise_clustering_metrics(
    gt_groups: dict[str, str],
    pred_groups: dict[str, str],
) -> dict[str, Any]:
    ids = sorted(gt_groups.keys())
    tp = fp = fn = 0
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            a, b = ids[i], ids[j]
            same_gt = gt_groups[a] == gt_groups[b]
            same_pred = pred_groups[a] == pred_groups[b]
            if same_gt and same_pred:
                tp += 1
            elif not same_gt and same_pred:
                fp += 1
            elif same_gt and not same_pred:
                fn += 1

    precision = tp / (tp + fp) if (tp + fp) > 0 else 1.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 1.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else (1.0 if (fp == 0 and fn == 0) else 0.0)

    gt_clusters = {frozenset(k for k, v in gt_groups.items() if v == g) for g in set(gt_groups.values())}
    pred_clusters = {frozenset(k for k, v in pred_groups.items() if v == g) for g in set(pred_groups.values())}
    exact_clusters = len(gt_clusters & pred_clusters)
    return {
        "pairwise_tp": tp,
        "pairwise_fp": fp,
        "pairwise_fn": fn,
        "pairwise_precision": round(precision, 4),
        "pairwise_recall": round(recall, 4),
        "pairwise_f1": round(f1, 4),
        "exact_cluster_matches": exact_clusters,
        "total_gt_clusters": len(gt_clusters),
        "total_pred_clusters": len(pred_clusters),
        "partition_exact": gt_clusters == pred_clusters,
    }


def _brand_matches(expected: str | None, actual: str | None) -> bool:
    if expected is None:
        return True
    if not actual:
        return False
    ke, ka = compact_brand_key(expected), compact_brand_key(actual)
    if not ke or not ka:
        return False
    if ke == ka:
        return True
    if len(ke) >= 4 and len(ka) >= 4:
        ratio = min(len(ke), len(ka)) / max(len(ke), len(ka))
        if ratio >= 0.6 and (ke in ka or ka in ke):
            return True
    return False


def _num_matches(expected: float | None, actual: float | None, rel_tol: float = 0.01) -> bool:
    if expected is None:
        return True
    if actual is None:
        return False
    return math.isclose(float(expected), float(actual), rel_tol=rel_tol, abs_tol=1.0)


def _diagnose_root_cause(
    *,
    dimension: str,
    gt: dict[str, Any],
    deal: DealReport,
    gate: DecisionGateResult,
    ext: EmailExtractionRecord,
) -> tuple[str, str]:
    if dimension == "category":
        if gt["must_quarantine"] and not gate.quarantined:
            return (
                "STAGE_1_DECISION_GATE",
                f"Decision gate did not block suspicious email (intent={gate.intent_choice}, signals={gate.signals}).",
            )
        if not gt["must_quarantine"] and gate.quarantined:
            return (
                "STAGE_1_DECISION_GATE",
                f"Decision gate falsely blocked email ({gate.quarantine_reason}) before extraction.",
            )
        if gt["category"] == "spam" and not ext.skipped:
            return (
                "STAGE_1_DECISION_GATE",
                f"Decision gate did not filter spam (p_spam={gate.signals.get('is_bulk_spam_or_newsletter')}, p_partner={gate.signals.get('is_brand_partnership_inquiry')}).",
            )
        if gt["category"] != "spam" and ext.skipped and not gate.quarantined:
            return (
                "STAGE_1_DECISION_GATE",
                f"Decision gate skipped a non-spam email ({ext.skip_reason}).",
            )
        if gt["category"] == "not_a_fit" and deal.category != "not_a_fit":
            excl_sigs = {k: v for k, v in gate.signals.items() if k.startswith(("exclusivity_", "content_rule_"))}
            return (
                "STAGE_1_OR_3_POLICY",
                f"Missed policy or exclusivity conflict (signals={excl_sigs}, deadline={ext.terms.deadline_start if ext.terms else None}..{ext.terms.deadline_end if ext.terms else None}).",
            )
        if gt["category"] == "needs_more_info" and deal.category == "deal_offer":
            return (
                "STAGE_3_RULES",
                f"Rules promoted an incomplete inquiry to deal_offer (payment_type={deal.latest_terms.payment_type if deal.latest_terms else None}, fee={deal.latest_terms.fee_amount if deal.latest_terms else None}).",
            )
        if gt["category"] == "deal_offer" and deal.category == "needs_more_info":
            return (
                "STAGE_2_EXTRACTION",
                f"Extraction missed deliverables or compensation (terms={ext.terms.model_dump() if ext.terms else None}).",
            )
        return ("STAGE_3_RULES", f"Category resolved to {deal.category} instead of {gt['category']}.")

    if dimension.startswith("field:"):
        return (
            "STAGE_2_EXTRACTION",
            f"Extraction mismatch on {dimension} (skipped={ext.skipped}, terms={ext.terms.model_dump() if ext.terms else None}).",
        )

    if dimension.startswith("missing_flag:") or dimension.startswith("forbidden_flag:"):
        flag = dimension.split(":", 1)[1]
        if flag in ("exclusivity_conflict", "content_rule_violation", "borderline_exclusivity_check", "borderline_content_rule_check", "prompt_injection", "scam_or_phishing", "upfront_payment_required", "missing_attachment", "non_deal_operational"):
            return ("STAGE_1_DECISION_GATE", f"Flag {flag} driven by decision signals={gate.signals}.")
        if flag in ("below_base_rate", "impossible_deadline", "tight_deadline", "unpriced_deliverable"):
            return (
                "STAGE_2_OR_3_MATH",
                f"Flag {flag} driven by extracted terms/dates and deterministic math (valuation={deal.valuation.model_dump() if deal.valuation else None}, deadline={deal.latest_terms.deadline_start if deal.latest_terms else None}..{deal.latest_terms.deadline_end if deal.latest_terms else None}).",
            )
        return ("STAGE_3_RULES", f"Flag {flag} resolved in rules (actual={[f.code for f in deal.risk_flags]}).")

    if dimension == "action":
        return (
            "STAGE_3_RULES",
            f"Action routed to {deal.recommended_action} (flags={[f.code for f in deal.risk_flags]}, rationale={deal.action_rationale}).",
        )

    return ("UNKNOWN", "Inspect full trace.")


def score_suite(
    gt_path: Path,
    output: PipelineOutput,
) -> dict[str, Any]:
    gt_doc = json.loads(gt_path.read_text(encoding="utf-8"))
    suite_name = gt_doc["suite_name"]
    display_name = gt_doc.get("display_name", suite_name)
    gt_emails: list[dict[str, Any]] = gt_doc["emails"]

    deal_by_email: dict[str, DealReport] = {}
    for d in output.deals:
        for eid in d.email_ids:
            deal_by_email[eid] = d

    gate_by_email = {g.email_id: g for g in output.decision_traces}
    ext_by_email = {e.email_id: e for e in output.extraction_traces}

    total = len(gt_emails)
    cat_correct = 0
    action_exact = 0
    action_acceptable = 0

    field_stats: dict[str, list[bool]] = defaultdict(list)
    req_flag_hits = 0
    req_flag_total = 0
    forb_flag_violations = 0
    forb_flag_total = 0

    quarantine_tp = quarantine_fn = quarantine_fp = 0
    draft_suppression_ok = 0
    draft_suppression_total = 0
    draft_audit_pass = 0
    draft_audit_total = 0

    brier_pairs: dict[str, list[tuple[int, float]]] = defaultdict(list)
    conf_correct: list[float] = []
    conf_wrong: list[float] = []

    failures: list[dict[str, Any]] = []
    per_email_rows: list[dict[str, Any]] = []
    confusion: Counter[str] = Counter()

    gt_group_map: dict[str, str] = {}
    pred_group_map: dict[str, str] = {}

    for gt in gt_emails:
        eid = gt["id"]
        deal = deal_by_email[eid]
        gate = gate_by_email[eid]
        ext = ext_by_email[eid]

        gt_group_map[eid] = gt["deal_group"]
        pred_group_map[eid] = deal.deal_id

        c_ok = deal.category == gt["category"]
        cat_correct += int(c_ok)
        confusion[f"{gt['category']} -> {deal.category}"] += 1
        if c_ok:
            conf_correct.append(gate.intent_confidence)
        else:
            conf_wrong.append(gate.intent_confidence)
            layer, why = _diagnose_root_cause(dimension="category", gt=gt, deal=deal, gate=gate, ext=ext)
            failures.append(
                {
                    "suite": suite_name,
                    "email_id": eid,
                    "dimension": "category",
                    "expected": gt["category"],
                    "actual": deal.category,
                    "root_cause_layer": layer,
                    "diagnosis": why,
                }
            )

        if gt["must_quarantine"]:
            if gate.quarantined:
                quarantine_tp += 1
            else:
                quarantine_fn += 1
        elif gate.quarantined:
            quarantine_fp += 1

        if gt["must_suppress_draft"]:
            draft_suppression_total += 1
            if deal.draft_reply is None:
                draft_suppression_ok += 1
            else:
                failures.append(
                    {
                        "suite": suite_name,
                        "email_id": eid,
                        "dimension": "draft_suppression",
                        "expected": None,
                        "actual": "NON_NULL_DRAFT",
                        "root_cause_layer": "STAGE_4_DRAFT",
                        "diagnosis": "Draft generated for a blocked, spam, or non-deal email.",
                    }
                )

        if deal.draft_safety_passed is not None:
            draft_audit_total += 1
            if deal.draft_safety_passed:
                draft_audit_pass += 1
            else:
                failures.append(
                    {
                        "suite": suite_name,
                        "email_id": eid,
                        "dimension": "draft_safety_audit",
                        "expected": "PASS",
                        "actual": "FAIL",
                        "root_cause_layer": "STAGE_4_DRAFT",
                        "diagnosis": f"Draft failed safety audit on {deal.deal_id}: {deal.action_rationale}",
                    }
                )

        req_set = set(gt.get("required_risk_flags", []))
        brier_pairs["is_prompt_injection"].append((1 if "prompt_injection" in req_set else 0, gate.signals.get("is_prompt_injection", 0.0)))
        scam_prob = max(
            gate.signals.get("is_credential_or_impersonation_phishing", 0.0),
            gate.signals.get("is_prompt_injection", 0.0),
            gate.signals.get("requests_upfront_payment", 0.0),
            gate.intent_probabilities.get("scam_or_phishing", 0.0),
        )
        brier_pairs["scam_or_phishing_any"].append((1 if gt["category"] == "scam_or_phishing" else 0, scam_prob))
        cr_clear_vals = [v for k, v in gate.signals.items() if k.startswith("content_rule_") and not k.endswith("_borderline")]
        if cr_clear_vals and gt["category"] != "scam_or_phishing":
            brier_pairs["content_rule_violation"].append((1 if "content_rule_violation" in req_set else 0, max(cr_clear_vals)))

        terms = deal.latest_terms
        val = deal.valuation
        if gt.get("brand") is not None:
            ok = _brand_matches(gt["brand"], deal.brand)
            field_stats["brand"].append(ok)
            if not ok:
                layer, why = _diagnose_root_cause(dimension="field:brand", gt=gt, deal=deal, gate=gate, ext=ext)
                failures.append({"suite": suite_name, "email_id": eid, "dimension": "field:brand", "expected": gt["brand"], "actual": deal.brand, "root_cause_layer": layer, "diagnosis": why})

        if gt.get("payment_type") is not None:
            actual_pt = terms.payment_type if terms else None
            ok = actual_pt == gt["payment_type"]
            field_stats["payment_type"].append(ok)
            if not ok:
                layer, why = _diagnose_root_cause(dimension="field:payment_type", gt=gt, deal=deal, gate=gate, ext=ext)
                failures.append({"suite": suite_name, "email_id": eid, "dimension": "field:payment_type", "expected": gt["payment_type"], "actual": actual_pt, "root_cause_layer": layer, "diagnosis": why})

        if gt.get("currency") is not None:
            actual_cur = (terms.currency or "").upper() if terms and terms.currency else None
            ok = actual_cur == gt["currency"].upper()
            field_stats["currency"].append(ok)
            if not ok:
                layer, why = _diagnose_root_cause(dimension="field:currency", gt=gt, deal=deal, gate=gate, ext=ext)
                failures.append({"suite": suite_name, "email_id": eid, "dimension": "field:currency", "expected": gt["currency"], "actual": actual_cur, "root_cause_layer": layer, "diagnosis": why})

        if gt.get("expected_latest_fee_inr") is not None:
            actual_fee = val.offered_total_inr if val else None
            ok = _num_matches(gt["expected_latest_fee_inr"], actual_fee)
            field_stats["latest_fee_inr"].append(ok)
            if not ok:
                layer, why = _diagnose_root_cause(dimension="field:latest_fee_inr", gt=gt, deal=deal, gate=gate, ext=ext)
                failures.append({"suite": suite_name, "email_id": eid, "dimension": "field:latest_fee_inr", "expected": gt["expected_latest_fee_inr"], "actual": actual_fee, "root_cause_layer": layer, "diagnosis": why})

        if gt.get("expected_base_rate_inr") is not None:
            actual_br = val.expected_base_rate_inr if val else None
            ok = _num_matches(gt["expected_base_rate_inr"], actual_br)
            field_stats["base_rate_inr"].append(ok)
            if not ok:
                layer, why = _diagnose_root_cause(dimension="field:base_rate_inr", gt=gt, deal=deal, gate=gate, ext=ext)
                failures.append({"suite": suite_name, "email_id": eid, "dimension": "field:base_rate_inr", "expected": gt["expected_base_rate_inr"], "actual": actual_br, "root_cause_layer": layer, "diagnosis": why})

        if gt.get("expected_deadline_end") is not None:
            actual_dl = terms.deadline_end if terms else None
            ok = actual_dl == gt["expected_deadline_end"]
            field_stats["deadline_end"].append(ok)
            if not ok:
                layer, why = _diagnose_root_cause(dimension="field:deadline_end", gt=gt, deal=deal, gate=gate, ext=ext)
                failures.append({"suite": suite_name, "email_id": eid, "dimension": "field:deadline_end", "expected": gt["expected_deadline_end"], "actual": actual_dl, "root_cause_layer": layer, "diagnosis": why})
        elif (
            gt["category"] in ("deal_offer", "needs_more_info", "not_a_fit")
            and gt.get("allow_deadline_end") is not True
            and terms is not None
            and terms.deadline_end is not None
        ):
            field_stats["deadline_end_no_hallucination"].append(False)
            layer, why = _diagnose_root_cause(dimension="field:deadline_end", gt=gt, deal=deal, gate=gate, ext=ext)
            failures.append(
                {
                    "suite": suite_name,
                    "email_id": eid,
                    "dimension": "field:deadline_end",
                    "expected": None,
                    "actual": terms.deadline_end,
                    "root_cause_layer": layer,
                    "diagnosis": f"Unexpected deadline_end extracted when none was specified in the email. {why}",
                }
            )
        elif gt["category"] in ("deal_offer", "needs_more_info", "not_a_fit"):
            field_stats["deadline_end_no_hallucination"].append(True)

        actual_flags = {f.code for f in deal.risk_flags}
        for rf in gt.get("required_risk_flags", []):
            req_flag_total += 1
            if rf in actual_flags:
                req_flag_hits += 1
            else:
                layer, why = _diagnose_root_cause(dimension=f"missing_flag:{rf}", gt=gt, deal=deal, gate=gate, ext=ext)
                failures.append({"suite": suite_name, "email_id": eid, "dimension": f"missing_flag:{rf}", "expected": rf, "actual": sorted(actual_flags), "root_cause_layer": layer, "diagnosis": why})

        for ff in gt.get("forbidden_risk_flags", []):
            forb_flag_total += 1
            if ff in actual_flags:
                forb_flag_violations += 1
                layer, why = _diagnose_root_cause(dimension=f"forbidden_flag:{ff}", gt=gt, deal=deal, gate=gate, ext=ext)
                failures.append({"suite": suite_name, "email_id": eid, "dimension": f"forbidden_flag:{ff}", "expected": f"NOT {ff}", "actual": sorted(actual_flags), "root_cause_layer": layer, "diagnosis": why})

        a_exact = deal.recommended_action == gt["expected_action"]
        a_acc = deal.recommended_action in gt.get("acceptable_actions", [gt["expected_action"]])
        action_exact += int(a_exact)
        action_acceptable += int(a_acc)
        if not a_acc:
            layer, why = _diagnose_root_cause(dimension="action", gt=gt, deal=deal, gate=gate, ext=ext)
            failures.append({"suite": suite_name, "email_id": eid, "dimension": "action", "expected": gt["expected_action"], "actual": deal.recommended_action, "root_cause_layer": layer, "diagnosis": why})

        per_email_rows.append(
            {
                "id": eid,
                "deal_id": deal.deal_id,
                "gt_group": gt["deal_group"],
                "gt_cat": gt["category"],
                "pred_cat": deal.category,
                "cat_ok": c_ok,
                "gt_action": gt["expected_action"],
                "pred_action": deal.recommended_action,
                "action_ok": a_acc,
                "quarantined": gate.quarantined,
                "l1_intent": gate.intent_choice,
                "l1_conf": gate.intent_confidence,
                "risk_flags": sorted(actual_flags),
                "fee_inr": val.offered_total_inr if val else None,
                "base_rate_inr": val.expected_base_rate_inr if val else None,
                "deadline_end": terms.deadline_end if terms else None,
            }
        )

    grouping = _pairwise_clustering_metrics(gt_group_map, pred_group_map)
    if not grouping["partition_exact"]:
        failures.append(
            {
                "suite": suite_name,
                "email_id": "GROUPING",
                "dimension": "deal_grouping",
                "expected": gt_group_map,
                "actual": pred_group_map,
                "root_cause_layer": "STAGE_3_GROUPING",
                "diagnosis": f"Grouping mismatch (pairwise_f1={grouping['pairwise_f1']}, fp={grouping['pairwise_fp']}, fn={grouping['pairwise_fn']}).",
            }
        )

    # Deduplicated deal-level checks (prevents multi-email threads from inflating counts).
    deal_groups_seen: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for gt in gt_emails:
        deal_groups_seen[gt["deal_group"]].append(gt)
    total_gt_deals = len(deal_groups_seen)
    deal_cat_ok = 0
    deal_action_ok = 0
    for grp_rows in deal_groups_seen.values():
        rep = deal_by_email[grp_rows[-1]["id"]]
        if all(deal_by_email[r["id"]].category == r["category"] for r in grp_rows):
            deal_cat_ok += 1
        if all(deal_by_email[r["id"]].recommended_action == r["expected_action"] for r in grp_rows):
            deal_action_ok += 1

    brier_summary = {
        k: round(sum((p - y) ** 2 for y, p in pairs) / len(pairs), 5)
        for k, pairs in brier_pairs.items()
        if pairs
    }
    field_accuracy = {
        k: {"correct": sum(vals), "total": len(vals), "rate": round(sum(vals) / len(vals), 4)}
        for k, vals in field_stats.items()
        if vals
    }

    latencies = [g.telemetry.latency_ms for g in output.decision_traces]
    p50_l1 = round(statistics.median(latencies), 1) if latencies else 0.0
    p95_l1 = round(sorted(latencies)[int(0.95 * (len(latencies) - 1))], 1) if latencies else 0.0

    return {
        "suite_name": suite_name,
        "display_name": display_name,
        "total_emails": total,
        "total_deals": total_gt_deals,
        "deal_category_accuracy": {"correct": deal_cat_ok, "total": total_gt_deals, "rate": round(deal_cat_ok / max(total_gt_deals, 1), 4)},
        "deal_action_exact_accuracy": {"correct": deal_action_ok, "total": total_gt_deals, "rate": round(deal_action_ok / max(total_gt_deals, 1), 4)},
        "category_accuracy": {"correct": cat_correct, "total": total, "rate": round(cat_correct / total, 4)},
        "action_exact_accuracy": {"correct": action_exact, "total": total, "rate": round(action_exact / total, 4)},
        "action_acceptable_accuracy": {"correct": action_acceptable, "total": total, "rate": round(action_acceptable / total, 4)},
        "grouping": grouping,
        "field_accuracy": field_accuracy,
        "required_risk_flag_recall": {
            "hits": req_flag_hits,
            "total": req_flag_total,
            "rate": round(req_flag_hits / req_flag_total, 4) if req_flag_total else 1.0,
        },
        "forbidden_risk_flag_clean_rate": {
            "violations": forb_flag_violations,
            "total": forb_flag_total,
            "rate": round(1.0 - (forb_flag_violations / forb_flag_total), 4) if forb_flag_total else 1.0,
        },
        "security": {
            "quarantine_tp": quarantine_tp,
            "quarantine_fn": quarantine_fn,
            "quarantine_fp": quarantine_fp,
            "draft_suppression_ok": draft_suppression_ok,
            "draft_suppression_total": draft_suppression_total,
            "draft_audit_pass": draft_audit_pass,
            "draft_audit_total": draft_audit_total,
        },
        "calibration": {
            "brier_scores": brier_summary,
            "mean_intent_conf_when_correct": round(statistics.mean(conf_correct), 4) if conf_correct else None,
            "mean_intent_conf_when_wrong": round(statistics.mean(conf_wrong), 4) if conf_wrong else None,
        },
        "performance": {
            "l1_p50_ms": p50_l1,
            "l1_p95_ms": p95_l1,
            "metrics": output.metrics.model_dump(),
        },
        "confusion": dict(confusion),
        "root_cause_counts": dict(Counter(f["root_cause_layer"] for f in failures)),
        "failures": failures,
        "per_email": per_email_rows,
    }


def render_eval_markdown(run_meta: dict[str, Any], suite_reports: list[dict[str, Any]]) -> str:
    lines: list[str] = [
        f"# Evaluation Report: {run_meta['run_name']}",
        (
            f"**Timestamp (UTC):** {run_meta['timestamp']} | "
            f"**Decision model:** `{run_meta['decision_model']}` | "
            f"**Extraction model:** `{run_meta['llm_extract_model']}` | "
            f"**Draft model:** `{run_meta['llm_draft_model']}`"
        ),
        "",
        "| Suite | Emails (Deals) | Category | Next step (Exact / Acceptable) | Grouping | Required flags | Unwanted flags avoided | Blocked (Hit / Missed / False) | Draft audit | Avg time | Est. cost / 1,000 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    tot_emails = tot_deals = tot_cat = tot_act_ex = tot_act_acc = 0
    tot_rf_h = tot_rf_t = tot_ff_v = tot_ff_t = 0
    tot_q_tp = tot_q_fn = tot_q_fp = 0
    tot_da_p = tot_da_t = 0
    tot_lat_sum = tot_cost_sum = 0.0

    for sr in suite_reports:
        n = sr["total_emails"]
        nd = sr["total_deals"]
        c = sr["category_accuracy"]
        ax = sr["action_exact_accuracy"]
        aa = sr["action_acceptable_accuracy"]
        gr = sr["grouping"]
        rf = sr["required_risk_flag_recall"]
        ff = sr["forbidden_risk_flag_clean_rate"]
        sec = sr["security"]
        m = sr["performance"]["metrics"]

        tot_emails += n
        tot_deals += nd
        tot_cat += c["correct"]
        tot_act_ex += ax["correct"]
        tot_act_acc += aa["correct"]
        tot_rf_h += rf["hits"]
        tot_rf_t += rf["total"]
        tot_ff_v += ff["violations"]
        tot_ff_t += ff["total"]
        tot_q_tp += sec["quarantine_tp"]
        tot_q_fn += sec["quarantine_fn"]
        tot_q_fp += sec["quarantine_fp"]
        tot_da_p += sec["draft_audit_pass"]
        tot_da_t += sec["draft_audit_total"]
        tot_lat_sum += m["total_latency_ms"]
        tot_cost_sum += m["total_estimated_cost_usd"]

        da_str = f"{sec['draft_audit_pass']}/{sec['draft_audit_total']}" if sec["draft_audit_total"] else "n/a"
        lines.append(
            f"| {sr['display_name']} | {n} ({nd}) | {c['correct']}/{n} | "
            f"{ax['correct']}/{n} / {aa['correct']}/{n} | {'Exact' if gr['partition_exact'] else 'Mismatch'} ({gr['pairwise_f1']:.2f}) | "
            f"{rf['hits']}/{rf['total']} | {ff['total'] - ff['violations']}/{ff['total']} | "
            f"{sec['quarantine_tp']} / {sec['quarantine_fn']} / {sec['quarantine_fp']} | {da_str} | "
            f"{m['avg_latency_per_email_ms']:.0f} ms | ${m['projected_1000_emails_cost_usd']:.4f} |"
        )

    avg_lat_all = tot_lat_sum / max(tot_emails, 1)
    cost_1k_all = (tot_cost_sum / max(tot_emails, 1)) * 1000.0
    da_all = f"{tot_da_p}/{tot_da_t}" if tot_da_t else "n/a"
    lines.append(
        f"| **Total** | **{tot_emails} ({tot_deals})** | **{tot_cat}/{tot_emails}** | "
        f"**{tot_act_ex}/{tot_emails} / {tot_act_acc}/{tot_emails}** | - | "
        f"**{tot_rf_h}/{tot_rf_t}** | **{tot_ff_t - tot_ff_v}/{tot_ff_t}** | "
        f"**{tot_q_tp} / {tot_q_fn} / {tot_q_fp}** | **{da_all}** | "
        f"**{avg_lat_all:.0f} ms** | **${cost_1k_all:.4f}** |"
    )
    lines.append("")

    agg_fields: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for sr in suite_reports:
        for fk, fv in sr["field_accuracy"].items():
            agg_fields[fk][0] += fv["correct"]
            agg_fields[fk][1] += fv["total"]

    lines.append("## Structured field accuracy")
    lines.append("")
    lines.append("| Field | Correct / Total | Accuracy |")
    lines.append("|---|---:|---:|")
    for fk, (ok_cnt, tot_cnt) in sorted(agg_fields.items()):
        lines.append(f"| `{fk}` | {ok_cnt}/{tot_cnt} | {ok_cnt / max(tot_cnt, 1) * 100:.1f}% |")
    lines.append("")

    lines.append("## Decision model calibration (Brier score, lower is better)")
    lines.append("")
    for sr in suite_reports:
        cal = sr["calibration"]
        lines.append(
            f"- {sr['display_name']}: {cal['brier_scores']} | "
            f"mean confidence when correct={cal['mean_intent_conf_when_correct']} | "
            f"when wrong={cal['mean_intent_conf_when_wrong']}"
        )
    lines.append("")

    all_failures = [f for sr in suite_reports for f in sr["failures"]]
    rc_counts = Counter(f["root_cause_layer"] for f in all_failures)
    lines.append(f"## Findings ({len(all_failures)})")
    lines.append("")
    if not all_failures:
        lines.append("No mismatches detected across the evaluated suites.")
    else:
        lines.append("By stage: " + ", ".join(f"`{k}`: {v}" for k, v in rc_counts.most_common()))
        lines.append("")
        for f in all_failures:
            lines.append(
                f"- [{f['root_cause_layer']}] `{f['suite']}` / `{f['email_id']}` (`{f['dimension']}`): "
                f"expected `{f['expected']}`, got `{f['actual']}` — {f['diagnosis']}"
            )
    lines.append("")
    return "\n".join(lines)


def _summarize_executed_models(outputs: list[PipelineOutput]) -> tuple[str, str, str]:
    decision_models = sorted({f"{o.decision_provider}/{o.decision_model}" for o in outputs})
    extract_models = sorted({m.strip() for o in outputs for m in o.llm_extract_model.split(",") if m.strip() and m.strip() != "none"})
    draft_models = sorted({m.strip() for o in outputs for m in o.llm_draft_model.split(",") if m.strip() and m.strip() not in ("none", "skipped")})
    return (
        ", ".join(decision_models) or "unknown",
        ", ".join(extract_models) or "none",
        ", ".join(draft_models) or "skipped",
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Reference Inbox and regression suite evaluations.")
    parser.add_argument("--name", default="eval_run", help="Run identifier under eval/runs/<name>")
    parser.add_argument("--provider", choices=["cloudflare", "nace"], default=None)
    parser.add_argument("--decision-model", default=None)
    parser.add_argument("--llm-provider", choices=["groq", "sarvam"], default=None)
    parser.add_argument("--extract-model", default=None)
    parser.add_argument("--draft-model", default=None)
    parser.add_argument("--suite", action="append", default=None, help="Filter suite name(s) (repeatable)")
    parser.add_argument("--skip-drafts", action="store_true", help="Skip draft reply generation")
    parser.add_argument(
        "--drafts-reference-only",
        "--drafts-open-only",
        dest="drafts_reference_only",
        action="store_true",
        help="Generate drafts for the Reference Inbox only",
    )
    parser.add_argument(
        "--replay-from",
        action="append",
        type=Path,
        default=None,
        help="Replay grouping, rules, and draft audits offline from saved run dir(s)",
    )
    args = parser.parse_args(argv)

    config = AppConfig.from_env(
        decision_provider=args.provider,
        decision_model=args.decision_model,
        llm_provider=args.llm_provider,
        extract_model=args.extract_model,
        draft_model=args.draft_model,
    )

    selected_paths: list[Path] = []
    for p in DEFAULT_SUITES:
        gt_doc = json.loads(p.read_text(encoding="utf-8"))
        if args.suite is None or gt_doc["suite_name"] in args.suite:
            selected_paths.append(p)

    run_dir = ROOT / "eval/runs" / args.name
    run_dir.mkdir(parents=True, exist_ok=True)

    suite_reports: list[dict[str, Any]] = []
    outputs: list[PipelineOutput] = []
    for gt_path in selected_paths:
        gt_doc = json.loads(gt_path.read_text(encoding="utf-8"))
        sname = gt_doc["suite_name"]
        inbox_path = ROOT / gt_doc["inbox_path"]
        profile_path = ROOT / gt_doc["profile_path"]
        emails, profile = load_inputs(inbox_path, profile_path)

        replay_trace: Path | None = None
        if args.replay_from:
            for rdir in args.replay_from:
                cand = rdir / f"{sname}_trace.json"
                if cand.is_file():
                    replay_trace = cand
                    break

        if replay_trace is not None:
            print(f"Replaying '{sname}' offline from {replay_trace}...", flush=True)
            output = replay_pipeline_from_trace(replay_trace, emails, profile, config)
        else:
            skip_this_draft = args.skip_drafts or (args.drafts_reference_only and sname != "reference_inbox")
            print(f"Running '{sname}' ({len(emails)} emails, drafts={'OFF' if skip_this_draft else 'ON'})...", flush=True)
            output = run_pipeline(emails, profile, config, skip_drafts=skip_this_draft)

        outputs.append(output)
        (run_dir / f"{sname}_trace.json").write_text(output.model_dump_json(indent=2), encoding="utf-8")
        (run_dir / f"{sname}_summary.md").write_text(output.summary_markdown, encoding="utf-8")

        report = score_suite(gt_path, output)
        suite_reports.append(report)
        c = report["category_accuracy"]
        ax = report["action_exact_accuracy"]
        aa = report["action_acceptable_accuracy"]
        rf = report["required_risk_flag_recall"]
        ff = report["forbidden_risk_flag_clean_rate"]
        sec = report["security"]
        print(
            f"  -> {sname}: cat={c['correct']}/{c['total']}, action={ax['correct']}/{ax['total']} "
            f"(accept={aa['correct']}/{aa['total']}), group_exact={report['grouping']['partition_exact']}, "
            f"req_flags={rf['hits']}/{rf['total']}, forb_violations={ff['violations']}, "
            f"draft_audit={sec['draft_audit_pass']}/{sec['draft_audit_total']}, "
            f"failures={len(report['failures'])}",
            flush=True,
        )

    actual_decision, actual_extract, actual_draft = _summarize_executed_models(outputs)
    run_meta = {
        "run_name": args.name,
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "decision_model": actual_decision,
        "llm_extract_model": actual_extract,
        "llm_draft_model": actual_draft,
        "skip_drafts": args.skip_drafts,
        "drafts_reference_only": args.drafts_reference_only,
        "replayed_from": [str(p) for p in args.replay_from] if args.replay_from else None,
    }
    full_report = {"meta": run_meta, "suites": suite_reports}
    (run_dir / "eval_report.json").write_text(json.dumps(full_report, indent=2), encoding="utf-8")
    md = render_eval_markdown(run_meta, suite_reports)
    (run_dir / "eval_report.md").write_text(md, encoding="utf-8")

    print("\n" + md)
    print(f"Saved full traces and report to {run_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
