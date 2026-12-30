"""Command-line interface for Docket."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from docket.config import AppConfig
from docket.models import CreatorProfile, Email
from docket.pipeline import replay_pipeline_from_trace, run_pipeline


def load_inputs(inbox_path: Path, profile_path: Path) -> tuple[list[Email], CreatorProfile]:
    raw_inbox = json.loads(inbox_path.read_text(encoding="utf-8"))
    if isinstance(raw_inbox, dict) and "emails" in raw_inbox and isinstance(raw_inbox["emails"], list):
        raw_items = raw_inbox["emails"]
    elif isinstance(raw_inbox, list):
        raw_items = raw_inbox
    else:
        raise ValueError(f"Expected a JSON list of emails (or {{'emails': [...]}}) in {inbox_path}.")

    emails = [Email.model_validate(item) for item in raw_items]
    seen_ids: set[str] = set()
    for em in emails:
        if em.id in seen_ids:
            raise ValueError(f"Duplicate email id {em.id!r} in {inbox_path}.")
        seen_ids.add(em.id)

    raw_profile = json.loads(profile_path.read_text(encoding="utf-8"))
    profile = CreatorProfile.model_validate(raw_profile)
    return emails, profile


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="docket",
        description="Docket — brand-deal inbox triage, risk checks, and grounded draft replies",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run_cmd = sub.add_parser("run", help="Process an inbox JSON against a creator profile JSON")
    run_cmd.add_argument("--inbox", type=Path, default=Path("data/inbox.json"), help="Path to inbox JSON")
    run_cmd.add_argument(
        "--profile", type=Path, default=Path("data/creator_profile.json"), help="Path to creator profile JSON"
    )
    run_cmd.add_argument("--out", type=Path, default=Path("output"), help="Output directory for results and summary")
    run_cmd.add_argument(
        "--provider",
        choices=["cloudflare", "nace"],
        default=None,
        help="Decision model provider override (default from DECISION_PROVIDER or nace)",
    )
    run_cmd.add_argument("--decision-model", default=None, help="Decision model ID override")
    run_cmd.add_argument(
        "--llm-provider",
        choices=["groq", "sarvam"],
        default=None,
        help="Chat LLM provider override (default from LLM_PROVIDER or groq)",
    )
    run_cmd.add_argument("--extract-model", default=None, help="Extraction LLM model override")
    run_cmd.add_argument("--draft-model", default=None, help="Draft LLM model override")
    run_cmd.add_argument("--skip-drafts", action="store_true", help="Skip draft reply generation")

    replay_cmd = sub.add_parser(
        "replay",
        help="Re-run grouping, rules, draft audits, and briefing offline from a saved results.json (no API keys required)",
    )
    replay_cmd.add_argument("--trace", type=Path, default=Path("output/results.json"), help="Saved trace JSON")
    replay_cmd.add_argument("--inbox", type=Path, default=Path("data/inbox.json"), help="Path to inbox JSON")
    replay_cmd.add_argument(
        "--profile", type=Path, default=Path("data/creator_profile.json"), help="Path to creator profile JSON"
    )
    replay_cmd.add_argument("--out", type=Path, default=Path("output_replay"), help="Output directory")
    return parser


def _write_outputs(out_dir: Path, output) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / "results.json"
    summary_path = out_dir / "summary.md"
    results_path.write_text(output.model_dump_json(indent=2), encoding="utf-8")
    summary_path.write_text(output.summary_markdown, encoding="utf-8")

    m = output.metrics
    print(f"Processed {m.total_emails} emails -> {m.total_deals} grouped deals ({m.quarantined_emails} blocked)")
    print(
        f"Models used: decision={output.decision_provider}/{output.decision_model} | "
        f"extract={output.llm_extract_model} | draft={output.llm_draft_model}"
    )
    print(
        f"Calls: decision={m.decision_model_calls}, extract={m.llm_extraction_calls} "
        f"(skipped={m.llm_extraction_skipped}), draft={m.llm_draft_calls}"
    )
    print(
        f"Avg latency/email: {m.avg_latency_per_email_ms:.0f} ms | "
        f"Est. cost/email: ${m.avg_cost_per_email_usd:.6f} | "
        f"Projected 1,000 emails/day: ${m.projected_1000_emails_cost_usd:.4f}"
    )
    print(f"Wrote {summary_path} and {results_path}")


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "run":
        config = AppConfig.from_env(
            decision_provider=args.provider,
            decision_model=args.decision_model,
            llm_provider=args.llm_provider,
            extract_model=args.extract_model,
            draft_model=args.draft_model,
        )
        emails, profile = load_inputs(args.inbox, args.profile)
        output = run_pipeline(emails, profile, config, skip_drafts=args.skip_drafts)
        _write_outputs(args.out, output)
        return 0

    if args.command == "replay":
        config = AppConfig.from_env()
        emails, profile = load_inputs(args.inbox, args.profile)
        output = replay_pipeline_from_trace(args.trace, emails, profile, config)
        _write_outputs(args.out, output)
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
