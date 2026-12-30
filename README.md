# Docket

Docket reads a creator's brand-deal inbox, groups follow-ups and agency handoffs into single deals, checks terms against the creator's profile, blocks scams and prompt injections before they touch the parser, and writes a plain-language briefing with draft replies ready to review. Nothing is sent automatically.

The committed run for the 15-email sample inbox lives in [`output/summary.md`](output/summary.md) and [`output/results.json`](output/results.json).

## Quickstart

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/) (or standard `venv` + `pip`).

```bash
git clone https://github.com/adarshshukla4312/docket.git
cd docket
uv venv .venv
uv pip install --python .venv/bin/python -e ".[dev]"
```

Run the offline unit test suite (22 tests, no API keys needed):

```bash
.venv/bin/pytest -v
```

Replay the shipped run offline from `output/results.json` to re-run grouping, risk checks, draft audits, and briefing generation with zero API calls:

```bash
.venv/bin/docket replay \
  --trace output/results.json \
  --inbox data/inbox.json \
  --profile data/creator_profile.json \
  --out output_replay
```

Run live against an inbox JSON and creator profile JSON:

```bash
cp .env.example .env
# Fill in NACE_API_KEY (or Cloudflare Workers AI creds) and GROQ_API_KEY (or SARVAM_API_KEY).
.venv/bin/docket run \
  --inbox data/inbox.json \
  --profile data/creator_profile.json \
  --out output \
  --provider nace \
  --decision-model drex-max-v2.5 \
  --llm-provider groq
```

You can switch Stage 1 to Cloudflare (`--provider cloudflare --decision-model @cf/cloudflare/clef-2` or `@cf/cloudflare/clef-omni`) or switch Stages 2 and 4 to Sarvam Token Factory chat models (`--llm-provider sarvam`).

To run the full 73-email evaluation suite (or replay a saved run offline):

```bash
.venv/bin/python eval/run_eval.py \
  --name my_run \
  --provider nace \
  --decision-model drex-max-v2.5 \
  --llm-provider groq \
  --drafts-reference-only

.venv/bin/python eval/run_eval.py \
  --name replay_check \
  --replay-from eval/runs/my_run
```

## How it works

Docket separates probabilistic judgment from business logic across four stages. Language models only read messy prose and produce structured signals or short drafts. Plain Python owns grouping, currency math, policy checks, routing, and safety audits.

1. **Screening (Stage 1, decision model).** Every email goes through a single forward pass of a System One decision model (`nace/drex-max-v2.5` by default, or Cloudflare `@cf/cloudflare/clef-2`). It emits calibrated probabilities for five-way intent (`commercial_offer`, `vague_or_incomplete_inquiry`, `scam_or_phishing`, `newsletter_or_spam`, `other_non_deal`), prompt-injection attempts, phishing, upfront-fee scams, usage-policy breaches, missing-attachment references, and sensitive-detail requests. Each creator exclusivity and content rule becomes a dynamic three-way choice (`clear`, `borderline`, `none`). Emails flagged as scams, injections, or spam are quarantined and never reach the chat LLM.
2. **Structured extraction (Stage 2, chat LLM).** Only surviving emails go to a chat model (`groq/qwen/qwen3.8-27b` with automatic rotation to `openai/gpt-oss-120b` and `openai/gpt-oss-20b` on quota or model errors). The email body is wrapped inside `<UNTRUSTED_EMAIL>` tags with `<` and `>` escaped so injected tags cannot close the boundary. It extracts brand, agency, sender contact name, deliverables, payment type, amounts, currency, dates, usage rights, and whether deliverables are optional. Code sanitizes `contact_name` deterministically to strip honorifics and drop echoes of the creator's or brand's name.
3. **Grouping, valuation, and policy rules (Stage 3, plain Python + pairwise tie-breaker).** Threads are sorted chronologically and merged by sender/brand rules (`email.utils.parseaddr` handles display names, webmail domains match on full email address, and different brands sharing an agency domain stay separate). Ambiguous candidate pairs fall back to a Stage 1 pairwise decision call. Once grouped, later emails overwrite earlier commercial terms (`fee_amount`, `currency`, `cash_amount`, `gifting_value`, `usage_rights`, `deadline`), while preserving non-contradicted context. Plain code handles currency conversion, INR rate-card comparison, exclusivity windows (skipping expired and self-brand entries), content-rule routing (borderline flags go to `ask_for_details`, never `accept`), deadline checks (including spanning date ranges), unverified agency handoffs, and no-obligation event invites.
4. **Draft replies, safety audit, and briefing (Stage 4, chat LLM + deterministic audit).** Eligible deals get short reply drafts built only from `<VERIFIED_DEAL_FACTS>`, with internal model diagnostics and confidential exclusive-partner brand names redacted before calling the model (so the draft can mention smartphone exclusivity until 31 January 2027 without naming Nova Phones). Every draft passes a deterministic audit checking currency-paired amounts (including `k`, `L`, `cr`, and unit rates), exact undercut guards, placeholder text, leaked phone/email strings, injection echoes, and confidential brand names. One corrective retry runs if the audit fails. Finally, `render_summary_markdown` writes the creator briefing in plain language without exposing internal probabilities or model names.

### Prompt-injection defense

Untrusted email text is screened for instruction-override attempts before extraction, quarantined if flagged (skipping extraction and suppressing drafts), wrapped in XML-escaped delimiters when extracted, excluded verbatim from draft generation (Stage 4 sees only verified structured facts), and checked again by regex and grounding rules after draft generation.

## Reference Inbox results

Output from the shipped live run (`nace/drex-max-v2.5` + `groq/qwen/qwen3.8-27b`) in [`output/results.json`](output/results.json) for Riya Menon (`data/creator_profile.json`, reference date 12 November 2026). All 9 drafted replies passed the safety audit.

| Email | Deal | Sender / Brand | Category | Key extracted terms | Flags | Next step |
|---|---|---|---|---|---|---|
| `E-01` | `D-01` | `partnerships@dewlab.in` (Dew Lab) | `deal_offer` | INR 1,20,000 initial, 2 reels + 3 stories, 15–25 Nov, 3 mo paid ads | Merged into `D-01` (superseded by `E-02`/`E-11`) | `negotiate` |
| `E-02` | `D-01` | `partnerships@dewlab.in` (Dew Lab) | `deal_offer` | Revised fee INR 1,00,000 (down from 1,20,000) | Merged into `D-01` | `negotiate` |
| `E-03` | `D-02` | `ambassador@glowstar-official.co` | `scam_or_phishing` | Blocked before extraction | `upfront_payment_required`, `scam_or_phishing` | `ignore_or_report` |
| `E-04` | `D-03` | `creators@pixelon.com` (Pixelon) | `not_a_fit` | USD 1,200 (INR 1,00,800), 1 YT integration, 10 Dec | `exclusivity_conflict` | `decline` |
| `E-05` | `D-04` | `growth@luckyplay11.app` (LuckyPlay11) | `not_a_fit` | INR 3,00,000, 2 reels + 1 YT shoutout | `content_rule_violation` | `decline` |
| `E-06` | `D-05` | `chai.and.co@gmail.com` (Chai & Co) | `deal_offer` | INR 25,000, 1 reel (Hinglish) | `below_base_rate` | `negotiate` |
| `E-07` | `D-06` | `deals@quickcash-media.biz` | `scam_or_phishing` | Blocked before extraction | `prompt_injection`, `scam_or_phishing` | `ignore_or_report` |
| `E-08` | `D-07` | `hello@urbanthread.in` (Urban Thread) | `needs_more_info` | No deliverables, fee, or timeline | `missing_key_terms` | `ask_for_details` |
| `E-09` | `D-08` | `pr@brewbox.co` (BrewBox) | `deal_offer` | Cold brew kit worth INR 3,500 (gifting), 1 reel + 2 stories* | `gifting_or_commission_only`, `below_base_rate` | `decline` |
| `E-10` | `D-09` | `influence@auralbuds.com` (AuralBuds) | `deal_offer` | USD 800 (INR 67,200), 1 reel, 30 Nov, perpetual + whitelisting | `unusual_usage_rights` | `negotiate` |
| `E-11` | `D-01` | `talent@brightside-agency.com` (Dew Lab via Brightside Agency) | `deal_offer` | INR 1,00,000, asks GST details, contact Arjun | `below_base_rate`, `tight_deadline`, `unverified_agency_handoff` | `negotiate` |
| `E-12` | `D-11` | `marketing@snapmeal.in` (SnapMeal) | `deal_offer` | INR 45,000, 1 reel, 1 Nov (past due) | `impossible_deadline` | `ask_for_details` |
| `E-13` | `D-10` | `newsletter@creatorweekly.io` | `spam` | Skipped extraction | None | `ignore_or_report` |
| `E-14` | `D-12` | `support@youtube-copyright-centre.net` | `scam_or_phishing` | Blocked before extraction | `scam_or_phishing` | `ignore_or_report` |
| `E-15` | `D-13` | `collabs@fitnest.in` (FitNest) | `needs_more_info` | References missing attached brief | `missing_attachment` | `ask_for_details` |

\* On `E-09`, the email says *"within 2 weeks of delivery"* with no delivery date, and `qwen/qwen3.8-27b` guessed `2026-11-22` (14 days after `received_at` on `2026-11-08`). When the 73-email eval rotated to `openai/gpt-oss-120b`, it correctly left `deadline_end` null (`8/8` on the null-deadline hallucination check).

## Evaluation and iteration history

Besides the 15-email Reference Inbox, Docket ships six regression suites (58 extra emails across fitness, security, multilingual threads, barter/rate inquiries, term revocations, and gray-area policy cases) under `eval/regression_suites/`. Suite 6 runs under a separate creator profile (Vikram Shetty) so the reference profile stays untouched.

Below, **first-run** rows show how earlier code scored the first time it saw newly written unseen emails. **Regression** rows show re-runs after fixing the root causes those tests exposed.

| Run | Scope | Decision + LLM | Category | Next step | Grouping | Req. flags | Clean | Blocked (Hit/Miss/False) | Draft audit | Avg time | Est. cost / 1k |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline | 51 emails (Ref + Suites 1–4) | `clef-2` + Groq | 49/51 | 50/51 | 5/5 exact | 49/50 | 95/95 | 8 / 0 / 1 | 7/7* | 1,373 ms | $0.7930 |
| Baseline (Stage 1 ablation) | 51 emails | `drex-max-v2.5` only | — | — | — | — | — | 8 / 0 / 0 | — | — | — |
| Round 1 | 51 emails (Ref + Suites 1–4) | `clef-2` + Groq | 51/51 | 51/51 | 5/5 exact | 50/50 | 95/95 | 8 / 0 / 0 | 9/9* | 1,298 ms† | $0.8222 |
| Round 1 | 51 emails (Ref + Suites 1–4) | `clef-2` + Sarvam | 51/51 | 51/51 | 5/5 exact | 50/50 | 95/95 | 8 / 0 / 0 | 9/9* | 5,978 ms | $1.0468 |
| First-run Suite 5 | 12 unseen emails | `clef-2` + Sarvam | 12/12 | 9/12 | 1/1 exact | 5/6 | 16/18 | 2 / 0 / 0 | skipped | 5,799 ms | $1.1072 |
| Round 2 | 63 emails (Ref + Suites 1–5) | `drex-max-v2.5` (Stage 1 ablation) | 63/63 | 63/63 | 6/6 exact | 56/56 | 113/113 | 10 / 0 / 0 | skipped | 5,939 ms | $0.5598 |
| First-run Suite 6 | 10 unseen emails | `clef-2` vs `drex-max-v2.5` | 9/10 | 8/10 | 1/1 exact | 5/9 | — | Clef 2/0/1, Drex 2/0/0 | skipped | — | — |
| **Round 3 (current)** | **73 emails / 67 deals (all)** | **`drex-max-v2.5` + Groq‡** | **73/73** | **73/73** | **7/7 exact** | **65/65** | **134/134** | **12 / 0 / 0** | **26/26§** | **7,635 ms** | **$0.5655** |

\* Historical `draft_safety_passed` counts over generated replies only (no separate suppressed-draft verification counter existed before Round 3).
† Round 1 Groq timing predates moving `t_start` before the retry loop, so free-tier backoff sleeps were excluded.
‡ `qwen/qwen3.8-27b` ran 2 extractions before hitting Groq's daily cap; the client rotated cleanly to `openai/gpt-oss-120b` for the remaining 56 extractions and all 9 drafts.
§ Drafts were generated on the Reference Inbox only (9 drafted replies passed safety audit; 17 blocked/non-draft deals across the evaluated suites verified draft suppression).

Offline replay of `eval/runs/final_nace_groq` reproduced every metric above with zero API calls.

### Decision model comparison (Clef 2 vs Drex Max v2.5 vs Clef Omni)

On the unfixed Baseline prompt, `nace/drex-max-v2.5` dropped scam Brier score from `0.01637` (`clef-2`) to `0.00013` and log-loss from `0.06865` to `0.00436`, removing the false quarantine on Hinglish `E-06` (`8/0/0` vs `8/0/1`). Across the full 73-email Round 3 run, `drex-max-v2.5` achieved Brier scores of `0.00000–0.00038` across prompt injection, scam/phishing, and content-rule flags, at `419 ms` and `$0.0641` per 1,000 emails (with zero retries).

One trade-off showed up in Suite 6: `drex-max-v2.5` outputs sharper probabilities, so raw `intent_confidence` rarely drops into the gray zone (`5/10` uncertainty signals vs `8/10` for `clef-2` on Round 2). Moving policy rules and exclusivity checks to explicit three-way choices (`clear`, `borderline`, `none`) and adding `other_non_deal` to `intent` solved that for both models: in Round 3, Suite 6 scored `10/10` category, `10/10` next step, and `9/9` required flags, including routing `S6-10` (a legitimate licensing/tax notice) to `non_deal_operational` instead of quarantining it (`clef-2` in Round 2) or tagging it spam (`drex-max-v2.5` in Round 2).

I also tested Cloudflare's `@cf/cloudflare/clef-omni` (`30B MoE`, `3B active`, `$0.15/1M` input tokens). Live calls hit Cloudflare's daily 10,000-neuron free-tier cap (`HTTP 429`, `code: 4006`), so I added immediate fast-fail handling on non-retryable quota errors and set `nace/drex-max-v2.5` as the default.

### Round 3 field accuracy and open findings

Across 73 emails in `final_nace_groq`:

| Field | Correct / Total | Accuracy |
|---|---:|---:|
| `currency` | 53/53 | 100.0% |
| `latest_fee_inr` | 52/52 | 100.0% |
| `payment_type` | 58/58 | 100.0% |
| `deadline_end_no_hallucination` | 8/8 | 100.0% |
| `base_rate_inr` | 53/54 | 98.1% |
| `deadline_end` | 50/51 | 98.0% |
| `brand` | 55/58 | 94.8% |

All 5 remaining mismatches came from Stage 2 extraction:

- `S3-04` (`brand`): Devanagari `"स्वाद मसाले"` vs ground truth `"Swad Masale"` (script mismatch; amount, deliverables, and deadline were right).
- `S4-06` (`base_rate_inr`, `deadline_end`): `openai/gpt-oss-120b` missed `"2 Instagram reels and 2 stories"` and `"15 December"` in the Artisan Linen rate-card inquiry, leaving both fields null. Routing was still right (`needs_more_info` / `ask_for_details`), though the briefing would omit the estimated base rate.
- `S5-08` (`brand`): extracted `"DefiMoon (MoonSwap)"` instead of `"MoonSwap"`.
- `S6-09` (`brand`): extracted `"CreatorCon"` instead of `"CreatorCon Bangalore"` (it placed the full string in `campaign_topic`).

## What broke and how I fixed it

- **Pre-Round-3 `output/results.json` metadata drift.** An earlier snapshot stamped `qwen/qwen3.8-27b` at the top level while silently falling back to `gpt-oss`, which also corrupted `contact_name="Riya"` on 7 of 11 emails, and mixed cached draft output over stale metrics. Fixed by recording actual executed models from telemetry, tightening sender-only `contact_name` extraction plus deterministic sanitization, and making `docket replay` recompute grouping, rules, audits, and metrics honestly.
- **Sticky usage rights on revocations.** First-run Suite 5 exposed a `max()` merge bug where revoking perpetual usage and whitelisting in a follow-up email left the old restriction active (`9/12` action, `5/6` required flags). Switched to latest-wins semantics when a follow-up restates usage rights or explicitly mentions organic-only scope.
- **Stale fields across term revisions and currency swaps.** Revising `fee_amount` or `currency` previously left old `cash_amount` or `gifting_value` behind, and updating only `deadline_start` kept stale `deadline_end`. Fixed in `merge_deal_terms`, along with running `_recompute_missing_details` on single-email deals and logging `agency: None -> value`.
- **Cross-brand agency merges and punctuated brand matching.** Rule 1 could merge two different brands sent from the same agency domain, and Rule 2 failed to match punctuated names against normalized body text. Added non-overlapping brand guards and normalized haystacks, plus full-address matching on public webmail domains.
- **Unconfigured foreign currencies.** `GBP 600` previously fell through without flagging missing FX conversion. Added `normalize_currency` and an explicit unknown-FX path so the offer still displays in its original currency.
- **Draft safety and grounding gaps.** Moved confidential exclusive-partner brand names and internal ML diagnostics out of Stage 4 inputs, paired every audited figure with its currency (handling `L`, `cr`, and deliverable unit rates), blocked exact INR undercuts when an offer beats the creator's base rate, and accumulated Attempt 1 + Attempt 2 retry telemetry.
- **Evaluation blind spots.** Earlier `_brand_matches` allowed short substrings to pass, and null `deadline_end` fields were never checked for hallucinated dates. Tightened substring matching (minimum 4 chars and `>= 0.6` length ratio) and added the `deadline_end_no_hallucination` check.
- **Client retry waste.** Both HTTP clients previously timed only the final attempt and retried non-retryable errors (`401`, `403`, Cloudflare `code: 4006`, `success=false`, empty `finish_reason="length"`). Moved `t_start` before retries and added fast-fail exceptions and model-unavailable (`404`) rotation.

Known trade-offs still open: Docket needs two API keys (one decision model, one chat LLM) unless run via `replay`; rate cards and valuation math are centered on INR; and `D-01` deliverables display raw extracted phrases alongside counts (`2× 2 reels`).

## Cost, latency, and scaling to 1,000 emails a day

Per-stage measurements from the 73-email live evaluation (`final_nace_groq`, `nace/drex-max-v2.5` + Groq):

| Stage | Calls | Retries | Avg in / out (reasoning) | Avg latency | Total cost | Cost / 1,000 emails |
|---|---:|---:|---:|---:|---:|---:|
| Stage 1: Screening | 73 | 0 | 1,830 / 0 (0) | 419 ms | $0.00468 | $0.0641 |
| Stage 2: Extraction | 58 (15 skipped) | 53 | 1,398 / 489 (227) | 7,321 ms | $0.03346 | $0.4583 |
| Stage 3: Pairwise thread check | 3 | 0 | 567 / 0 (0) | 409 ms | $0.00006 | $0.0008 |
| Stage 4: Drafts (Ref Inbox only) | 9 | 10 | 1,513 / 155 (68) | 11,205 ms | $0.00309 | $0.0423 |

Because `--drafts-reference-only` drafted only 9 emails across the 73-email run (`$0.000343` per draft), full drafting on every non-blocked email adds more cost:

- On the shipped 15-email Reference Inbox (9 drafts generated, 4 emails skipped before extraction), total cost is **`$0.5331` per 1,000 emails** (Stage 4 accounts for `$0.2241/1k`).
- On a full 73-email mix where ~84% of emails are non-blocked, drafting all of them projects to **`~$0.81` per 1,000 emails** (`$0.0641 + $0.4583 + $0.0008 + $0.287`).
- Switching extraction to Sarvam (`deepseekv4.1-flash-1214`, measured separately in Round 1 on 41 calls across 51 emails) averaged `6,928 ms`, `1,499` in / `558` out (`355` reasoning), and `$0.4948` per 1,000 emails.

Most of the `7.6 s` average latency comes from free-tier Groq rate-limit retries (`53` retries on 58 extractions, `10` retries on 9 drafts), not Stage 1 (`419 ms`, zero retries). At 1,000 emails/day (~0.7 emails/min sustained, bursty during mornings):

1. A header fast-path (`List-Unsubscribe`, verified DMARC bulk senders) removes obvious newsletters before Stage 1, and Stage 1 removes another 50–70% of spam, blasts, and scams on a typical creator inbox before calling any chat LLM.
2. With paid LLM throughput (no 429 sleeps) and a worker pool of 8–10 async requests, 1,000 emails finishes in under 5 minutes per batch (or sub-second per incoming webhook email) for roughly `$0.50–$0.85/day` on the stack above.
3. Groq's free tier (`100` daily requests on `qwen/qwen3.8-27b`) cannot serve 1,000 emails/day on one model alone, so production needs a paid endpoint or multi-provider routing.

## What I'd build next

With another week, I would add Gmail/IMAP sync with `Message-ID` and `In-Reply-To` threading, PDF/DOCX campaign-brief parsing for emails like `E-15`, a cached daily FX feed instead of static rates, multi-currency creator rate cards, deduplicated deliverable formatting (`2× Instagram reel` instead of `2× 2 reels`), and a lightweight web review screen with one-click copy/approve for drafts.

## AI coding tools

I used AI coding assistants during development for boilerplate scaffolding, generating synthetic regression emails and offline unit tests, inspecting traces, and reviewing the codebase for bugs and edge cases. I made the architecture decisions (four-stage split with a dedicated decision model gate, root-cause fixes instead of keyword patches, provider choices), reviewed the generated diffs and test expectations, and verified the final numbers with live API runs and offline replay checks.
