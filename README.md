# Cashout Guard

Risk checks for cashouts in rewards / real-money apps. Cashout backend calls one
endpoint, gets approve, review or block with reasons. Policies are YAML, replayed
against history before they ship. Held cashouts go to a review queue where a
copilot drafts case notes; every number in a note is checked against the data it
cites.

MVP on synthetic data: 12.5k accounts, 72 planted fraud rings, honest users built
to look like them. Numbers show how the system behaves, not how it would do on a
real app.

![Review queue with a blocked cashout, its linked group and the copilot's case note](docs/console.png)

## Policy replay

`cashout-replay` runs history under live and candidate policy (same model, same
features) and fails the candidate if it hurts honest users past the limits in
[`policies/guardrails.yaml`](policies/guardrails.yaml). Exits 1 on failure, so it
can gate a PR.

| candidate (vs v1, test split) | change | result |
|---|---|---|
| [`v2_device_sweep`](reports/replay_v1_vs_v2_device_sweep.md) | review any cashout from a shared device, review threshold 0.70 → 0.50 | **FAIL**: fraud stopped 93.2% → 94.5%, but 89.6% of household cashouts held, reviews 3.9 → 37.9 per 1k |
| [`v2_lower_review`](reports/replay_v1_vs_v2_lower_review.md) | review threshold 0.70 → 0.60 | **FAIL**: +0.7 pts fraud stopped, household holds 5.5% → 8.7% |
| [`v2_longer_payout_delay`](reports/replay_v1_vs_v2_longer_payout_delay.md) | hold approved payouts 72h instead of 24h | **PASS**: no change on test; on train +0.3 pts fraud stopped, no honest payout cancelled |

v1 came out of same loop. v0 held 15.3% of household cashouts on train (siblings
on one tablet cashing out to a parent's account look like a small ring). Limiting
the two group rules to accounts under 14 days old cut that to 7.8% with no fraud
catch lost ([`replay_v0_vs_v1.md`](reports/replay_v0_vs_v1.md)). Still over the 5%
limit.

![Replay of v2_device_sweep failing its guardrails](docs/replay.png)

## How it works

- `POST /v1/cashouts/decide`: deterministic, no LLM or network call. Idempotent on
  `cashout_id` (same payload → same answer, different payload → 409). Naive
  timestamp or amount over balance → 422. Scoring error → REVIEW.
- Each decision goes to `data/decisions.jsonl` with policy version, probability,
  rules fired, reasons and features.
- Features come from an in-memory store fed events in time order, so a decision
  only sees the past. Training, eval, replay and API share this code; a test
  truncates history and checks no feature changes.
- Accounts link on shared device, shared payout destination (UPI, PayPal, gift-card
  email) or referral, if created within 72h of each other. IP never links (offices,
  campuses, carrier NAT).
- Model: logistic regression with sign-constrained weights. Shared devices /
  destinations, links and bonus-heavy balances can only raise risk; age and real
  play can only lower it. Unconstrained fit gave several of those the wrong sign;
  constraint costs under a point of PR-AUC (0.954 → 0.947).
- Policies (`policies/*.yaml`) hold thresholds and rules. Rules only escalate.
  Candidate can run in shadow next to live.
- Approved payouts wait out a release delay. On a block or reviewer reject, linked
  group's payouts still in that delay get cancelled (group freeze).

## Review copilot

For a held cashout, copilot calls read-only tools (decision, account, linked group,
payout destination, similar past cases) and returns release / hold / escalate plus
claims citing tool outputs by call id and path. Checker drops claims whose numbers
don't match the cited evidence, and turns RELEASE into ESCALATE if the cashout was
blocked, a rule fired or a linked account was blocked. No write access. Same tools
over MCP (`cashout-mcp`) for Claude Code, Cursor, OpenClaw.

Two drafters behind the checker:

- **template** (default): past the hard blockers, release if score < 0.85.
- **LLM** (any litellm model): also gets `get_similar_cases`, fraud counts from past
  held cases (train split) with the same score band and mix of signals (disposable
  email, account under a week, linked accounts that barely play). Tool picks the
  closest comparison with ≥10 cases; model releases if that was fraud ≤1 in 10
  times, unless the case itself shows otherwise. So a disposable email only counts
  against a user if it meant fraud here; on train it mostly didn't.

Rule and thresholds were picked on train (leave-one-out: 55/69 honest released,
1/7 fraud past the hard rules released; template cutoff: 59/69 and 2/7). Notes
are drafted with replay paused 24h after the hold, so no drafter sees the future.

Gemini 2.5 Flash, 42 held test cashouts: all 29 releasable honest ones plus 10% of
those with a hard blocker ([`copilot_eval_llm.md`](reports/copilot_eval_llm.md)):

| | Gemini 2.5 Flash | template |
|---|---:|---:|
| honest users released, of 29 | **22** | 21 |
| fraud it tried to release, of 13 | 0 | 0 |
| notes passing the checker | 42 / 42 | 42 / 42 |

Gemini clears accounts the score flags but past cases say are safe (two families,
a referral pair, a light player; 0.88-0.92) and holds accounts under a week old
that look like past fraud. Template does the opposite on those 7. All 135 held test fraud cases trip a hard blocker, so on test the
guardrail does the fraud-stopping; judgment was checked on train, where 7 fraud
cases got past the hard rules. Template on all 173:
[`copilot_eval_template.md`](reports/copilot_eval_template.md).

## Results (v1, test split)

Rings, households and referral pairs stay whole on one side of the split; every
ring type is in test: 22 rings, 146 fraud cashouts out of 9,552.

| | |
|---|---:|
| fraud cashouts stopped (held, or cancelled by group freeze) | 93.2% |
| fraud paid out | $138 of $1,146 |
| honest cashouts sent to review / blocked | 0.37% / 0.03% |
| reviews per 1,000 cashouts | 3.9 |
| planted rings found as linked groups | 21 of 22 |
| scoring latency p95, in-process | 0.28 ms |

With one ring type left out of training, model still holds 100% of naive_shared,
proxy_rotated and referral_farm test cashouts, 70% of fresh_device (85% when
seen) and none of stealth. CIs, per-segment numbers and the honest cashouts it
holds: [`reports/eval.md`](reports/eval.md).

## Limitations

- Stealth rings (fresh device, IP and destination per account, normal earn rate)
  get through. Needs device-integrity signals, proxy detection or beneficiary names.
- Households held 5.5% on test (7.8% on train), over the 5% limit.
- Only 36% of linked groups on test are mostly fraud; links are evidence, not
  verdicts.
- Group freeze rarely fires (2 times in all history): a ring's exposing block
  usually lands after its first payout is out.
- Policy ignores amount; expected loss vs review cost would be a better threshold.
- No per-day caps, first-cashout limits, KYC step-up or geo rules. Earn events are
  assumed clean (no offerwall / emulator fraud).
- Not production-hardened: float amounts, in-memory store, decision log in a local
  file, latency budget checked after scoring.
- Similar-case counts come from train cases scored by a model fit on them, so score
  bands are a bit overconfident.

## Run it

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\Activate.ps1
pip install -e ".[serve,dev]"

pytest                             # ~15 s
cashout-eval                       # reports/eval.md
cashout-replay --candidate policies/v2_device_sweep.yaml    # exits 1
cashout-api                        # console at http://127.0.0.1:8000, docs at /docs
cashout-mcp                        # MCP server (stdio)
```

First run generates data under `data/` (a few seconds). API trains and replays
history on startup (15-20 s). Deep links: `/#case=cash_030819&note=1`,
`/#tab=replay&report=replay_v1_vs_v2_device_sweep`.

Shadow mode: `CG_SHADOW_POLICY=policies/v2_lower_review.yaml cashout-api`, then
`GET /v1/shadow/disagreements`.

LLM copilot: `pip install -e ".[llm]"`, set `CG_LLM_MODEL` (litellm model string)
and the provider's key, then `cashout-copilot-eval --llm --blocked-share 0.1 --rpm 8`.

## Layout

```
config/generator.yaml      synthetic population: rings and honest look-alikes
policies/                  v1 (live), v0, candidates, guardrails.yaml
src/cashout_guard/
  engine/store.py          point-in-time store, linking, union-find
  scorer/                  sign-constrained model, reasons
  policy/                  policy schema, rules, group freeze
  service.py               decide, review, idempotency, shadow, log
  replay/                  replay, group split, policy diff + guardrails
  eval/                    held-out eval and metrics
  copilot/                 tools, drafters, checker, past-case history, eval
  api/                     FastAPI app and single-file console
  mcp_server/              MCP server (read-only tools)
reports/                   generated eval, replay and copilot reports
```
