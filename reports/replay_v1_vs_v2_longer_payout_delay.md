# Policy replay: v1 -> v2_longer_payout_delay  (PASS)

_Release delay 24h -> 72h. Decisions unchanged._

Replayed on the **test** split with the same model and history for both policies. 0 decisions changed.

| metric | base | candidate | change |
|---|---:|---:|---:|
| fraud cashouts held at decision | 92.47% | 92.47% | +0.00 pts |
| fraud cashouts stopped (held or cancelled) | 93.15% | 93.15% | +0.00 pts |
| fraud paid out | $138 | $138 | +0 |
| honest cashouts held | 0.40% | 0.40% | +0.00 pts |
| honest cashouts blocked | 0.03% | 0.03% | +0.00 pts |
| honest payouts cancelled | 0.00% | 0.00% | +0.00 pts |
| honest money delayed or cancelled | $383 | $383 | +0 |
| reviews per 1k cashouts | 3.87 | 3.87 | +0.00 |
| p95 latency (ms) | 0.33 | 0.29 | -0.04 |
| rings stopped (half or more of their cashouts) | 20 | 20 | +0 |

## Guardrails

FAIL = over the limit and worse than the live policy (blocks the change). warn = over the limit but no worse than live (a known issue, reported).

| check | result | detail |
|---|---|---|
| honest held rate | pass | 0.40% (live 0.40%, limit 2.00%) |
| honest block rate | pass | 0.03% (live 0.03%, limit 0.20%) |
| honest payouts cancelled | pass | 0.00% (live 0.00%, limit 0.20%) |
| segment held: honest | pass | 0.16% (live 0.16%, limit 5.00%) |
| segment blocked: honest | pass | 0.00% (live 0.00%, limit 1.00%) |
| segment held: quick_starter | pass | 0.08% (live 0.08%, limit 5.00%) |
| segment blocked: quick_starter | pass | 0.00% (live 0.00%, limit 1.00%) |
| segment held: low_engagement | pass | 0.89% (live 0.89%, limit 5.00%) |
| segment blocked: low_engagement | pass | 0.00% (live 0.00%, limit 1.00%) |
| segment held: power_user | pass | 0.00% (live 0.00%, limit 5.00%) |
| segment blocked: power_user | pass | 0.00% (live 0.00%, limit 1.00%) |
| segment held: household | warn | 5.54% (live 5.54%, limit 5.00%) - already over in live policy |
| segment blocked: household | pass | 0.69% (live 0.69%, limit 1.00%) |
| segment held: office_ip | pass | 0.00% (live 0.00%, limit 5.00%) |
| segment blocked: office_ip | pass | 0.00% (live 0.00%, limit 1.00%) |
| segment held: referral_pair | pass | 0.98% (live 0.98%, limit 5.00%) |
| segment blocked: referral_pair | pass | 0.25% (live 0.25%, limit 1.00%) |
| no fraud regression (stopped) | pass | 93.15% -> 93.15% |
| review load (per 1k) | pass | 3.9 (live 3.9, limit 25.0) |
| p95 latency (ms) | pass | 0.29 (live 0.33, limit 10.00) |

## Held rate by segment

| segment | base | candidate |
|---|---:|---:|
| fresh_device | 85.00% | 85.00% |
| honest | 0.16% | 0.16% |
| household | 5.54% | 5.54% |
| low_engagement | 0.89% | 0.89% |
| naive_shared | 100.00% | 100.00% |
| office_ip | 0.00% | 0.00% |
| power_user | 0.00% | 0.00% |
| proxy_rotated | 100.00% | 100.00% |
| quick_starter | 0.08% | 0.08% |
| referral_farm | 100.00% | 100.00% |
| referral_pair | 0.98% | 0.98% |
| stealth | 0.00% | 0.00% |

## Decision flips

| who | from | to | count |
|---|---|---|---:|
