# Policy replay: v1 -> v2_device_sweep  (FAIL)

_Review threshold 0.70 -> 0.50, and review every cashout from a shared device._

Replayed on the **test** split with the same model and history for both policies. 325 decisions changed.

| metric | base | candidate | change |
|---|---:|---:|---:|
| fraud cashouts held at decision | 92.47% | 93.84% | +1.37 pts |
| fraud cashouts stopped (held or cancelled) | 93.15% | 94.52% | +1.37 pts |
| fraud paid out | $138 | $110 | -28 |
| honest cashouts held | 0.40% | 3.84% | +3.44 pts |
| honest cashouts blocked | 0.03% | 0.03% | +0.00 pts |
| honest payouts cancelled | 0.00% | 0.00% | +0.00 pts |
| honest money delayed or cancelled | $383 | $5,318 | +4,935 |
| reviews per 1k cashouts | 3.87 | 37.90 | +34.03 |
| p95 latency (ms) | 0.32 | 0.37 | +0.04 |
| rings stopped (half or more of their cashouts) | 20 | 20 | +0 |

## Guardrails

FAIL = over the limit and worse than the live policy (blocks the change). warn = over the limit but no worse than live (a known issue, reported).

| check | result | detail |
|---|---|---|
| honest held rate | **FAIL** | 3.84% (live 0.40%, limit 2.00%) |
| honest block rate | pass | 0.03% (live 0.03%, limit 0.20%) |
| honest payouts cancelled | pass | 0.00% (live 0.00%, limit 0.20%) |
| segment held: honest | pass | 0.84% (live 0.16%, limit 5.00%) |
| segment blocked: honest | pass | 0.00% (live 0.00%, limit 1.00%) |
| segment held: quick_starter | pass | 0.46% (live 0.08%, limit 5.00%) |
| segment blocked: quick_starter | pass | 0.00% (live 0.00%, limit 1.00%) |
| segment held: low_engagement | pass | 3.57% (live 0.89%, limit 5.00%) |
| segment blocked: low_engagement | pass | 0.00% (live 0.00%, limit 1.00%) |
| segment held: power_user | pass | 0.92% (live 0.00%, limit 5.00%) |
| segment blocked: power_user | pass | 0.00% (live 0.00%, limit 1.00%) |
| segment held: household | **FAIL** | 89.62% (live 5.54%, limit 5.00%) |
| segment blocked: household | pass | 0.69% (live 0.69%, limit 1.00%) |
| segment held: office_ip | pass | 0.61% (live 0.00%, limit 5.00%) |
| segment blocked: office_ip | pass | 0.00% (live 0.00%, limit 1.00%) |
| segment held: referral_pair | pass | 2.21% (live 0.98%, limit 5.00%) |
| segment blocked: referral_pair | pass | 0.25% (live 0.25%, limit 1.00%) |
| no fraud regression (stopped) | pass | 93.15% -> 94.52% |
| review load (per 1k) | **FAIL** | 37.9 (live 3.9, limit 25.0) |
| p95 latency (ms) | pass | 0.37 (live 0.32, limit 10.00) |

## Held rate by segment

| segment | base | candidate |
|---|---:|---:|
| fresh_device | 85.00% | 90.00% |
| honest | 0.16% | 0.84% |
| household | 5.54% | 89.62% |
| low_engagement | 0.89% | 3.57% |
| naive_shared | 100.00% | 100.00% |
| office_ip | 0.00% | 0.61% |
| power_user | 0.00% | 0.92% |
| proxy_rotated | 100.00% | 100.00% |
| quick_starter | 0.08% | 0.46% |
| referral_farm | 100.00% | 100.00% |
| referral_pair | 0.98% | 2.21% |
| stealth | 0.00% | 12.50% |

## Decision flips

| who | from | to | count |
|---|---|---|---:|
| fraud | approve | review | 2 |
| legit | approve | review | 323 |

## Honest cashouts the candidate would now hold (first 5)

| cashout | segment | change | rules fired | P(fraud) |
|---|---|---|---|---:|
| cash_001671 | honest | approve -> review | - | 0.531 |
| cash_005043 | honest | approve -> review | - | 0.568 |
| cash_008334 | honest | approve -> review | - | 0.537 |
| cash_028672 | household | approve -> review | shared_device | 0.511 |
| cash_001416 | honest | approve -> review | - | 0.503 |

## Fraud cashouts the candidate would now catch (first 2)

| cashout | segment | change | rules fired | P(fraud) |
|---|---|---|---|---:|
| cash_031249 | stealth | approve -> review | - | 0.548 |
| cash_030801 | fresh_device | approve -> review | - | 0.648 |
