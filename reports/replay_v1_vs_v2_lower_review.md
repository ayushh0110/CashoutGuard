# Policy replay: v1 -> v2_lower_review  (FAIL)

_Review threshold 0.70 -> 0.60, everything else as v1._

Replayed on the **test** split with the same model and history for both policies. 26 decisions changed.

| metric | base | candidate | change |
|---|---:|---:|---:|
| fraud cashouts held at decision | 92.47% | 93.15% | +0.68 pts |
| fraud cashouts stopped (held or cancelled) | 93.15% | 93.84% | +0.69 pts |
| fraud paid out | $138 | $117 | -21 |
| honest cashouts held | 0.40% | 0.67% | +0.27 pts |
| honest cashouts blocked | 0.03% | 0.03% | +0.00 pts |
| honest payouts cancelled | 0.00% | 0.00% | +0.00 pts |
| honest money delayed or cancelled | $383 | $634 | +251 |
| reviews per 1k cashouts | 3.87 | 6.60 | +2.73 |
| p95 latency (ms) | 0.37 | 0.33 | -0.04 |
| rings stopped (half or more of their cashouts) | 20 | 20 | +0 |

## Guardrails

FAIL = over the limit and worse than the live policy (blocks the change). warn = over the limit but no worse than live (a known issue, reported).

| check | result | detail |
|---|---|---|
| honest held rate | pass | 0.67% (live 0.40%, limit 2.00%) |
| honest block rate | pass | 0.03% (live 0.03%, limit 0.20%) |
| honest payouts cancelled | pass | 0.00% (live 0.00%, limit 0.20%) |
| segment held: honest | pass | 0.22% (live 0.16%, limit 5.00%) |
| segment blocked: honest | pass | 0.00% (live 0.00%, limit 1.00%) |
| segment held: quick_starter | pass | 0.15% (live 0.08%, limit 5.00%) |
| segment blocked: quick_starter | pass | 0.00% (live 0.00%, limit 1.00%) |
| segment held: low_engagement | pass | 1.79% (live 0.89%, limit 5.00%) |
| segment blocked: low_engagement | pass | 0.00% (live 0.00%, limit 1.00%) |
| segment held: power_user | pass | 0.00% (live 0.00%, limit 5.00%) |
| segment blocked: power_user | pass | 0.00% (live 0.00%, limit 1.00%) |
| segment held: household | **FAIL** | 8.65% (live 5.54%, limit 5.00%) |
| segment blocked: household | pass | 0.69% (live 0.69%, limit 1.00%) |
| segment held: office_ip | pass | 0.00% (live 0.00%, limit 5.00%) |
| segment blocked: office_ip | pass | 0.00% (live 0.00%, limit 1.00%) |
| segment held: referral_pair | pass | 1.96% (live 0.98%, limit 5.00%) |
| segment blocked: referral_pair | pass | 0.25% (live 0.25%, limit 1.00%) |
| no fraud regression (stopped) | pass | 93.15% -> 93.84% |
| review load (per 1k) | pass | 6.6 (live 3.9, limit 25.0) |
| p95 latency (ms) | pass | 0.33 (live 0.37, limit 10.00) |

## Held rate by segment

| segment | base | candidate |
|---|---:|---:|
| fresh_device | 85.00% | 90.00% |
| honest | 0.16% | 0.22% |
| household | 5.54% | 8.65% |
| low_engagement | 0.89% | 1.79% |
| naive_shared | 100.00% | 100.00% |
| office_ip | 0.00% | 0.00% |
| power_user | 0.00% | 0.00% |
| proxy_rotated | 100.00% | 100.00% |
| quick_starter | 0.08% | 0.15% |
| referral_farm | 100.00% | 100.00% |
| referral_pair | 0.98% | 1.96% |
| stealth | 0.00% | 0.00% |

## Decision flips

| who | from | to | count |
|---|---|---|---:|
| fraud | approve | review | 1 |
| legit | approve | review | 25 |

## Honest cashouts the candidate would now hold (first 5)

| cashout | segment | change | rules fired | P(fraud) |
|---|---|---|---|---:|
| cash_023065 | low_engagement | approve -> review | - | 0.649 |
| cash_028762 | household | approve -> review | - | 0.601 |
| cash_028777 | household | approve -> review | - | 0.639 |
| cash_022936 | low_engagement | approve -> review | - | 0.652 |
| cash_030465 | referral_pair | approve -> review | - | 0.646 |

## Fraud cashouts the candidate would now catch (first 1)

| cashout | segment | change | rules fired | P(fraud) |
|---|---|---|---|---:|
| cash_030801 | fresh_device | approve -> review | - | 0.648 |
