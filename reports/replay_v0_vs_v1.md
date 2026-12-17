# Policy replay: v0 -> v1  (PASS)

_Model thresholds plus three group rules, two of them limited to accounts under 14 days old._

Replayed on the **train** split with the same model and history for both policies. 34 decisions changed.

| metric | base | candidate | change |
|---|---:|---:|---:|
| fraud cashouts held at decision | 88.99% | 88.99% | +0.00 pts |
| fraud cashouts stopped (held or cancelled) | 89.29% | 89.29% | +0.00 pts |
| fraud paid out | $336 | $336 | +0 |
| honest cashouts held | 0.58% | 0.43% | -0.15 pts |
| honest cashouts blocked | 0.05% | 0.02% | -0.03 pts |
| honest payouts cancelled | 0.00% | 0.00% | +0.00 pts |
| honest money delayed or cancelled | $1,429 | $747 | -682 |
| reviews per 1k cashouts | 5.66 | 4.47 | -1.19 |
| p95 latency (ms) | 0.29 | 0.26 | -0.03 |
| rings stopped (half or more of their cashouts) | 43 | 43 | +0 |

## Guardrails

FAIL = over the limit and worse than the live policy (blocks the change). warn = over the limit but no worse than live (a known issue, reported).

| check | result | detail |
|---|---|---|
| honest held rate | pass | 0.43% (live 0.58%, limit 2.00%) |
| honest block rate | pass | 0.02% (live 0.05%, limit 0.20%) |
| honest payouts cancelled | pass | 0.00% (live 0.00%, limit 0.20%) |
| segment held: honest | pass | 0.09% (live 0.09%, limit 5.00%) |
| segment blocked: honest | pass | 0.00% (live 0.00%, limit 1.00%) |
| segment held: quick_starter | pass | 0.13% (live 0.13%, limit 5.00%) |
| segment blocked: quick_starter | pass | 0.00% (live 0.00%, limit 1.00%) |
| segment held: low_engagement | pass | 1.59% (live 1.59%, limit 5.00%) |
| segment blocked: low_engagement | pass | 0.00% (live 0.00%, limit 1.00%) |
| segment held: power_user | pass | 0.00% (live 0.00%, limit 5.00%) |
| segment blocked: power_user | pass | 0.00% (live 0.00%, limit 1.00%) |
| segment held: household | warn | 7.75% (live 15.26%, limit 5.00%) - already over in live policy |
| segment blocked: household | pass | 0.94% (live 2.35%, limit 1.00%) |
| segment held: office_ip | pass | 0.00% (live 0.00%, limit 5.00%) |
| segment blocked: office_ip | pass | 0.00% (live 0.00%, limit 1.00%) |
| segment held: referral_pair | pass | 0.80% (live 0.80%, limit 5.00%) |
| segment blocked: referral_pair | pass | 0.00% (live 0.00%, limit 1.00%) |
| no fraud regression (stopped) | pass | 89.29% -> 89.29% |
| review load (per 1k) | pass | 4.5 (live 5.7, limit 25.0) |
| p95 latency (ms) | pass | 0.26 (live 0.29, limit 10.00) |

## Held rate by segment

| segment | base | candidate |
|---|---:|---:|
| fresh_device | 76.36% | 76.36% |
| honest | 0.09% | 0.09% |
| household | 15.26% | 7.75% |
| low_engagement | 1.59% | 1.59% |
| naive_shared | 100.00% | 100.00% |
| office_ip | 0.00% | 0.00% |
| power_user | 0.00% | 0.00% |
| proxy_rotated | 98.68% | 98.68% |
| quick_starter | 0.13% | 0.13% |
| referral_farm | 100.00% | 100.00% |
| referral_pair | 0.80% | 0.80% |
| stealth | 8.00% | 8.00% |

## Decision flips

| who | from | to | count |
|---|---|---|---:|
| legit | block | approve | 4 |
| legit | block | review | 2 |
| legit | review | approve | 28 |
