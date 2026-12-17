# Cashout Guard eval (policy `v1`, held-out test split)

Synthetic data with planted rings: this shows how the pipeline behaves, not how it
would do on a real app.

12,508 accounts, 277,180 events, 31,273 cashouts. Test split: 9,552 cashouts, 146 of them fraud (1.53%), from 22 held-out rings. Rings, households and referral pairs are kept whole on one side of the split.

## Headline

| | |
|---|---:|
| fraud cashouts held at decision | 92.5% (90% CI 84%-98%) |
| fraud cashouts stopped (held, or cancelled by a group freeze) | 93.2% (90% CI 85%-99%) |
| fraud paid out | $138 of $1,146 |
| honest cashouts sent to review | 0.37% |
| honest cashouts blocked | 0.03% |
| honest payouts cancelled by a group freeze | 0.00% |
| reviews per 1,000 cashouts | 3.9 (plus 14.2 blocks) |
| model PR-AUC / ROC-AUC | 0.947 / 0.995 |
| scoring latency p50 / p95 / p99 | 0.16 / 0.28 / 0.40 ms |

CIs resample whole rings. Latency is in-process (features + model + policy) on Linux x86_64, Python 3.12.3; it does not include HTTP.

## By segment

| segment | kind | cashouts | approve | review | block | cancelled |
|---|---|---:|---:|---:|---:|---:|
| fresh_device | fraud | 20 | 15.0% | 5.0% | 80.0% | 5.0% |
| honest | honest | 5,576 | 99.8% | 0.2% | 0.0% | 0.0% |
| household | honest | 289 | 94.5% | 4.8% | 0.7% | 0.0% |
| low_engagement | honest | 896 | 99.1% | 0.9% | 0.0% | 0.0% |
| naive_shared | fraud | 51 | 0.0% | 0.0% | 100.0% | 0.0% |
| office_ip | honest | 165 | 100.0% | 0.0% | 0.0% | 0.0% |
| power_user | honest | 760 | 100.0% | 0.0% | 0.0% | 0.0% |
| proxy_rotated | fraud | 34 | 0.0% | 0.0% | 100.0% | 0.0% |
| quick_starter | honest | 1,312 | 99.9% | 0.1% | 0.0% | 0.0% |
| referral_farm | fraud | 33 | 0.0% | 3.0% | 97.0% | 0.0% |
| referral_pair | honest | 408 | 99.0% | 0.7% | 0.2% | 0.0% |
| stealth | fraud | 8 | 100.0% | 0.0% | 0.0% | 0.0% |

## Linked groups vs planted rings (test split)

Linked groups recover **21 of 22** planted rings. Of 58 linked groups, 21 are mostly fraud (36%); the rest are honest (19 household, 18 referral_pair). A link is evidence, not a verdict.

| archetype | found | planted |
|---|---:|---:|
| fresh_device | 4 | 4 |
| naive_shared | 6 | 6 |
| proxy_rotated | 5 | 5 |
| referral_farm | 5 | 5 |
| stealth | 1 | 2 |

## Unseen attacks

Test cashouts of each ring type, held by the live policy when the model was trained with
that type, without it, and with the model switched off (rules only). The rules were
written with every type in view, so the last column flatters them.

| archetype | cashouts | model saw it | model never saw it | rules only |
|---|---:|---:|---:|---:|
| naive_shared | 51 | 100% | 100% | 76% |
| proxy_rotated | 34 | 100% | 100% | 62% |
| referral_farm | 33 | 100% | 100% | 70% |
| fresh_device | 20 | 85% | 70% | 35% |
| stealth | 8 | 0% | 0% | 0% |

## Honest cashouts it holds (highest score first)

| cashout | segment | decision | P(fraud) | why |
|---|---|---|---:|---|
| cash_029585 | referral_pair | block | 0.988 | 0 earn events (typical: 11); 1 linked account with almost no real play (typical: 0); 1 linked account created within 24h of it (typical: 0) |
| cash_028760 | household | block | 0.958 | 3 linked accounts with almost no real play (typical: 0); 2 earn events (typical: 11); 3 linked accounts created within 24h of it (typical: 0) |
| cash_028860 | household | block | 0.953 | 3 linked accounts with almost no real play (typical: 0); 2 earn events (typical: 11); 1 linked account created within 24h of it (typical: 0) |
| cash_028861 | household | review | 0.920 | 2 linked accounts with almost no real play (typical: 0); payout destination used by 2 other accounts (typical: 0); linked accounts already cashed out 3 times (typical: 0) |
| cash_028336 | household | review | 0.919 | 2 earn events (typical: 11); 2 linked accounts with almost no real play (typical: 0); 1 linked account created within 24h of it (typical: 0) |
| cash_030285 | referral_pair | review | 0.917 | 1 earn event (typical: 11); 1 linked account with almost no real play (typical: 0); 1 linked account created within 24h of it (typical: 0) |

## Fraud it lets through (10 cashouts: 8 stealth, 2 fresh_device)

| cashout | archetype | P(fraud) |
|---|---|---:|
| cash_031264 | stealth | 0.245 |
| cash_031265 | stealth | 0.344 |
| cash_031263 | stealth | 0.183 |
| cash_031266 | stealth | 0.262 |
| cash_031248 | stealth | 0.460 |
| cash_031249 | stealth | 0.548 |
| cash_031246 | stealth | 0.442 |
| cash_031247 | stealth | 0.149 |

Stealth rings share no device, payout destination or referral at cashout time and
earn at a near-normal rate, so nothing on the request separates them. Catching them
needs signals this demo doesn't have: device integrity, proxy detection, payout
beneficiary names.

## Model weights (standardized)

Signs are fixed by domain logic (see scorer/model.py); a weight at 0 means the fit
wanted the wrong sign. Weights are conditional on each other, not standalone effects.

| feature | weight |
|---|---:|
| num_earn_events | -1.44 |
| drain_ratio | +0.35 |
| linked_low_play | +0.33 |
| disposable_email | +0.33 |
| earn_velocity_per_day | -0.30 |
| account_age_hours | -0.30 |
| new_device_at_cashout | +0.23 |
| wallet_shared_count | +0.22 |
| signup_burst_count | +0.18 |
| linked_cashouts | +0.16 |
| earned_organic | -0.14 |
| prior_cashouts | +0.13 |
| linked_accounts | +0.07 |
| referral_children | +0.02 |
| bonus_share | +0.00 |
| device_shared_count | +0.00 |
| ip_shared_count | +0.00 |
